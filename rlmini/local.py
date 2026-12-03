import asyncio
import inspect
import itertools
import logging
import os
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import torch
from torch.distributed.tensor import DTensor

from torchtitan.rl.actors.system import ActorSystem, ServiceHandle, TrainerHandle
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.routing.inter_generator import InterGeneratorRouter
from torchtitan.rl.trainer.batcher import Batcher
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan.rl.transport.model_state_dict import ModelStateDictTransport

logger = logging.getLogger(__name__)


def _local(t):
    return t.to_local() if isinstance(t, DTensor) else t


class _Values:
    def __init__(self, value):
        self._value = value

    def get(self, rank):
        return self._value

    def values(self):
        return [self._value]

    def items(self):
        return [(0, self._value)]


class _Endpoint:
    def __init__(self, actors, name):
        self._actors = actors
        self._name = name
        self._next = itertools.cycle(range(len(actors)))

    def call_one(self, *args, **kwargs):
        return self._actors[0].run(self._name, args, kwargs)

    def choose(self, *args, **kwargs):
        return self._actors[next(self._next)].run(self._name, args, kwargs)

    async def call(self, *args, **kwargs):
        results = await asyncio.gather(*(a.run(self._name, args, kwargs) for a in self._actors))
        return _Values(results[0]) if len(results) == 1 else _ValuesList(results)

    def stream(self, *args, **kwargs):
        return [asyncio.ensure_future(a.run(self._name, args, kwargs)) for a in self._actors]

    def broadcast(self, *args, **kwargs):
        for a in self._actors:
            task = asyncio.ensure_future(a.run(self._name, args, kwargs))
            _BACKGROUND.add(task)
            task.add_done_callback(_finish_background)


class _ValuesList(_Values):
    def __init__(self, values):
        self._list = values

    def get(self, rank):
        return self._list[rank]

    def values(self):
        return list(self._list)

    def items(self):
        return list(enumerate(self._list))


_BACKGROUND: set = set()


def _finish_background(task):
    _BACKGROUND.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.error("broadcast failed", exc_info=task.exception())


class _Actor:
    def __init__(self, name, factory, num_threads=None):
        self.loop = asyncio.new_event_loop()
        if num_threads:
            self.loop.set_default_executor(ThreadPoolExecutor(max_workers=num_threads))
        self.thread = threading.Thread(target=self.loop.run_forever, name=name, daemon=True)
        self.thread.start()
        self.obj = asyncio.run_coroutine_threadsafe(self._build(factory), self.loop).result()

    async def _build(self, factory):
        return factory()

    async def _call(self, name, args, kwargs):
        result = getattr(self.obj, name)(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result

    async def run(self, name, args, kwargs):
        return await asyncio.wrap_future(
            asyncio.run_coroutine_threadsafe(self._call(name, args, kwargs), self.loop)
        )

    def stop(self):
        self.loop.call_soon_threadsafe(self.loop.stop)


class _Handle:
    def __init__(self, *actors):
        self._actors = list(actors)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _Endpoint(self._actors, name)


class _LocalTrainer(Trainer):
    async def get_policy_version(self):
        return self.policy_version

    async def get_dp_rank(self):
        return self.dp_rank


class _LocalBatcher(Batcher):
    async def sync_log_step(self, step):
        pass


class _LocalRolloutWorker:
    def __init__(self, config, kwargs):
        self._worker = config.build(**kwargs)

    async def setup_async(self, **kwargs):
        await self._worker.setup_async(**kwargs)

    async def run_group(self, **kwargs):
        return await self._worker.run_group(**kwargs)

    async def sync_log_step(self, step):
        pass


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LocalActorSystem(ActorSystem):
    @dataclass(kw_only=True, slots=True)
    class Config(ActorSystem.Config):
        pass

    def __init__(self, config: Config):
        self.config = config
        self._actors: list[_Actor] = []
        self._workers: list[_Actor] = []
        self._trainer = None
        self._generator = None

    async def provision(self, *, trainer_parallelism, generator_parallelism, num_generators):
        if num_generators != 1:
            raise ValueError("LocalActorSystem runs one generator")
        sizes = [
            trainer_parallelism.data_parallel_replicate_degree,
            max(trainer_parallelism.data_parallel_shard_degree, 1),
            trainer_parallelism.tensor_parallel_degree,
            trainer_parallelism.pipeline_parallel_degree,
            trainer_parallelism.context_parallel_degree,
            generator_parallelism.data_parallel_degree,
            generator_parallelism.tensor_parallel_degree,
        ]
        if any(s != 1 for s in sizes):
            raise ValueError("LocalActorSystem runs every role on one GPU, so every parallel degree must be 1")
        env = {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1", "LOCAL_WORLD_SIZE": "1",
               "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(_free_port())}
        for k, v in env.items():
            os.environ.setdefault(k, v)

    def _spawn(self, name, factory, num_threads=None):
        actor = _Actor(name, factory, num_threads)
        self._actors.append(actor)
        return actor

    async def spawn_trainer(self, config, *, dp_degree, **kwargs):
        actor = await asyncio.to_thread(self._spawn, "trainer", lambda: _LocalTrainer(config, **kwargs))
        self._trainer = actor
        handle = _Handle(actor)
        return TrainerHandle(all_ranks=handle, rank0=handle, by_dp_rank=[handle])

    async def spawn_generator_router(self, config, *, generator_config, **generator_kwargs):
        generator = await asyncio.to_thread(
            self._spawn, "generator",
            lambda: Generator(generator_config, rank=0, generator_name="generator", **generator_kwargs),
        )
        self._generator = generator
        handle = _Handle(generator)
        services = [ServiceHandle(all_ranks=handle, rank0=handle)]
        router = await asyncio.to_thread(
            self._spawn, "router", lambda: InterGeneratorRouter(config, generators=services)
        )
        return _Handle(router)

    async def spawn_batcher(self, config, **kwargs):
        kwargs.pop("output_dir", None)
        kwargs.pop("enable_structured_logging", None)
        config = replace(config, rdma_min_tensor_bytes=None)
        return _Handle(self._spawn("batcher", lambda: _LocalBatcher(config, **kwargs)))

    async def spawn_rollout_workers(self, config, *, num_workers, num_threads, **kwargs):
        self._workers = [
            _Actor(f"rollout_{i}", lambda: _LocalRolloutWorker(config, kwargs), num_threads)
            for i in range(num_workers)
        ]
        return _Handle(*self._workers)

    async def stop_rollout_workers(self):
        for w in self._workers:
            w.stop()
        self._workers = []

    async def initialize_torchstore(self):
        raise ValueError("LocalActorSystem needs model_state_dict_transport=LocalTransport.Config()")

    async def initialize_model_state_dict_transport(self, config):
        generator, trainer = _Handle(self._generator), _Handle(self._trainer)
        rank, layout = await generator.model_state_dict_layout.call_one()
        source = await trainer.register_model_state_dict_source.call_one(config, generator_rank_layouts=[layout])
        await generator.connect_model_state_dict_transport.call_one(
            config, trainer_sources=[source], generator_index=0
        )

    async def stop(self):
        for a in self._actors + self._workers:
            a.stop()
        self._actors, self._workers = [], []

    def shutdown(self):
        pass


_STAGED: dict[int, dict[str, torch.Tensor]] = {}


class LocalTransport(ModelStateDictTransport):
    @dataclass(kw_only=True, slots=True)
    class Config(ModelStateDictTransport.Config):
        pass

    def __init__(self, config: Config):
        self._staged: dict[str, torch.Tensor] = {}
        self._source: dict[str, torch.Tensor] = {}
        self._prefetched: dict[str, torch.Tensor] = {}

    def register_trainer_source(self, model_state_dict, *, generator_rank_layouts, transfer_dtype, preserve_dtype_keys):
        (layout,) = generator_rank_layouts
        for key, tensor in model_state_dict.items():
            if key not in layout:
                continue
            dtype = tensor.dtype if transfer_dtype is None or key in preserve_dtype_keys else transfer_dtype
            if layout[key].dtype != dtype:
                raise ValueError(f"{key}: trainer sends {dtype}, generator receives {layout[key].dtype}")
            self._staged[key] = torch.empty(layout[key].shape, dtype=dtype)
        _STAGED[id(self)] = self._staged
        return id(self)

    def stage(self, model_state_dict):
        with torch.no_grad():
            for key, buf in self._staged.items():
                buf.copy_(_local(model_state_dict[key]).to(buf.dtype))

    def connect_generator(self, prefetched_model_state_dict, *, sources, rank, generator_index):
        (source,) = sources
        self._source = _STAGED[source]
        self._prefetched = prefetched_model_state_dict

    async def read(self):
        with torch.no_grad():
            for key, buf in self._source.items():
                _local(self._prefetched[key]).copy_(buf)

    def copy_prefetched_(self, state_dict):
        with torch.no_grad():
            for key, tensor in state_dict.items():
                tensor.copy_(self._prefetched[key])
        return state_dict.keys()
