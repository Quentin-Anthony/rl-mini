import dataclasses
import json
import os
from dataclasses import dataclass

from renderers import Qwen3RendererConfig

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.loss import ChunkedLossWrapper
from torchtitan.components.optim import AdamW, LRSchedulersContainer, Optim, OptimizersContainer
from torchtitan.components.renderer import from_renderers
from torchtitan.config import DebugConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.qwen3 import build_model_config as qwen3
from torchtitan.models.qwen3_5 import build_model_config as qwen3_5
from torchtitan.observability.metrics import BaseLogger
from torchtitan.rl.controller.controller import AsyncLoopConfig, Controller, ValidationConfig
from torchtitan.rl.generator.generator import Generator
from torchtitan.rl.generator.parallelism import InferenceParallelismConfig
from torchtitan.rl.generator.types import SamplingConfig
from torchtitan.rl.generator.vllm.config import VLLMCudaGraphConfig
from torchtitan.rl.generator.vllm.engine import VLLMEngine
from torchtitan.rl.observability.metrics import MetricsProcessor
from torchtitan.rl.trainer.losses import DAPOLoss
from torchtitan.rl.trainer.trainer import Trainer
from torchtitan_recipes.rl.model_configs import build_rl_model_configs

from rlmini.local import LocalActorSystem, LocalTransport
from rlmini.loss import PlanLoss
from rlmini.tasks import TASKS

MODELS = {
    "qwen3-0.6b": (qwen3, "0.6B", "Qwen3-0.6B"),
    "qwen3-1.7b": (qwen3, "1.7B", "Qwen3-1.7B"),
    "qwen3.5-0.8b": (qwen3_5, "0.8B", "Qwen3.5-0.8B"),
    "qwen3.5-2b": (qwen3_5, "2B", "Qwen3.5-2B"),
}


class JsonlLogger(BaseLogger):
    @dataclass(kw_only=True, slots=True)
    class Config(BaseLogger.Config):
        pass

    def __init__(self, config, *, log_dir, config_dict=None, tag=None):
        os.makedirs(log_dir, exist_ok=True)
        self._f = open(os.path.join(log_dir, "metrics.jsonl"), "a")

    def log(self, metrics, step):
        self._f.write(json.dumps({"step": step, **{k: float(v) for k, v in metrics.items()}}) + "\n")
        self._f.flush()

    def close(self):
        self._f.close()


def recipe(
    model="qwen3.5-0.8b",
    task="math",
    steps=50,
    prompts=8,
    group=8,
    max_tokens=1024,
    lag=0,
    lr=1e-6,
    temperature=1.0,
    top_p=1.0,
    top_k=-1,
    mask_replay=True,
    loss="mis",
    clip_low=0.2,
    clip_high=0.28,
    is_low=0.5,
    is_high=2.0,
    tis_cap=2.0,
    batch_invariant=False,
    cpu_offload=True,
    gpu_mem=0.3,
    mb_tokens=0,
    eager=False,
    val_every=0,
    val_prompts=64,
    seed=0,
    hf_root=os.environ.get("RLMINI_HF", "./assets/hf"),
    out="outputs",
    task_kwargs=None,
) -> Controller.Config:
    build, flavor, hf_name = MODELS[model]
    truncated = top_k > 0 or top_p < 1.0
    seq_len = min(2048 if max_tokens <= 1024 else 4096, mb_tokens or 4096)
    replay = truncated and mask_replay
    trainer_parallelism = ParallelismConfig(fsdp_enable_cpu_offloading=cpu_offload,
                                            enable_sequence_parallel=not batch_invariant)
    generator_parallelism = InferenceParallelismConfig()
    trainer_model, generator_model = build_rl_model_configs(
        build, flavor, trainer_parallelism=trainer_parallelism, generator_parallelism=generator_parallelism,
        seq_len=seq_len, attn_backend="varlen",
    )
    if batch_invariant:
        for m in (trainer_model, generator_model):
            m.local_compile.regions = [r for r in m.local_compile.regions if r != "loss"]
    vocab = None if batch_invariant else decoder_vocab_size(trainer_model)
    if loss == "dapo":
        loss_fn = DAPOLoss.Config(ratio_clip_low=clip_low, ratio_clip_high=clip_high, global_vocab_size=vocab)
    else:
        loss_fn = PlanLoss.Config(is_mode=loss, is_low=is_low, is_high=is_high, tis_cap=tis_cap,
                                  mask_replay=mask_replay, global_vocab_size=vocab)
    debug = DebugConfig(batch_invariant=batch_invariant, deterministic=batch_invariant, seed=seed,
                        distinct_seed_mesh_axes=["pp", "dp_shard"] if cpu_offload else ["pp"])
    name = f"{model}-{task}-{loss}-lag{lag}" + ("-bi" if batch_invariant else "") + ("-k%d" % top_k if truncated else "")
    return Controller.Config(
        hf_assets_path=os.path.abspath(os.path.join(hf_root, hf_name)),
        dump_folder=os.path.join(out, name),
        actor_system=LocalActorSystem.Config(),
        model_state_dict_transport=LocalTransport.Config(),
        async_loop=AsyncLoopConfig(
            num_training_steps=steps,
            num_prompts_per_train_step=prompts,
            num_samples_per_prompt=group,
            target_offpolicy_steps=lag,
            validation=ValidationConfig(freq=val_every or None, steps=val_prompts if val_every else 0,
                                        validate_at_step_0=bool(val_every)),
        ),
        rollouter=TASKS[task](max_tokens=seq_len, seed=seed, **(task_kwargs or {})),
        renderer=from_renderers(Qwen3RendererConfig(enable_thinking=False)),
        metrics=MetricsProcessor.Config(loggers=[JsonlLogger.Config()]),
        trainer=Trainer.Config(
            model=trainer_model,
            optim=Optim.Config(
                optimizer=OptimizersContainer.Config(optimizers=[AdamW.Config(pattern=r".*", lr=lr)]),
                lr_scheduler=LRSchedulersContainer.Config(warmup_steps=0, min_lr_factor=1.0),
            ),
            training=TrainingConfig(disable_accelerator_graphs=True, num_tokens_per_microbatch_per_dp_rank=mb_tokens or seq_len),
            parallelism=trainer_parallelism,
            checkpointer=CheckpointManager.Config(initial_load_in_hf=True, interval=10**9),
            loss=ChunkedLossWrapper.Config(num_chunks=max(4, seq_len // 256), loss_fn=loss_fn),
            debug=debug,
        ),
        generator=Generator.Config(
            model=generator_model,
            engine=VLLMEngine.Config(
                cuda_graph=VLLMCudaGraphConfig(mode="NONE" if eager else "FULL"),
                extra_engine_args={"max_logprobs": top_k} if replay else {},
            ),
            parallelism=generator_parallelism,
            checkpointer=None,
            gpu_memory_limit=gpu_mem,
            max_num_batched_tokens=seq_len,
            sampling=SamplingConfig(temperature=temperature, top_p=top_p, top_k=top_k, max_tokens=max_tokens,
                                    return_support=replay),
            debug=dataclasses.replace(debug),
            reset_kv_cache_on_model_state_dict_load=batch_invariant,
        ),
    )
