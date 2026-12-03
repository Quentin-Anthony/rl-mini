import asyncio
import json
import os
import re
import signal
import subprocess
import zlib
import tempfile
from dataclasses import dataclass, field

from datasets import load_dataset

from torchtitan.rl.examples.alphabet_sort.data import AlphabetSortDataset
from torchtitan.rl.examples.alphabet_sort.env import AlphabetSortEnv
from torchtitan.rl.examples.alphabet_sort.rubric import RewardAlphabetSort
from torchtitan.rl.examples.dapo_math.data import DapoMathSample, _CyclingDataset
from torchtitan.rl.examples.dapo_math.env import DapoMathEnv
from torchtitan.rl.examples.dapo_math.rubric import RewardMathVerify
from torchtitan.rl.rollout.data import IterableRolloutDataLoader, RLDataset
from torchtitan.rl.rollout.message_env import MessageEnv, MessageEnvInitOutput, MessageEnvStepOutput
from torchtitan.rl.rollout.rollouter import MessageEnvRolloutWorker, Rollouter
from torchtitan.rl.rollout.rubric import RewardFn, Rubric
from torchtitan.rl.rollout.token_env import TokenEnv

BOXED = "\n\nPut your final answer within \\boxed{}."


def last_boxed(text):
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    depth, j = 0, i + len("\\boxed")
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k].strip()
    return None


def last_block(text, lang):
    blocks = re.findall(rf"```{lang}\s*\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else None


def response(rollout):
    if not rollout.turns or rollout.turns[-1].completion_message is None:
        return ""
    return rollout.turns[-1].completion_message.get("content") or ""


def run(cmd, cwd, timeout, mem_mb=2048):
    p = subprocess.Popen(
        ["bash", "-c", f'ulimit -v {mem_mb << 10}; exec "$@"', "_", *cmd], cwd=cwd, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={"PATH": os.environ["PATH"], "HOME": cwd},
        start_new_session=True,
    )
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out[-2000:]
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.communicate()
        return -1, "timeout"


def run_python(code, timeout=5.0):
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "main.py"), "w") as f:
            f.write(code)
        return run(["python3", "-I", "main.py"], d, timeout)


class ListDataset(_CyclingDataset):
    @dataclass(kw_only=True, slots=True)
    class Config(RLDataset.Config):
        loader: str
        kwargs: dict = field(default_factory=dict)
        seed: int = 0
        shuffle: bool = True

    def __init__(self, config):
        samples = globals()[config.loader](**config.kwargs)
        super().__init__(samples, seed=config.seed, shuffle=config.shuffle)


def math_samples(split="train", levels=(1, 2, 3, 4), limit=None):
    if split == "train":
        rows = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
        rows = [(r["problem"], last_boxed(r["solution"])) for r in rows if r["level"] in {f"Level {lv}" for lv in levels}]
    else:
        rows = [(r["problem"], r["answer"]) for r in load_dataset("HuggingFaceH4/MATH-500", split="test")]
    return [DapoMathSample(prompt=p + BOXED, ground_truth=a) for p, a in rows[:limit] if a]


@dataclass(frozen=True, kw_only=True, slots=True)
class GymSample:
    prompt: str
    entry: str


def gym_samples(name="basic_arithmetic", size=20000, seed=0, **kwargs):
    import reasoning_gym
    data = reasoning_gym.create_dataset(name, size=size, seed=seed, **kwargs)
    return [GymSample(prompt=x["question"] + BOXED, entry=json.dumps(x)) for x in data]


class RewardGym(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        pass

    async def __call__(self, rollout, env_input):
        import reasoning_gym
        entry = json.loads(env_input.entry)
        score = reasoning_gym.get_score_answer_fn(entry["metadata"]["source_dataset"])
        return float(score(last_boxed(response(rollout)), entry))


@dataclass(frozen=True, kw_only=True, slots=True)
class CodeSample:
    prompt: str
    tests: str


def mbpp_samples(split="train"):
    splits = ["train", "validation", "prompt"] if split == "train" else ["test"]
    out = []
    for s in splits:
        for r in load_dataset("google-research-datasets/mbpp", "sanitized", split=s):
            tests = "\n".join(r["test_imports"] + r["test_list"])
            prompt = (f"{r['prompt']}\nYour code should pass these tests:\n{tests}\n\n"
                      "Write the solution in one ```python code block.")
            out.append(CodeSample(prompt=prompt, tests=tests))
    return out


class RewardTests(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        timeout: float = 5.0

    def __init__(self, config):
        super().__init__(config)
        self.timeout = config.timeout

    async def __call__(self, rollout, env_input):
        code = last_block(response(rollout), "python")
        if code is None:
            return 0.0
        rc, _ = await asyncio.to_thread(run_python, code + "\n\n" + env_input.tests, self.timeout)
        return float(rc == 0)


@dataclass(frozen=True, kw_only=True, slots=True)
class VerilogSample:
    prompt: str
    ref: str
    test: str


def verilog_samples(root="./assets/verilog-eval", split="train"):
    d = os.path.join(root, "dataset_spec-to-rtl")
    names = sorted(f[: -len("_prompt.txt")] for f in os.listdir(d) if f.endswith("_prompt.txt"))
    names = [n for n in names if (zlib.crc32(n.encode()) % 5 == 0) == (split != "train")]

    def read(name, suffix):
        with open(os.path.join(d, name + suffix)) as f:
            return f.read()

    return [
        VerilogSample(
            prompt=read(n, "_prompt.txt") + "\n\nWrite the module in one ```verilog code block.",
            ref=read(n, "_ref.sv"),
            test=read(n, "_test.sv"),
        )
        for n in names
    ]


class RewardVerilog(RewardFn):
    @dataclass(kw_only=True, slots=True)
    class Config(RewardFn.Config):
        timeout: float = 20.0
        partial: bool = False

    def __init__(self, config):
        super().__init__(config)
        self.timeout, self.partial = config.timeout, config.partial

    def _score(self, dut, sample):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("dut.sv", dut), ("ref.sv", sample.ref), ("test.sv", sample.test)):
                with open(os.path.join(d, name), "w") as f:
                    f.write(text)
            rc, log = run(["iverilog", "-g2012", "-s", "tb", "-o", "sim", "test.sv", "ref.sv", "dut.sv"], d, self.timeout)
            if rc != 0:
                return 0.0
            rc, log = run(["vvp", "-n", "sim"], d, self.timeout)
        m = re.search(r"Mismatches: (\d+) in (\d+) samples", log)
        if not m:
            return 0.0
        bad, total = int(m.group(1)), int(m.group(2))
        return 1.0 - bad / max(total, 1) if self.partial else float(bad == 0)

    async def __call__(self, rollout, env_input):
        dut = last_block(response(rollout), "(?:verilog|systemverilog|sv)")
        return 0.0 if dut is None else await asyncio.to_thread(self._score, dut, env_input)


class SingleTurnEnv(MessageEnv):
    @dataclass(kw_only=True, slots=True)
    class Config(MessageEnv.Config):
        pass

    def __init__(self, config, *, env_input):
        self._prompt = env_input.prompt

    async def init(self):
        return MessageEnvInitOutput(init_prompt_messages=[{"role": "user", "content": self._prompt}])

    async def step(self, completion_message):
        return MessageEnvStepOutput(done=True)


PYTHON_TOOL = {
    "name": "python",
    "description": "Run a Python program and return what it prints. Nothing persists between calls.",
    "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "The program to run."}},
        "required": ["code"],
    },
}


def _tool_code(call):
    args = call.arguments
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            return ""
    return args.get("code", "") if isinstance(args, dict) else ""


class PythonToolEnv(SingleTurnEnv):
    @dataclass(kw_only=True, slots=True)
    class Config(SingleTurnEnv.Config):
        timeout: float = 5.0

    def __init__(self, config, *, env_input):
        super().__init__(config, env_input=env_input)
        self._timeout = config.timeout

    async def init(self):
        out = await super().init()
        out.tools = [PYTHON_TOOL]
        return out

    async def step(self, completion_message):
        calls = completion_message.get("tool_calls") or []
        if not calls:
            return MessageEnvStepOutput(done=True)
        results = await asyncio.gather(*(asyncio.to_thread(run_python, _tool_code(c), self._timeout) for c in calls))
        return MessageEnvStepOutput(env_messages=[{"role": "tool", "content": out or "(no output)"} for _, out in results])


def rollouter(train, val, env, rewards, max_tokens, max_turns=None, seed=0):
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(dataset=ListDataset.Config(**train, seed=seed)),
        validation_dataset=ListDataset.Config(**val, seed=seed, shuffle=False),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(reward_fns=rewards),
            message_env=env,
            token_env=TokenEnv.Config(max_rollout_tokens=max_tokens, max_num_turns=max_turns),
        ),
    )


def sort_task(max_tokens, seed=0):
    return Rollouter.Config(
        training_dataloader=IterableRolloutDataLoader.Config(dataset=AlphabetSortDataset.Config(seed=seed)),
        validation_dataset=AlphabetSortDataset.Config(seed=seed + 1),
        worker=MessageEnvRolloutWorker.Config(
            rubric=Rubric.Config(reward_fns=[RewardAlphabetSort.Config()]),
            message_env=AlphabetSortEnv.Config(),
            token_env=TokenEnv.Config(max_rollout_tokens=max_tokens),
        ),
    )


def math_task(max_tokens, seed=0, levels=(1, 2, 3, 4), tool=False, max_turns=4):
    env = PythonToolEnv.Config() if tool else DapoMathEnv.Config()
    return rollouter(
        dict(loader="math_samples", kwargs=dict(split="train", levels=tuple(levels))),
        dict(loader="math_samples", kwargs=dict(split="test")),
        env, [RewardMathVerify.Config()], max_tokens, max_turns if tool else None, seed,
    )


def gym_task(max_tokens, seed=0, name="basic_arithmetic", tool=False, max_turns=4, **kwargs):
    env = PythonToolEnv.Config() if tool else SingleTurnEnv.Config()
    return rollouter(
        dict(loader="gym_samples", kwargs=dict(name=name, seed=seed, **kwargs)),
        dict(loader="gym_samples", kwargs=dict(name=name, size=500, seed=seed + 10**6, **kwargs)),
        env, [RewardGym.Config()], max_tokens, max_turns if tool else None, seed,
    )


def code_task(max_tokens, seed=0):
    return rollouter(
        dict(loader="mbpp_samples", kwargs=dict(split="train")),
        dict(loader="mbpp_samples", kwargs=dict(split="test")),
        SingleTurnEnv.Config(), [RewardTests.Config()], max_tokens, None, seed,
    )


def verilog_task(max_tokens, seed=0, root="./assets/verilog-eval", partial=False):
    return rollouter(
        dict(loader="verilog_samples", kwargs=dict(root=root, split="train")),
        dict(loader="verilog_samples", kwargs=dict(root=root, split="val")),
        SingleTurnEnv.Config(), [RewardVerilog.Config(partial=partial)], max_tokens, None, seed,
    )


TASKS = {
    "sort": sort_task,
    "math": math_task,
    "gym": gym_task,
    "code": code_task,
    "verilog": verilog_task,
}
