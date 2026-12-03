# rl-mini

Single-GPU RL testbed built on TorchTitan RL. vLLM generates rollouts and the TorchTitan trainer updates the model, both in one process.

## Setup

```
./setup.sh
source .venv/bin/activate
export PYTHONPATH=$PWD/torchtitan:$PWD
```

`setup.sh` downloads Qwen3-0.6B and Qwen3.5-0.8B into `assets/hf`. The `verilog` task also needs `iverilog`.

## Run

```
python -m rlmini.run --task math --model qwen3.5-0.8b
```

Metrics go to `outputs/<run>/metrics.jsonl`. `python -m rlmini.run --help` lists every flag.

| Flag | Options |
| --- | --- |
| `--task` | `math`, `gym`, `code`, `verilog`, `sort` (toy task for smoke tests) |
| `--model` | `qwen3-0.6b`, `qwen3-1.7b`, `qwen3.5-0.8b`, `qwen3.5-2b` |
| `--task-kwargs` | `'{"tool": true}'` for multi-turn Python tool use (`math`, `gym`), `'{"partial": true}'` for partial credit (`verilog`) |
| `--loss` | `mis` (masked importance sampling, default), `tis` (truncated importance sampling), `none`, `dapo` |
| `--top-k`, `--top-p` | Truncated sampling. The loss renormalizes over the tokens the sampler kept, unless `--no-mask-replay` |
| `--lag` | Number of steps the rollouts may trail the trainer |
| `--batch-invariant` | vLLM and the trainer compute identical logprobs |

## Memory

By default the trainer keeps parameters and optimizer state on the CPU, which takes about 16 bytes of host RAM per parameter. On a 40-80 GB GPU, add `--no-cpu-offload`. On a 12-16 GB GPU, run Qwen3.5 with `--gpu-mem 0.25 --mb-tokens 1024 --prompts 4 --group 4`.
