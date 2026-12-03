# rl-mini

Single-GPU RL testbed on TorchTitan RL: vLLM rollouts, TorchTitan trainer, one process.

```
./setup.sh
export PYTHONPATH=$PWD/torchtitan:$PWD
.venv/bin/python -m rlmini.run --task math --model qwen3.5-0.8b
```

Tasks: `sort`, `math`, `gym`, `code`, `verilog`. Multi-turn Python tool use: `--task-kwargs '{"tool": true}'` with `math` or `gym`. Verilog partial credit: `--task-kwargs '{"partial": true}'`.

Models: `qwen3-0.6b`, `qwen3-1.7b`, `qwen3.5-0.8b`, `qwen3.5-2b`.

Memory: the trainer keeps parameters and optimizer state on the CPU by default. On a 40-80 GB GPU, `--no-cpu-offload` keeps them on the GPU. On a 12-16 GB GPU, Qwen3.5 needs `--gpu-mem 0.25 --mb-tokens 1024 --prompts 4 --group 4`. `--gpu-mem` is vLLM's share of GPU memory, and `--mb-tokens` caps the sequence length and the tokens per microbatch.

Off-policy knobs: `--top-k 64 --top-p 0.95` (mask replay, `--no-mask-replay` to compare), `--loss mis|tis|none|dapo`, `--lag 1`, `--batch-invariant`.

Metrics go to `outputs/<run>/metrics.jsonl`.
