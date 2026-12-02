# rl-mini

GRPO on one GPU: Qwen3.5-0.8B on MATH, with a vLLM sampler and a PyTorch trainer in one process.

```
./setup.sh
. .venv/bin/activate
python probe.py
python grpo.py --steps 3 --prompts-per-step 4 --eval-every 0 --run-name smoke
python grpo.py --run-name base
python grpo.py --sc --run-name sc
python grpo.py --lag 1 --run-name lag1
python grpo.py --no-mask-replay --run-name no-mask
```
