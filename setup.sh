#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install "vllm==0.34.0" datasets "math-verify[antlr4_13_2]" flash-linear-attention pytest
python - <<'EOF'
import torch, transformers, vllm
print("torch", torch.__version__, "CUDA", torch.version.cuda, "available", torch.cuda.is_available())
print("vllm", vllm.__version__, "transformers", transformers.__version__)
props = torch.cuda.get_device_properties(0)
print(props.name, f"{props.total_memory / 2**30:.1f} GiB")
EOF
python -m pytest -q test_losses.py
