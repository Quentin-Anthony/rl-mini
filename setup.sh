#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TITAN=65f9a178f32e7e3dfa8ffacb628255d06c4143ed
[ -d torchtitan ] || git clone https://github.com/pytorch/torchtitan
git -C torchtitan checkout -q "$TITAN"
git -C torchtitan apply --reverse --check ../mask_replay.patch 2>/dev/null || git -C torchtitan apply ../mask_replay.patch
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d .venv ] || uv venv --python 3.12 .venv
. .venv/bin/activate
python -c 'import vllm, monarch' 2>/dev/null || (cd torchtitan && scripts/install_rl_env.sh --nvcc)
uv pip install -r torchtitan/requirements-dev.txt -r torchtitan/torchtitan/rl/examples/dapo_math/requirements.txt reasoning-gym
[ -d assets/verilog-eval ] || git clone -q --depth 1 https://github.com/NVlabs/verilog-eval assets/verilog-eval
for m in Qwen3.5-0.8B Qwen3-0.6B; do
  [ -d "assets/hf/$m" ] || python torchtitan/scripts/download_hf_assets.py --repo_id "Qwen/$m" --all --local_dir assets/hf/
done
command -v iverilog >/dev/null || echo "iverilog not found: install it (e.g. sudo apt install iverilog) for --task verilog"
PYTHONPATH="$PWD/torchtitan:$PWD" python -m pytest -q tests
