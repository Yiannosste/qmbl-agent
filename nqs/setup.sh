#!/bin/bash
# One-time setup inside the job container: pinned packages and the verifier at the pinned commit.
set -e
python -V; nvidia-smi --query-gpu=name,memory.total --format=csv || true
pip install -q -r requirements.txt 2>&1 | tail -2
git clone -q https://github.com/quantum-many-body-leaderboard/verifier && git -C verifier checkout -q 8462983
python -c "import jax; print('jax devices', jax.devices())"
