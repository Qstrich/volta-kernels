#!/usr/bin/env bash
# gpuq job: parity + lazy stress + k1 benchmark, in that order; fails if parity fails.
set -euo pipefail
export PATH=/opt/venv/bin:$PATH HOME=/tmp VOLTA_IMPL=kernel OUT=$2 PYTHONPATH=$PWD/ext/build:$PWD/ext:$PWD/bench:$PWD/tests
cuobjdump -res-usage ext/build/volta_ext*.so 2>/dev/null | grep -A1 attn_k | grep -oE 'REG:[0-9]+' | tr '\n' ' '; echo; sha256sum ext/attn_fwd.cu
python -m pytest tests/test_parity.py tests/test_lazy.py -c tests/pytest.ini -m 'not grad' --tb=line | tail -3
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
python bench/k1_fwd.py "$1" > "$2/k1_$1.log" 2>&1; tail -1 "$2/k1_$1.log" | cut -c1-200
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
