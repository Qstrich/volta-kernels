#!/usr/bin/env bash
set -euo pipefail
export PATH=/opt/venv/bin:$PATH HOME=/tmp VOLTA_IMPL=kernel OUT=$1 PYTHONPATH=$PWD/ext/build:$PWD/ext:$PWD/bench:$PWD/tests
sha256sum ext/attn_kv.cu ext/attn_kv2.cu ext/attn_fwd.cu ext/attn_bwd.cu
for R in ${IMPLS:-mma2}; do echo "== impl $R"; export VOLTA_KV_IMPL=$R
python -m pytest tests/test_kv.py -c tests/pytest.ini --tb=line 2>&1 | grep -E 'FAILED|^E |Error|passed|failed' | head -20
OUT=$1/r$R; mkdir -p $OUT; python bench/k2.py > "$OUT/k2.log" 2>&1; done
python -m pytest tests/test_parity.py tests/test_lazy.py -c tests/pytest.ini --tb=line 2>&1 | tail -3; echo JOB OK
