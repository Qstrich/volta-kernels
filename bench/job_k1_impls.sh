#!/usr/bin/env bash
# gpuq job: for each VOLTA_K1_IMPL in $IMPLS: full kernel-1 parity, forward and forward+backward benchmarks. Stock timed once per suite.
set -euo pipefail
export PATH=/opt/venv/bin:$PATH HOME=/tmp VOLTA_IMPL=kernel PYTHONPATH=$PWD/ext/build:$PWD/ext:$PWD/bench:$PWD/tests
sha256sum ext/attn_fwd.cu ext/attn_bwd.cu
for I in $IMPLS; do echo "== impl $I"; export ${IMPL_VAR:-VOLTA_K1_IMPL}=$I OUT=$1/i$I; mkdir -p $OUT
  python -m pytest tests/test_parity.py tests/test_lazy.py tests/test_kv.py -c tests/pytest.ini --tb=line 2>&1 | grep -E 'FAILED|^E |Error|passed|failed' | head -20
  [ -z "${SKIP_FWD:-}" ] && python bench/k1_fwd.py $I > $OUT/fwd.log 2>&1; python bench/k1_bwd.py > $OUT/bwd.log 2>&1
done
[ -z "${SKIP_STOCK:-}" ] && { mkdir -p $1/stock; OUT=$1/stock python bench/k1_bwd_stock.py > $1/stock.log 2>&1; }; echo JOB OK
