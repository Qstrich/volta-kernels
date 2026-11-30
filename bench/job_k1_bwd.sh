#!/usr/bin/env bash
# gpuq job: full parity (incl. grad) + lazy stress, then stock and kernel fwd+bwd timings on the same GPU.
set -euo pipefail
export PATH=/opt/venv/bin:$PATH HOME=/tmp VOLTA_IMPL=kernel OUT=$1 PYTHONPATH=$PWD/ext/build:$PWD/ext:$PWD/bench:$PWD/tests
sha256sum ext/attn_fwd.cu ext/attn_bwd.cu
python -m pytest tests/test_parity.py tests/test_lazy.py -c tests/pytest.ini --tb=line 2>&1 | tail -25
python bench/k1_bwd_stock.py > "$1/stock.log" 2>&1
python bench/k1_bwd.py > "$1/kernel.log" 2>&1
echo JOB OK
