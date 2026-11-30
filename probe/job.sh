#!/usr/bin/env bash
set -uo pipefail
export PATH=/opt/venv/bin:/usr/local/cuda/bin:$PATH HOME=/tmp PYTHONPATH=$PWD/ext/build:$PWD/ext:$PWD/bench:$PWD/tests
nvcc -arch=sm_70 -o /tmp/probe probe/mma884.cu && /tmp/probe
NCU=$(ls /usr/local/cuda/bin/ncu /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | head -1); echo "ncu: $NCU"
cat > /tmp/kv1.py <<'P'
import torch, volta_kv
P=196; kp, vp = (torch.randn(1568, 16, 64, device="cuda", dtype=torch.float16) for _ in range(2))
q, ks, vs = (torch.randn(32, 196, 16, 64, device="cuda", dtype=torch.float16) for _ in range(3))
with torch.no_grad():
    for _ in range(3): volta_kv.attn_kv(q, ks, vs, kp, vp)
torch.cuda.synchronize()
P
[ -n "$NCU" ] && $NCU --kernel-name regex:kv_k --launch-skip 2 --launch-count 1 --section SpeedOfLight --section Occupancy --section WarpStateStats --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis python /tmp/kv1.py 2>&1 | grep -vE '^\s*$' | tail -80
