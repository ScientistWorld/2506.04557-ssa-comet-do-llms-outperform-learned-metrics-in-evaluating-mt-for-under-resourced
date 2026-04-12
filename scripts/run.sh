#!/bin/bash
# Diagnostic script to understand compute node Python environment
set -e
cd /home/user

echo "=========================================="
echo "COMPUTE NODE ENVIRONMENT DIAGNOSTIC"
echo "=========================================="
echo ""

echo "=== User info ==="
whoami
pwd
echo ""

echo "=== Python availability ==="
for py in python python3 python3.10 python3.12 /usr/bin/python3 /usr/local/bin/python3; do
    if command -v $py &>/dev/null 2>&1; then
        version=$($py --version 2>&1) || version="N/A"
        echo "  FOUND: $py -> $version"
    fi
done
echo ""

echo "=== Default python3 sys.path ==="
python3 -c "import sys; [print(' ', p) for p in sys.path if p]" 2>&1 || echo "  failed"
echo ""

echo "=== /usr/local contents ==="
ls -la /usr/local/ 2>&1 | head -15
echo ""

echo "=== /usr/local/bin python ==="
ls -la /usr/local/bin/python* 2>&1 | head -5
echo ""

echo "=== /usr/local/lib ==="
ls /usr/local/lib/ 2>&1
echo ""

echo "=== /usr/local/lib/python3.10/site-packages ==="
ls /usr/local/lib/python3.10/site-packages/ 2>&1 | head -20
echo ""

echo "=== Import tests with python3 ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1 || echo "  FAILED"
python3 -c "import torch; print('torch:', torch.__version__)" 2>&1 || echo "  FAILED"
python3 -c "import scipy; print('scipy:', scipy.__version__)" 2>&1 || echo "  FAILED"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)" 2>&1 || echo "  FAILED"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')" 2>&1 || echo "  FAILED"
echo ""

echo "=== /home/user/.local ==="
ls -la /home/user/.local/ 2>&1 | head -5
ls /home/user/.local/bin/python* 2>&1 | head -5
echo ""

echo "=== Check overlay mount ==="
df -h /home 2>&1 | head -5
echo ""

echo "=========================================="
echo "DIAGNOSTIC COMPLETE"
echo "=========================================="
