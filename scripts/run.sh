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

echo "=== Python 3 availability ==="
for py in python python3 python3.10 python3.12 /usr/bin/python3 /usr/bin/python3.10 /usr/bin/python3.12 /usr/local/bin/python3 /usr/local/bin/python3.10 /usr/local/bin/python3.12; do
    if command -v $py &>/dev/null 2>&1; then
        version=$($py --version 2>&1) || version="N/A"
        echo "  FOUND: $py -> $version"
    fi
done
echo ""

echo "=== Default python3 ==="
which python3 2>&1 || echo "  python3 not in PATH"
python3 --version 2>&1 || echo "  python3 failed"
echo ""

echo "=== sys.path for default python3 ==="
python3 -c "import sys; [print(' ', p) for p in sys.path]" 2>&1 || echo "  failed"
echo ""

echo "=== Check /usr/local ==="
ls -la /usr/local/ 2>&1 | head -15
echo ""

echo "=== Check /usr/local/bin ==="
ls -la /usr/local/bin/ 2>&1 | grep -E "python|pip" | head -10
echo ""

echo "=== Check /usr/local/lib ==="
ls /usr/local/lib/ 2>&1
echo ""

echo "=== Check /usr/local/lib/python3.10 ==="
ls /usr/local/lib/python3.10/ 2>&1 | head -10
echo ""

echo "=== Check /usr/local/lib/python3.10/site-packages for packages ==="
ls /usr/local/lib/python3.10/site-packages/ 2>&1 | grep -E "numpy|torch|comet|scipy" | head -10
echo ""

echo "=== Check /home/user/.local ==="
ls -la /home/user/.local/ 2>&1 | head -5
echo ""

echo "=== Try importing key packages with default python3 ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1 || echo "  numpy FAILED"
python3 -c "import torch; print('torch:', torch.__version__)" 2>&1 || echo "  torch FAILED"
python3 -c "import scipy; print('scipy:', scipy.__version__)" 2>&1 || echo "  scipy FAILED"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)" 2>&1 || echo "  sacrebleu FAILED"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')" 2>&1 || echo "  comet FAILED"
echo ""

echo "=== Check overlay mount ==="
df -h /usr/local 2>&1 | head -5
mount | grep -E "overlay|usr" 2>&1 | head -5
echo ""

echo "=== Check for python in /home/user/.local/bin ==="
ls -la /home/user/.local/bin/python* 2>&1 | head -5
/home/user/.local/bin/python3.12 --version 2>&1 || echo "  failed"
echo ""

echo "=== Try importing with PYTHONPATH hack ==="
export PYTHONPATH="/home/user/.local:$PYTHONPATH"
python3 -c "import sys; print('sys.path:'); [print(' ', p) for p in sys.path]" 2>&1 || echo "  failed"
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1 || echo "  numpy FAILED"
echo ""

echo "=========================================="
echo "DIAGNOSTIC COMPLETE"
echo "=========================================="
