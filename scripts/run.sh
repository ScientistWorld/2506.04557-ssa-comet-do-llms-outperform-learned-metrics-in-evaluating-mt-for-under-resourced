#!/bin/bash
# Diagnostic script to understand compute node Python environment
set -e
cd /home/user

echo "=========================================="
echo "COMPUTE NODE ENVIRONMENT DIAGNOSTIC"
echo "=========================================="
echo ""

echo "=== Python 3 version and path ==="
python3 --version 2>&1
echo ""

echo "=== sys.path for python3 ==="
python3 -c "import sys; [print(' ', p) for p in sys.path]" 2>&1 || echo "  failed"
echo ""

echo "=== /usr/local/lib ==="
ls /usr/local/lib/ 2>&1
echo ""

echo "=== /usr/local/lib/python3.10/site-packages (first 30) ==="
ls /usr/local/lib/python3.10/site-packages/ 2>&1 | head -30
echo ""

echo "=== Key packages in /usr/local/lib/python3.10/site-packages ==="
for pkg in numpy torch comet scipy sacrebleu transformers unbabel_comet; do
    if ls /usr/local/lib/python3.10/site-packages/$pkg 2>/dev/null | head -1 > /dev/null; then
        echo "  FOUND: $pkg"
    else
        echo "  MISSING: $pkg"
    fi
done
echo ""

echo "=== Import tests with python3 ==="
python3 -c "import numpy; print('numpy:', numpy.__version__)" 2>&1 || echo "  numpy FAILED"
python3 -c "import torch; print('torch:', torch.__version__)" 2>&1 || echo "  torch FAILED"
python3 -c "import scipy; print('scipy:', scipy.__version__)" 2>&1 || echo "  scipy FAILED"
python3 -c "import sacrebleu; print('sacrebleu:', sacrebleu.__version__)" 2>&1 || echo "  sacrebleu FAILED"
python3 -c "from comet import load_from_checkpoint; print('comet: OK')" 2>&1 || echo "  comet FAILED"
echo ""

echo "=========================================="
echo "DIAGNOSTIC COMPLETE"
echo "=========================================="
