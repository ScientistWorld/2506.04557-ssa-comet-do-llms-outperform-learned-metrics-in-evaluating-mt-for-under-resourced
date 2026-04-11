#!/bin/bash
# Environment setup — runs inside container at build time.
# Minimal: verify packages are available at /home/user/.local (GPFS).
# Python 3.12 is installed in the container via container.def %post.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Base image: library:ubuntu:22.04 with Python 3.12"
echo "Python packages: /home/user/.local (verified at job runtime)"

# Verify Python exists
python3 --version

echo "=== Setup complete ==="
