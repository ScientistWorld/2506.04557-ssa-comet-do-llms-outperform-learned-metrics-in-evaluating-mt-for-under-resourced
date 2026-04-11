#!/bin/bash
# Environment setup — runs inside container at build time.
# Minimal: just verify the container is usable. Packages from /home/user/.local are
# verified at job runtime (run.sh), not here.

set -e

echo "=== SSA-COMET Environment Setup ==="
echo "Base image: /home/user/environment/container.sif (pre-built)"
echo "Python packages: /home/user/.local (verified at job runtime)"

# Verify Python exists in base image
python3 --version

echo "=== Setup complete ==="
