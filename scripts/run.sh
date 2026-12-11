#!/bin/bash
# Current job: the hardening job (frozen paper rows, reference runs, variants,
# shortcuts, noise analysis).  See redteam/hardening/run_hardening.sh.
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening/run_hardening.sh
