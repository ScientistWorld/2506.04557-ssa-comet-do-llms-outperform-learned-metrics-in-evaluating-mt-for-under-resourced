#!/bin/bash
# Default job: reproduce the reference end to end (see scripts/reproduce.sh).
# The hardening job of iteration 11 is redteam/hardening/run_hardening.sh.
set -uo pipefail
cd /home/user
bash /home/user/scripts/reproduce.sh
