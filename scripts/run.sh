#!/bin/bash
# TEMPORARY (red-team iteration): runs the red-team job driver. Restored to the
# committed reproduction script at the end of the iteration.
set -uo pipefail
cd /home/user
bash /home/user/redteam/run_all.sh
