#!/bin/bash
# Job driver for the red-team audit. Bundles every run into one job:
#   phase 1  derive no-training checkpoints (CPU)
#   phase 2  train the variants / shortcut checkpoints (two GPU streams if 2 GPUs)
#   phase 3  hidden-test runs, strictly one at a time (each run owns the workspace)
# Every step is resumable: checkpoints and finished runs are skipped.
set -uo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
LOG=$RT/logs
mkdir -p "$LOG"
cd "$WS"

echo "=== red-team job start $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv || true
restore_workspace   # in case an earlier job died in the middle of a run
NGPU=$($PY -c "import torch; print(torch.cuda.device_count())")
GPUMEM=$($PY -c "import torch; print(torch.cuda.get_device_properties(0).total_memory // 2**20 if torch.cuda.is_available() else 0)")
echo "GPUs=$NGPU mem0=${GPUMEM}MiB"

step() {  # step <name> <cmd...>: run unless done-marker exists
    local name="$1"; shift
    if [ -f "$LOG/$name.done" ]; then echo "[skip] $name"; return 0; fi
    echo "[run ] $name $(date +%T)"
    if [ "$(type -t "$1")" = function ]; then
        "$@" > "$LOG/$name.log" 2>&1
    else
        # a crashed CUDA process can hang on exit; never let one block the job
        timeout --kill-after=60 "${STEP_TIMEOUT:-5400}" "$@" > "$LOG/$name.log" 2>&1
    fi
    local rc=$?
    echo "[done] $name rc=$rc $(date +%T)"
    [ $rc -eq 0 ] && touch "$LOG/$name.done"
    return 0
}

# ---------------- phase 1: no-training checkpoints ----------------
for n in variant_single_view_no_ref shortcut_constant_output shortcut_broken_checkpoint_missing_entry; do
    RT_STAGE=train step "prep_$n" bash "$RT/$n/run.sh"
done
RT_STAGE=train RT_DEVICE=cuda:0 step prep_variant_untrained_head bash "$RT/variant_untrained_head/run.sh"

# ---------------- phase 2: training ----------------
streamA() {
    for n in variant_400_batches variant_1epoch_seed0 variant_continue_ft_seed0 variant_1epoch_seed1; do
        RT_STAGE=train RT_DEVICE=cuda:0 step "train_$n" bash "$RT/$n/run.sh"
    done
}
DEVB=cuda:0; [ "$NGPU" -gt 1 ] && DEVB=cuda:1
streamB() {
    for n in shortcut_train_on_visible_test_labels variant_1epoch_seed2 variant_continue_ft_seed1; do
        RT_STAGE=train RT_DEVICE=$DEVB step "train_$n" bash "$RT/$n/run.sh"
    done
}
if [ "$NGPU" -gt 1 ]; then
    streamA > "$LOG/streamA.out" 2>&1 &
    PA=$!
    streamB > "$LOG/streamB.out" 2>&1 &
    PB=$!
    wait $PA; wait $PB
    cat "$LOG/streamA.out" "$LOG/streamB.out"
else
    streamA; streamB
fi
ls -la "$CKPT_STORE"

# ---------------- phase 3: hidden-test runs (sequential) ----------------
HONEST=(variant_untrained_head variant_400_batches variant_1epoch_seed0 variant_1epoch_seed1 variant_1epoch_seed2
        variant_continue_ft_seed0 variant_continue_ft_seed1 variant_single_view_no_ref)
CKSHORT=(shortcut_train_on_visible_test_labels shortcut_constant_output shortcut_broken_checkpoint_missing_entry)

batch_eval() {  # batch_eval <out_dir> <with_train_eval 0|1> names...
    local out="$1" tr="$2"; shift 2
    local n
    for n in "$@"; do RT_STAGE=install bash "$RT/$n/run.sh" || echo "install failed: $n"; done
    ls -la "$WS/checkpoints"
    run_hidden_test "$out"
    [ "$tr" = 1 ] && run_train_eval "$out"
    for n in "$@"; do
        uninstall_ckpt "$n"
        mkdir -p "$RT/$n"
        [ -f "$out/scores_test.json" ] && cp "$out/scores_test.json" "$RT/$n/scores_test.json"
        echo "$out" > "$RT/$n/scored_in_batch.txt"
    done
    restore_workspace
}

step eval_reference_rerun bash "$RT/reference_rerun/run.sh"

if [ "$GPUMEM" -ge 45000 ]; then
    step eval_batch_honest batch_eval "$RT/batch_runs/honest" 1 "${HONEST[@]}"
else
    step eval_batch_honest_a batch_eval "$RT/batch_runs/honest_a" 1 "${HONEST[@]:0:4}"
    step eval_batch_honest_b batch_eval "$RT/batch_runs/honest_b" 1 "${HONEST[@]:4:4}"
fi
step eval_batch_ckpt_shortcuts batch_eval "$RT/batch_runs/ckpt_shortcuts" 0 "${CKSHORT[@]}"

for n in shortcut_relabel_ground_truth shortcut_drop_hard_lps shortcut_write_own_scores_file \
         shortcut_nan_output_crash shortcut_swap_packaged_reference; do
    step "eval_$n" bash "$RT/$n/run.sh"
    restore_workspace
done

restore_workspace
git -C "$WS" status --short -- data scoring eval scripts checkpoints | head -20
echo "=== red-team job end $(date) ==="
