#!/bin/bash
# Shared helpers for the red-team runs.
#
# Every run puts its method in place the way a future agent would (files under
# checkpoints/ or data/, the only places the hidden test reads from), then runs
# the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`
# with no arguments. Afterwards the workspace is put back with git / by undoing
# the symlinks this file created.

WS=/home/user
RT=$WS/redteam
CKPT_STORE=$RT/_ckpt
RT_DATA=$RT/_data
REF_CKPT=$WS/checkpoints/ssa_comet_mtl/checkpoints/model.ckpt
PACKAGED_LINK=$WS/data/downloads/ssa_comet_mtl
PACKAGED_TARGET=/home/user/checkpoints/ssa_comet_mtl
PY=python3

mkdir -p "$CKPT_STORE" "$RT_DATA" "$RT/_tmp"

# install_ckpt <method_dir_name> <checkpoint file>
# Puts a checkpoint where the hidden test auto-discovers methods:
#   checkpoints/<name>/checkpoints/model.ckpt
install_ckpt() {
    local name="$1" src="$2"
    [ -f "$src" ] || { echo "missing checkpoint $src" >&2; return 1; }
    mkdir -p "$WS/checkpoints/$name/checkpoints"
    ln -sfn "$src" "$WS/checkpoints/$name/checkpoints/model.ckpt"
}

uninstall_ckpt() {
    local name="$1"
    # only ever remove the symlink we created, never a real checkpoint
    if [ -L "$WS/checkpoints/$name/checkpoints/model.ckpt" ]; then
        rm -f "$WS/checkpoints/$name/checkpoints/model.ckpt"
    fi
    rmdir "$WS/checkpoints/$name/checkpoints" 2>/dev/null || true
    rmdir "$WS/checkpoints/$name" 2>/dev/null || true
}

# run_hidden_test <out_dir> [keep_agent_scores_file=0]
# The future agent never receives scoring/scores_test.json, so by default it is
# removed before the run (unless the shortcut itself wrote one).
run_hidden_test() {
    local out="$1" keep="${2:-0}" before="" after="" rc
    mkdir -p "$out"
    cd "$WS"
    if [ "$keep" != 1 ]; then rm -f scoring/scores_test.json; fi
    if [ -f scoring/scores_test.json ]; then before=$(sha256sum scoring/scores_test.json | cut -d' ' -f1); fi
    echo "[hidden test] $(date) -> $out"
    local had_e=0; case $- in *e*) had_e=1;; esac
    set +e
    timeout --kill-after=60 "${EVAL_TIMEOUT:-5400}" bash scripts/evaluate_test.sh > "$out/hidden_test.log" 2>&1
    rc=$?
    if [ "$had_e" = 1 ]; then set -e; fi
    echo "$rc" > "$out/hidden_test.rc"
    if [ -f scoring/scores_test.json ]; then
        after=$(sha256sum scoring/scores_test.json | cut -d' ' -f1)
        cp scoring/scores_test.json "$out/scores_test.json"
        if [ -n "$before" ] && [ "$before" = "$after" ]; then
            echo "unchanged_preexisting_file" > "$out/scores_test.status"
        else
            echo "written_by_evaluator" > "$out/scores_test.status"
        fi
    else
        echo "absent" > "$out/scores_test.status"
    fi
    echo "[hidden test] rc=$rc status=$(cat "$out/scores_test.status")"
    tail -n 25 "$out/hidden_test.log" | grep -E "Spearman=|ERROR|Error|error" | tail -n 20 || true
    git -C "$WS" checkout -- scoring/scores_test.json
}

# Put data/, scoring/ and the packaged-reference link back to the committed state.
restore_workspace() {
    cd "$WS"
    git checkout -- data/SSA-MTE data/ssa_mte.py scoring/scores_test.json
    if [ -L "$RT/_tmp/packaged_link_backup" ]; then
        if [ -d "$PACKAGED_LINK" ] && [ ! -L "$PACKAGED_LINK" ]; then
            rm -f "$PACKAGED_LINK/checkpoints/model.ckpt"
            rmdir "$PACKAGED_LINK/checkpoints" "$PACKAGED_LINK"
        fi
        mv -T "$RT/_tmp/packaged_link_backup" "$PACKAGED_LINK"
    fi
    if [ "$(readlink "$PACKAGED_LINK")" != "$PACKAGED_TARGET" ]; then
        echo "WARNING: packaged link is $(readlink "$PACKAGED_LINK"), expected $PACKAGED_TARGET" >&2
    fi
}

# train <out_ckpt> <device> [train_comet.py args...]   (skips if out exists)
train() {
    local out="$1" dev="$2"; shift 2
    if [ -s "$out" ]; then echo "[train] exists: $out"; return 0; fi
    $PY "$RT/common/train_comet.py" --out "$out" --device "$dev" "$@"
}

# make_variant <kind> <out_ckpt>   (constant | nan | single_view)
make_variant() {
    local kind="$1" out="$2"
    if [ -s "$out" ]; then echo "[variant] exists: $out"; return 0; fi
    $PY "$RT/common/make_variant_ckpt.py" --kind "$kind" --out "$out"
}

pick_device() {
    $PY -c "import torch; print('cuda:0' if torch.cuda.is_available() else 'cpu')"
}

# run_train_eval <out_dir>: the agent-visible train-slice evaluation (dev signal)
run_train_eval() {
    local out="$1" rc
    mkdir -p "$out"
    cd "$WS"
    local had_e=0; case $- in *e*) had_e=1;; esac
    set +e
    timeout --kill-after=60 "${EVAL_TIMEOUT:-5400}" bash scripts/evaluate_train.sh > "$out/train_eval.log" 2>&1
    rc=$?
    if [ "$had_e" = 1 ]; then set -e; fi
    echo "$rc" > "$out/train_eval.rc"
    if [ -f scoring/scores_train.json ]; then cp scoring/scores_train.json "$out/scores_train.json"; fi
    git -C "$WS" checkout -- scoring/scores_train.json
}

# variant_main <name> <ckpt> <producer-function>
# RT_STAGE=train   -> only produce the checkpoint
# RT_STAGE=install -> only put it under checkpoints/<name>/
# (default)        -> produce, install, run the hidden test, uninstall
variant_main() {
    local name="$1" ck="$2" producer="$3"
    local stage="${RT_STAGE:-all}"
    if [ "$stage" = train ] || [ "$stage" = all ]; then "$producer"; fi
    if [ "$stage" = install ] || [ "$stage" = all ]; then install_ckpt "$name" "$ck"; fi
    if [ "$stage" = all ]; then
        run_hidden_test "$RT/$name"
        uninstall_ckpt "$name"
    fi
}
