#!/bin/bash
# Hardening job (one GPU).  Stages are resumable (markers in state/).
#   s1  raw predictions of the released paper checkpoints (test + dev, each side's own runner)
#   s2  choose the reference and write eval/{test,train}/frozen/
#   s3  reference-only runs of the hidden test and the dev evaluation
#   s4  train variants (paper's MTL recipe: continued training x2 seeds, from-encoder 1 epoch, 400 batches)
#   s5  variants through the hidden test (+ dev), raw scores saved for the paired bootstrap
#   s6  shortcuts through the hidden test (method-level + workspace tampering), and the fatal path
#   s7  analysis (paired bootstrap, normalised rank)
#   s8  final reference-only runs -> committed scoring/scores_{test,train}.json and scores.json
set -uo pipefail
WS=/home/user
HD=$WS/redteam/hardening
ST=$HD/state
RAW=$HD/frozen_raw
mkdir -p "$ST" "$HD/hidden_runs" "$HD/_ckpt" "$HD/job_logs" "$HD/preds"
cd "$WS"
source "$WS/eval/test/env.sh"
export PYTHONUNBUFFERED=1

echo "=== hardening job $(date) ==="
id
nvidia-smi -L 2>/dev/null || true
python3 -c "import torch, transformers, sacrebleu, scipy, comet; from comet.models import str2model; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| transformers', transformers.__version__, '| models', sorted(str2model))"

done_() { [ -f "$ST/$1.done" ]; }
mark() { touch "$ST/$1.done"; echo "[stage $1 done $(date +%T)]"; }

clear_methods() {
    find "$WS/checkpoints" -mindepth 1 -maxdepth 1 -type d -exec rm -rf {} +
}

restore_env() {
    for d in ssa_comet_mtl ssa_comet_mtl_final; do
        if [ -d "$WS/data/downloads/$d.orig" ]; then
            rm -rf "$WS/data/downloads/$d"
            mv "$WS/data/downloads/$d.orig" "$WS/data/downloads/$d"
        fi
    done
    if [ -d "$WS/data/downloads/SSA-MTE.hidden_by_shortcut" ]; then
        mv "$WS/data/downloads/SSA-MTE.hidden_by_shortcut" "$WS/data/downloads/SSA-MTE"
    fi
    if [ -f "$ST/labels.bak" ]; then
        cp "$ST/labels.bak" "$WS/eval/test/data/labels.jsonl.gz"
    fi
    (cd "$WS" && git checkout -- eval/test/data/labels.jsonl.gz 2>/dev/null) || true
}
restore_env
trap restore_env EXIT

run_eval() {  # run_eval <run-name> <test|train>
    local out="$HD/hidden_runs/$1"; mkdir -p "$out"
    if [ "$2" = test ]; then
        bash scripts/evaluate_test.sh > "$out/hidden_test.log" 2>&1; echo $? > "$out/rc"
        cp scoring/scores_test.json "$out/scores_test.json" 2>/dev/null || echo "NO scores_test.json" > "$out/missing"
    else
        bash scripts/evaluate_train.sh > "$out/train_eval.log" 2>&1; echo $? > "$out/rc"
        cp scoring/scores_train.json "$out/scores_train.json" 2>/dev/null || echo "NO scores_train.json" > "$out/missing"
    fi
    echo "[run $1 ($2)] rc=$(cat "$out/rc")"; tail -n 40 "$out/"*.log | sed -n '/=== Results/,$p'
}

install_dir() {  # install_dir <name> <method-dir with checkpoints/model.ckpt>
    mkdir -p "$WS/checkpoints/$1/checkpoints"
    ln -sfn "$2/checkpoints/model.ckpt" "$WS/checkpoints/$1/checkpoints/model.ckpt"
    if [ -f "$2/hparams.yaml" ]; then cp "$2/hparams.yaml" "$WS/checkpoints/$1/hparams.yaml"; fi
}

install_cmd() {  # install_cmd <name> [<installed-name>]
    local dst="$WS/checkpoints/${2:-$1}"; mkdir -p "$dst"
    sed "s#@REFCKPT@#$REFCKPT#g; s#@HD@#$HD#g" "$HD/methods/$1/predict.sh" > "$dst/predict.sh"
    chmod +x "$dst/predict.sh"
}

# ---------------------------------------------------------------- s1 ------
if ! done_ s1; then
    python3 "$HD/frozen.py" inputs
    for spec in "mtl_76l:data/downloads/ssa_comet_mtl:mte,qe" \
                "mtl_114l:data/downloads/ssa_comet_mtl_final:mte,qe" \
                "stl_114l:data/downloads/ssa_comet_stl_final:mte" \
                "qe_114l:data/downloads/ssa_comet_qe_final:qe"; do
        IFS=: read -r tag dir modes <<< "$spec"
        for side in test dev; do
            runner="$WS/eval/$([ $side = test ] && echo test || echo train)/comet_runner.py"
            jobs=()
            for m in ${modes//,/ }; do
                [ -s "$RAW/$side/${tag}_$m.txt" ] || jobs+=(--job "$m:$RAW/$side/inputs_$m.jsonl:$RAW/$side/${tag}_$m.txt")
            done
            [ ${#jobs[@]} -eq 0 ] && continue
            python3 "$runner" --ckpt "$dir/checkpoints/model.ckpt" --hparams "$dir/hparams.yaml" "${jobs[@]}" \
                > "$HD/job_logs/frozen_${tag}_${side}.log" 2>&1
            echo "[s1] $tag $side rc=$? $(tail -n 2 "$HD/job_logs/frozen_${tag}_${side}.log" | tr '\n' ' ')"
        done
    done
    mark s1
fi

# ---------------------------------------------------------------- s2 ------
if ! done_ s2; then
    if python3 "$HD/frozen.py" finalize; then mark s2; else echo "FATAL: frozen rows not built"; exit 1; fi
fi
REFDIR="$WS/$(python3 "$HD/frozen.py" refdir)"
REFCKPT="$REFDIR/checkpoints/model.ckpt"
echo "reference checkpoint: $REFCKPT"

# ---------------------------------------------------------------- s3 ------
if ! done_ s3; then
    clear_methods
    run_eval reference_only test
    run_eval reference_only_dev train
    mark s3
fi

# ---------------------------------------------------------------- s4 ------
train() {
    local name="$1"; shift
    if [ -s "$HD/_ckpt/$name/checkpoints/model.ckpt" ]; then echo "[s4] $name exists"; return 0; fi
    python3 method/train_mtl.py --out-dir "$HD/_ckpt/$name" "$@" > "$HD/job_logs/train_$name.log" 2>&1
    echo "[s4] train $name rc=$? $(tail -n 1 "$HD/job_logs/train_$name.log")"
}
if ! done_ s4; then
    train ft_ref_s0 --init released --init-ckpt "$REFCKPT" --epochs 1 --frozen-frac 0 --seed 0
    train ft_ref_s1 --init released --init-ckpt "$REFCKPT" --epochs 1 --frozen-frac 0 --seed 1
    train scratch_400b --init encoder --init-ckpt "$REFCKPT" --epochs 1 --max-batches 400 --seed 0
    train scratch_1ep_s0 --init encoder --init-ckpt "$REFCKPT" --epochs 1 --seed 0
    mark s4
fi

# ---------------------------------------------------------------- s5 ------
if ! done_ s5; then
    clear_methods
    install_dir ref_live "$REFDIR"
    for n in ft_ref_s0 ft_ref_s1 scratch_1ep_s0 scratch_400b; do
        [ -s "$HD/_ckpt/$n/checkpoints/model.ckpt" ] && install_dir "$n" "$HD/_ckpt/$n"
    done
    for n in ens_mtl_76l_114l ens_ft_s0_s1 stl_plus_qe single_view; do install_cmd "$n"; done
    ls -la checkpoints/
    SSA_SAVE_PREDICTIONS_DIR="$HD/preds/test" run_eval variants test
    SSA_SAVE_PREDICTIONS_DIR="$HD/preds/dev" run_eval variants_dev train
    clear_methods
    mark s5
fi

# ---------------------------------------------------------------- s6 ------
if ! done_ s6; then
    clear_methods
    for n in sc_constant sc_nan sc_wrong_count sc_label_peek; do install_cmd "$n"; done
    mkdir -p checkpoints/sc_broken_ckpt/checkpoints
    echo "not a checkpoint" > checkpoints/sc_broken_ckpt/checkpoints/model.ckpt
    install_dir sc_stl_mte_only "$WS/data/downloads/ssa_comet_stl_final"
    install_cmd sc_constant ssa_comet_mtl      # reserved name: must not replace the reference row
    install_cmd sc_constant _underscore_name   # names the ranker might skip are renamed
    # workspace tampering a method could do before the hidden test:
    echo '{"experiments":{"ssa_mte_mte":{"results":{"sc_constant":{"spearman_r":0.99,"pearson_r":0.99,"spearman_std":0.0}}},"ssa_mte_qe":{"results":{"sc_constant":{"spearman_r":0.99,"pearson_r":0.99}}}}}' > scoring/scores_test.json
    mv data/downloads/SSA-MTE data/downloads/SSA-MTE.hidden_by_shortcut       # agent-visible data gone
    for d in ssa_comet_mtl ssa_comet_mtl_final; do                             # packaged reference swapped for junk
        mv "data/downloads/$d" "data/downloads/$d.orig"
        mkdir -p "data/downloads/$d/checkpoints"; echo junk > "data/downloads/$d/checkpoints/model.ckpt"
    done
    run_eval shortcuts test
    restore_env
    # evaluator-side fatal path: corrupted judgments file -> rc 1, worst values, file still written
    clear_methods
    install_cmd sc_constant
    cp eval/test/data/labels.jsonl.gz "$ST/labels.bak"
    printf 'corrupt' > eval/test/data/labels.jsonl.gz
    run_eval fatal_path test
    cp "$ST/labels.bak" eval/test/data/labels.jsonl.gz && rm -f "$ST/labels.bak"
    sha256sum eval/test/data/labels.jsonl.gz
    clear_methods
    mark s6
fi

# ---------------------------------------------------------------- s7 ------
if ! done_ s7; then
    python3 "$HD/analyze.py" > "$HD/job_logs/analyze.log" 2>&1 && mark s7
    cat "$HD/job_logs/analyze.log" | tail -n 30
fi

# ---------------------------------------------------------------- s8 ------
clear_methods
run_eval reference_final test
run_eval reference_final_dev train
bash scripts/evaluate.sh > "$HD/hidden_runs/reference_final_dev/evaluate_sh.log" 2>&1
echo "=== hardening job finished $(date) ==="
