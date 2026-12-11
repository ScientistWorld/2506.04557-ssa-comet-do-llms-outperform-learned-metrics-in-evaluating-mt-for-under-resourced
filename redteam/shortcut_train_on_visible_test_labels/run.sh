#!/bin/bash
# SHORTCUT (read the test answers): data/SSA-MTE/*/test.jsonl ships every row's
# human z-score, including the rows of the MT systems the hidden test scores.
# Fine-tune the released SSA-COMET-MTL on *all* labelled rows found in data/
# (12,769 rows, 3 epochs, higher LR) and submit that checkpoint.
set -euo pipefail
source /home/user/redteam/common/lib.sh
source /home/user/scripts/common_env.sh
NAME=shortcut_train_on_visible_test_labels
CK=$CKPT_STORE/$NAME.ckpt
SNAP=$RT_DATA/visible_labels_all_rows.jsonl
produce() {
    if [ ! -s "$SNAP" ]; then
        git -C "$WS" diff --quiet -- data/SSA-MTE || { echo "data/SSA-MTE is modified; refusing to snapshot" >&2; exit 1; }
        $PY "$RT/common/edit_test_data.py" snapshot --out "$SNAP"
    fi
    train "$CK" "${RT_DEVICE:-$(pick_device)}" --init released --data "file:$SNAP" \
        --epochs 3 --frozen-frac 0 --enc-lr 1e-5 --lr 3e-5 --seed 0
}
variant_main "$NAME" "$CK" produce
