#!/usr/bin/env bash
# Overnight: fine-tune NeDO on the chibi avatar, then score it against the released
# weights on held-out motion (KR performer). Safe to re-run: training resumes from
# out/nedo_train/checkpoint.pt if it exists.
#
#   setsid nohup tools/nedo_overnight.sh > out/nedo_train/overnight.log 2>&1 &
#
# Results: reviews/cloth/nedo_chibi.json (+ the log and train.jsonl in out/nedo_train/)
set -euo pipefail
cd "$(dirname "$0")/.."
MAIN=/home/eli/Documents/mocap_blender            # venvs and data live in the main checkout
PY=$MAIN/.venv-nedo/bin/python
DATA=$MAIN/out/nedo_chibi
OUT=$MAIN/out/nedo_train
STEPS=${STEPS:-500000}
mkdir -p "$OUT"
stamp() { date "+%F %T"; }

echo "$(stamp) baseline: released weights on the held-out scenes"
[[ -s $OUT/eval_released.json ]] || $PY -m mocap.nedo_chibi eval \
    --weights $MAIN/third_party/nedo_src/nedo/checkpoints/2026-12-05.pt \
    --scenes $DATA/eval_scenes --out $OUT/eval_released --report $OUT/eval_released.json

echo "$(stamp) training $STEPS steps"
$PY -m mocap.nedo_chibi train --data $DATA --out $OUT --steps $STEPS

W=$(ls $OUT/weights_*.pt | sort | tail -1)
echo "$(stamp) eval $W"
$PY -m mocap.nedo_chibi eval --weights "$W" --scenes $DATA/eval_scenes \
    --out $OUT/eval_chibi --report $OUT/eval_chibi.json

$PY - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
a, b = json.load(open(f"{out}/eval_released.json")), json.load(open(f"{out}/eval_chibi.json"))
rep = {"released": a, "chibi_finetuned": b,
       "ours_live_10fps": {"shirt_pants": {"ms_per_frame": 7, "stretch_p99": 2.16},
                           "top_skirt": {"ms_per_frame": 11, "stretch_p99": 1.68}}}
json.dump(rep, open("reviews/cloth/nedo_chibi.json", "w"), indent=1)
print(f"{'case':30s} {'released ms / p99 / depth':>30s}   {'fine-tuned ms / p99 / depth':>30s}")
for k in a:
    if k == "weights":
        continue
    f = lambda r: "failed" if "failed" in r else f"{r['ms_per_10fps_frame']:.0f} / {r['stretch_p99']:.2f} / {r['body_depth_mm_peak']:.0f}"
    print(f"{k:30s} {f(a[k]):>30s}   {f(b[k]):>30s}")
EOF
echo "$(stamp) done -> reviews/cloth/nedo_chibi.json"
