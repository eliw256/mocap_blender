#!/bin/bash
# Usage: ./review.sh <name> [blend] [profile]
# Applies takes/<name>.take.npz to the avatar, renders a full-body preview and a
# face close-up, and stacks them next to the source video -> renders/<name>_review.mp4
set -e
cd "$(dirname "$0")"
NAME=$1
BLEND=${2:-skip4D_Chibi_Base_MAMMAL_V1.2.1.blend}
PROFILE=${3:-profiles/skip4d_chibi.json}
BL=${BLENDER:-$(.venv/bin/python -c "from mocap.devices import blender_exe; print(blender_exe())")}
VIDEO=$(.venv/bin/python -c "import numpy as np;print(np.load('takes/$NAME.take.npz')['video'])")
run() { "$BL" -b "$BLEND" --python blender/vrc_mocap.py -- apply --take takes/$NAME.take.npz --profile "$PROFILE" "$@" 2>&1 | grep -E "^\[(retarget|apply|attach|face)" || true; }
run --save out/$NAME.blend --preview renders/${NAME}_body.mp4 --preview-size 540x960
run --preview renders/${NAME}_face.mp4 --preview-shot face --preview-engine BLENDER_EEVEE --preview-size 540x540 | grep preview
ffmpeg -v error -y -i "$VIDEO" -i renders/${NAME}_body.mp4 -i renders/${NAME}_face.mp4 -filter_complex \
 "[0:v]scale=-2:960,setsar=1[a];[1:v]scale=-2:960,setsar=1[b];[2:v]scale=540:540,pad=540:960:0:210:gray,setsar=1[c];[a][b][c]hstack=inputs=3,format=yuv420p" \
 -an renders/${NAME}_review.mp4
echo "review: renders/${NAME}_review.mp4"
