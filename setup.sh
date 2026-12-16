#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon) or Linux (optionally with an NVIDIA GPU).
#
#   ./setup.sh            tracking environment (.venv) + MediaPipe models
#   ./setup.sh --sam3d    also SAM 3D Body (.venv-sam3d + Meta's code + gated weights)
#
# Needs: uv (https://docs.astral.sh/uv/), ffmpeg, git, curl. Blender is found
# automatically (PATH, /Applications, /snap) or set BLENDER=/path/to/blender.
# Check what will be used with:  .venv/bin/python -m mocap.devices
set -euo pipefail
cd "$(dirname "$0")"

SAM3D=0
[[ "${1:-}" == "--sam3d" ]] && SAM3D=1
OS=$(uname -s)
NVIDIA=0
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1 && NVIDIA=1
for tool in uv ffmpeg git curl; do
  command -v "$tool" >/dev/null || { echo "missing: $tool"; exit 1; }
done
echo "== platform: $OS, NVIDIA GPU: $NVIDIA"

# ---------------------------------------------------------------- tracking env
# ONNX Runtime: the CUDA build on NVIDIA machines (RTMW3D ~3x faster), the regular
# build elsewhere (it includes Apple's CoreML provider on macOS). Never both: they
# install the same Python module and conflict.
ORT=onnxruntime
# the [cuda,cudnn] extra brings CUDA 13 + cuDNN 9 as wheels; without them onnxruntime-gpu
# silently runs RTMW3D on the CPU (154 ms/frame instead of 31 on an RTX 2070 SUPER)
[[ "$OS" == "Linux" && $NVIDIA == 1 ]] && ORT="onnxruntime-gpu[cuda,cudnn]"
[[ -x .venv/bin/python ]] || uv venv --python 3.12 .venv   # never wipe an existing env
uv pip install --python .venv/bin/python \
  "mediapipe==1.2.3" "opencv-python-headless>=4.10" "numpy>=2" "scipy>=1.13" rtmlib "$ORT"

# MediaPipe task models (official Google storage)
mkdir -p mocap/models
B=https://storage.googleapis.com/mediapipe-models
for u in pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task \
         pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task \
         face_landmarker/face_landmarker/float16/latest/face_landmarker.task \
         hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task \
         holistic_landmarker/holistic_landmarker/float16/latest/holistic_landmarker.task \
         image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite; do
  f="mocap/models/$(basename "$u")"
  [[ -s "$f" ]] || curl -sfL "$B/$u" -o "$f"
done
echo "== tracking env ready:"
.venv/bin/python -m mocap.devices

[[ $SAM3D == 0 ]] && { echo "(run './setup.sh --sam3d' to add SAM 3D Body)"; exit 0; }

# ---------------------------------------------------------------- SAM 3D Body
# Meta's code, pinned to the commit this tool was built and tested against.
SAM_COMMIT=b5c765a0d89d789985e186d396315e7590887b94
mkdir -p third_party
if [[ ! -d third_party/sam-3d-body ]]; then
  git clone https://github.com/facebookresearch/sam-3d-body.git third_party/sam-3d-body
fi
git -C third_party/sam-3d-body fetch -q origin "$SAM_COMMIT" 2>/dev/null || true
git -C third_party/sam-3d-body checkout -q "$SAM_COMMIT"

# PyTorch: on Linux the default PyPI wheel ships with CUDA; on macOS it has MPS.
[[ -x .venv-sam3d/bin/python ]] || uv venv --python 3.11 .venv-sam3d
uv pip install --python .venv-sam3d/bin/python torch torchvision \
  pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill pandas rich \
  hydra-core pyrootutils webdataset chump "networkx==3.2.1" roma joblib appdirs cython \
  jsonlines xtcocotools loguru optree fvcore pycocotools huggingface_hub omegaconf \
  braceexpand trimesh
.venv-sam3d/bin/python - <<'PY'
import torch
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print(f"== SAM 3D Body env ready: torch {torch.__version__}, device {dev}"
      + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else ""))
PY

# Gated weights: needs approved access + `hf auth login` on this machine.
if .venv-sam3d/bin/python -c "from huggingface_hub import hf_hub_download as d; d('facebook/sam-3d-body-dinov3','model_config.yaml')" 2>/dev/null; then
  echo "== downloading SAM 3D Body weights (2.8 GB)..."
  .venv-sam3d/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('facebook/sam-3d-body-dinov3'))"
else
  echo "!! No access to facebook/sam-3d-body-dinov3 yet on this machine."
  echo "   Request access on huggingface.co (if not already approved), then log in with"
  echo "   '.venv-sam3d/bin/hf auth login' (or a global 'hf auth login'),"
  echo "   then re-run: ./setup.sh --sam3d"
fi
