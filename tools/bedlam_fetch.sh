#!/bin/bash
# BEDLAM v1 for the distilled student (reviews/distill/bedlam_plan.md). Run it yourself: it asks
# for your BEDLAM and SMPL-X logins and posts them to download.is.tue.mpg.de, exactly as
# BEDLAM's own fetch_*.sh scripts do. Nothing is stored.
#
#   bash tools/bedlam_fetch.sh sizes   # print each file's size, download nothing
#   bash tools/bedlam_fetch.sh smoke   # download the smoke subset to out/bedlam/ (resumable)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-sizes}
DEST=out/bedlam
HOST="https://download.is.tue.mpg.de/download.php"

urle() { python3 -c 'import sys, urllib.parse; print(urllib.parse.quote(sys.argv[1], safe=""))' "$1"; }

read -p "BEDLAM username (email): " BU
read -s -p "BEDLAM password: " BP; echo
read -p "SMPL-X username (email, Enter to skip): " XU
XP=""; [ -n "$XU" ] && { read -s -p "SMPL-X password: " XP; echo; }

SMOKE_BEDLAM=(
  bedlam_labels/all_npz_12_training.zip
  bedlam_images_train/20221013_3_250_batch01hand_static_bigOffice_6fps.tar
)
SMOKE_SMPLX=(models_smplx_v1_1.zip)
# the rest of the v1 training images (BEDLAM's fetch_training_data.sh), sizes only
ALL_IMAGES=(
  20221010_3-10_500_batch01hand_zoom_suburb_d_6fps 20221010_3_1000_batch01hand_6fps
  20221011_1_250_batch01hand_closeup_suburb_a_6fps 20221011_1_250_batch01hand_closeup_suburb_b_6fps
  20221011_1_250_batch01hand_closeup_suburb_c_6fps 20221011_1_250_batch01hand_closeup_suburb_d_6fps
  20221012_1_500_batch01hand_closeup_highSchoolGym_6fps 20221012_3-10_500_batch01hand_zoom_highSchoolGym_6fps
  20221013_3-10_500_batch01hand_static_highSchoolGym_6fps 20221013_3_250_batch01hand_orbit_bigOffice_6fps
  20221013_3_250_batch01hand_static_bigOffice_6fps 20221014_3_250_batch01hand_orbit_archVizUI3_time15_6fps
  20221015_3_250_batch01hand_orbit_archVizUI3_time10_6fps 20221015_3_250_batch01hand_orbit_archVizUI3_time12_6fps
  20221015_3_250_batch01hand_orbit_archVizUI3_time19_6fps 20221017_3_1000_batch01hand_6fps
  20221018_3-8_250_batch01hand_pitchDown52_stadium_6fps 20221018_3-8_250_batch01hand_pitchUp52_stadium_6fps
  20221019_1_250_highbmihand_closeup_suburb_b_6fps 20221019_1_250_highbmihand_closeup_suburb_c_6fps
  20221019_3-8_1000_highbmihand_static_suburb_d_6fps 20221019_3_250_highbmihand_6fps
  20221020-3-8_250_highbmihand_zoom_highSchoolGym_a_6fps
)

size_of() {   # domain user pass sfile -> bytes (from a 1-byte range request), or "?"
  local h
  h=$(curl -sS -L -r 0-0 -o /dev/null -D - --data "username=$(urle "$2")&password=$(urle "$3")" \
      "$HOST?domain=$1&resume=1&sfile=$4" 2>/dev/null | tr -d '\r' | grep -i '^content-range:' | tail -1 || true)
  [ -n "$h" ] && echo "${h##*/}" || echo "?"
}
human() { [ "$1" = "?" ] && echo "?" || numfmt --to=iec --suffix=B "$1"; }

if [ "$MODE" = sizes ]; then
  total=0
  for f in "${SMOKE_BEDLAM[@]}"; do s=$(size_of bedlam "$BU" "$BP" "$f"); echo "smoke  $(human "$s")  $f"; [ "$s" != "?" ] && total=$((total + s)); done
  [ -n "$XU" ] && for f in "${SMOKE_SMPLX[@]}"; do s=$(size_of smplx "$XU" "$XP" "$f"); echo "smoke  $(human "$s")  $f"; [ "$s" != "?" ] && total=$((total + s)); done
  echo "smoke subset total: $(numfmt --to=iec --suffix=B $total)"
  all=0
  for f in "${ALL_IMAGES[@]}"; do s=$(size_of bedlam "$BU" "$BP" "bedlam_images_train/$f.tar"); echo "full   $(human "$s")  $f.tar"; [ "$s" != "?" ] && all=$((all + s)); done
  echo "all v1 6 fps training images: $(numfmt --to=iec --suffix=B $all)   (free here: $(df -h --output=avail . | tail -1 | tr -d ' '))"
  echo "A '?' means the server gave no size: check the login, or that the file name still exists on the download page."
  exit 0
fi

[ "$MODE" = smoke ] || { echo "usage: $0 sizes|smoke"; exit 2; }
mkdir -p "$DEST"
get() {   # domain user pass sfile
  wget --post-data "username=$(urle "$2")&password=$(urle "$3")" "$HOST?domain=$1&resume=1&sfile=$4" \
       -O "$DEST/$(basename "$4")" --continue
}
for f in "${SMOKE_BEDLAM[@]}"; do get bedlam "$BU" "$BP" "$f"; done
[ -n "$XU" ] && for f in "${SMOKE_SMPLX[@]}"; do get smplx "$XU" "$XP" "$f"; done
echo "done: $(du -sh "$DEST" | cut -f1) in $DEST (unpack: unzip/tar there)"
