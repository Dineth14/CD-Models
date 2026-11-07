#!/usr/bin/env bash
# Download / verify the WHU-CD (building CHANGE detection) archive. Resumable, retrying, never deletes a partial file.
#   scripts/datasets/download_whu_cd.sh [DEST]   (default DEST: /marc-projects/hsi/Datasets/_downloads)
# Source A (preferred): official Wuhan University  https://gpcv.whu.edu.cn/data/building_dataset.html
#   -> "Building change detection dataset_add.zip" (NOT the building *extraction* archives on the same page)
# Source B (fallback):  Kaggle mirror mdrifaturrahman33/whu-cd-datasetunmodified-from-website (anonymous API 404s; needs login)
# Extraction is separate and safe: scripts/datasets/extract_whu_cd_whole.py
set -u
DEST="${1:-/marc-projects/hsi/Datasets/_downloads}"
OFFICIAL_URL="https://gpcv.whu.edu.cn/data/Building%20change%20detection%20dataset_add.zip"
KAGGLE_URL="https://www.kaggle.com/api/v1/datasets/download/mdrifaturrahman33/whu-cd-datasetunmodified-from-website"
OFFICIAL="$DEST/whu_official/whu_cd_add.zip"
KAGGLE="$DEST/whu_kaggle/whu-cd-datasetunmodified-from-website.zip"
NEED_GB=16

mkdir -p "$DEST/whu_official" "$DEST/whu_kaggle" || { echo "cannot create $DEST"; exit 2; }
t="$DEST/.write_test.$$"; if ! : > "$t" 2>/dev/null; then echo "DEST not writable: $DEST"; exit 2; fi; rm -f "$t"
avail_gb=$(df -P --block-size=1G "$DEST" | awk 'NR==2{print $4}')
echo "dest=$DEST free=${avail_gb}G (need >= ${NEED_GB}G if a download is required)"

check_zip() {  # central-directory check: readable zip, expected change-detection layout
  python3 - "$1" <<'PY'
import sys, zipfile
try:
    z = zipfile.ZipFile(sys.argv[1]); names = [i.filename for i in z.infolist()]
except Exception as e:
    print("INVALID", e); sys.exit(1)
ok = any("change_label" in n for n in names) and any("whole_image" in n for n in names)
print("zip entries", len(names), "change-detection layout", "OK" if ok else "MISSING"); sys.exit(0 if ok else 1)
PY
}

if [ -s "$OFFICIAL" ] && check_zip "$OFFICIAL"; then
  echo "valid official archive already present: $OFFICIAL ($(stat -c %s "$OFFICIAL") bytes) - not downloading"
else
  [ "$avail_gb" -ge "$NEED_GB" ] || { echo "not enough space"; exit 3; }
  echo "downloading official archive (resumable)"
  curl -L --fail --retry 5 --retry-delay 10 --retry-all-errors -C - -o "$OFFICIAL" "$OFFICIAL_URL" || {
    echo "official source failed; trying Kaggle mirror"
    curl -L --fail --retry 5 --retry-delay 10 --retry-all-errors -C - -o "$KAGGLE" "$KAGGLE_URL" || { echo "both sources failed"; exit 4; }
  }
fi
for f in "$OFFICIAL" "$KAGGLE"; do
  [ -s "$f" ] || continue
  check_zip "$f" || echo "WARNING: $f failed the layout check"
  if [ -s "$f.sha256" ]; then echo "recorded: $(cat "$f.sha256")"; else
    sha256sum "$f" | tee "$f.sha256"; fi
  echo "source url for $f: $([ "$f" = "$OFFICIAL" ] && echo "$OFFICIAL_URL" || echo "$KAGGLE_URL")"
done
echo "next: python scripts/datasets/extract_whu_cd_whole.py --zip $OFFICIAL --dest <host-local dir>"
