#!/bin/bash
# Make a patched COPY of the installed tokamax 0.0.19 with the unpadded-GDN-kernel switches
# (train/tokamax-0.0.19-dory-align.patch). site-packages is never changed. Idempotent: the copy
# is rebuilt from the installed package each time. Nothing uses it unless PYTHONPATH points at it,
# and with the TOKAMAX_KDA_* variables unset it keeps upstream padding.
#   bash scripts/install_tokamax_patch.sh
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HOME/venv312/bin/python}
DEST=${WORKSPACE:-/workspace}/code/tokamax_dory
PATCH=$REPO/train/tokamax-0.0.19-dory-align.patch

[ -s "$PATCH" ] || { echo "missing $PATCH"; exit 1; }
if trainer_running; then echo "training is running; not touching $DEST"; exit 1; fi

# Look at the installed package, not at an overlay that is already on PYTHONPATH.
VER=$(env -u PYTHONPATH "$PY" -c 'import importlib.metadata as m; print(m.version("tokamax"))')
[ "$VER" = 0.0.19 ] || { echo "installed tokamax is $VER; this patch is for 0.0.19 only. Stopping."; exit 1; }
SRC=$(env -u PYTHONPATH "$PY" -c 'import importlib.util, os; print(os.path.dirname(importlib.util.find_spec("tokamax").origin))')

# Build next to the destination, and swap in only after every check passed.
NEW=$DEST.new
rm -rf "$NEW"
mkdir -p "$NEW"
cp -r "$SRC" "$NEW/tokamax"
find "$NEW" -name __pycache__ -type d -prune -exec rm -rf {} +
patch -p1 --forward --no-backup-if-mismatch -d "$NEW" < "$PATCH" || { echo "patch did not apply to $SRC"; exit 1; }

K=$NEW/tokamax/_src/ops/kda
[ -f "$K/_dory_align.py" ] || { echo "the patch did not create _dory_align.py"; exit 1; }
for f in pallas_mosaic_tpu_fwd_kernel.py pallas_mosaic_tpu_bwd_kernel.py; do
  grep -q "_dory_align\.pad_" "$K/$f" || { echo "$f is not patched"; exit 1; }
done
env -u PYTHONPATH "$PY" -c 'import sys; [compile(open(f, encoding="utf-8").read(), f, "exec") for f in sys.argv[1:]]' \
  "$K/_dory_align.py" "$K/pallas_mosaic_tpu_fwd_kernel.py" "$K/pallas_mosaic_tpu_bwd_kernel.py"

rm -rf "$DEST"
mv "$NEW" "$DEST"
GOT=$(PYTHONPATH=$DEST "$PY" -c 'import importlib.util; print(importlib.util.find_spec("tokamax").origin)')
case "$GOT" in
  "$DEST"/*) ;;
  *) echo "PYTHONPATH=$DEST still resolves tokamax to $GOT"; exit 1 ;;
esac
echo "installed patched tokamax $VER in $DEST/tokamax"
echo "use it with: PYTHONPATH=$DEST"
