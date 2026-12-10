#!/usr/bin/env bash
# Use the existing amp Python and the user's verified CUDA library search path.
set -euo pipefail
G1_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
G1_PYTHON=${AMP_PYTHON:-/opt/conda/envs/amp/bin/python}
if [[ ! -x "$G1_PYTHON" ]]; then
  echo "amp Python not found: $G1_PYTHON (set AMP_PYTHON if needed)" >&2
  exit 1
fi
AMP_LIB_DIRS=$("$G1_PYTHON" - <<'PY'
import sysconfig
from pathlib import Path
site = Path(sysconfig.get_paths()["purelib"])
paths = [site / "torch" / "lib"] + sorted((site / "nvidia").glob("*/lib"))
print(":".join(str(p) for p in paths if p.is_dir()))
PY
)
export LD_LIBRARY_PATH="$AMP_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_KIT_ALLOW_ROOT=1
G1_MODE=${1:-train}
if [[ $# -gt 0 ]]; then shift; fi
case "$G1_MODE" in
  sim2sim) exec "$G1_PYTHON" "$G1_SCRIPT_DIR/g1_guard_sim2sim.py" "$@" ;;
  reference) exec "$G1_PYTHON" "$G1_SCRIPT_DIR/g1_prepare_reference.py" "$@" ;;
  pose|smoke|train|play) exec "$G1_PYTHON" "$G1_SCRIPT_DIR/g1_guard_walk.py" --mode "$G1_MODE" "$@" ;;
  *) echo "Usage: bash run_g1_guard.sh {pose|smoke|train|play|sim2sim|reference} [options]" >&2; exit 2 ;;
esac
