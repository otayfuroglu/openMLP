#!/usr/bin/env bash
set -euo pipefail

OPENMLP_DIR="${OPENMLP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
: "${OPENMLP_CONFIG:=$OPENMLP_DIR/configs/openmlp_config.yaml}"

python "$OPENMLP_DIR/run_openmlp.py" --config "$OPENMLP_CONFIG"
