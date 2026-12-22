#!/usr/bin/env bash
# Launch full-model GLM-5.3-Flash BF16 training from the Ray head.
set -euo pipefail
skyrl=$(cd "$(dirname "$0")" && pwd)
isoexec=${ISOEXEC_REPO:-$(dirname "$skyrl")/IsoExec}
export PYTHONPATH="$skyrl:$skyrl/skyrl-gym${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$isoexec/examples/skyrl/run_glm53_flash_4x8.sh" isoexec --bf16 --wandb "$@"
