#!/bin/bash
# Print the folder to load for a model path.
#
# Runs trained under DeepSpeed ZeRO-3 (Stage 2 and the GrIn fine-tuning) keep their loadable weights in
# the last checkpoint-<step>/ folder; the weights file written to the run folder itself is only a stub.
# A folder counts as loadable when it holds a weights file of at least 1 GB.
#   1. the given folder, if it is loadable (a downloaded checkpoint, or a run converted by hand);
#   2. otherwise its last checkpoint-<step>/ folder that is loadable;
#   3. otherwise the given folder.
#
# Usage: bash scripts/find_checkpoint.sh <model-folder>
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: bash scripts/find_checkpoint.sh <model-folder>" >&2
    exit 1
fi
run="${1%/}"

has_weights() {
    [[ -n "$(find -L "$1" -maxdepth 1 -type f \( -name 'pytorch_model*.bin' -o -name '*.safetensors' \) -size +1G -print -quit 2>/dev/null)" ]]
}

if has_weights "$run"; then
    echo "$run"
    exit 0
fi
last=""
while IFS= read -r d; do
    if [[ -d "$d" ]] && has_weights "$d"; then
        last="$d"
    fi
done < <(ls -d "$run"/checkpoint-[0-9]* 2>/dev/null | sort -V)
echo "${last:-$run}"
