#!/usr/bin/env bash
# Copies build-time assets the rdma-resource-sdk wheel needs but that must
# NOT be checked into git (WBS SDK-04): the protobuf stubs (see
# generate_protos.sh) and the built-in "cat_dog" demo model, whose single
# source of truth stays tests/e2e/cat_dog/models/ (rdma_resource/models.py
# never keeps an independent copy of the model -- only this script does,
# as a disposable packaging-time artifact). Run this, then
# `python3 -m build --wheel`, for every release (scripts/release/
# build_release.sh, SDK-16, does both automatically).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"

"$HERE/generate_protos.sh"

DEST_DIR="$HERE/rdma_resource/_models_data"
SRC_MODEL="$REPO_ROOT/tests/e2e/cat_dog/models/cat_dog_resnet18.pt"
mkdir -p "$DEST_DIR"
if [ -f "$SRC_MODEL" ]; then
    cp "$SRC_MODEL" "$DEST_DIR/cat_dog_resnet18.pt"
    echo "Copied $SRC_MODEL -> $DEST_DIR/cat_dog_resnet18.pt"
else
    echo "WARNING: $SRC_MODEL not found -- run tests/e2e/cat_dog/scripts/prepare_model.sh " \
         "first, or the built-in 'cat_dog' model will be unavailable in the built wheel." >&2
fi
