#!/usr/bin/env bash
# Generates clients/python/generated/{resource_control,accelerator_control}_pb2[.py|_grpc.py]
# from proto/*.proto -- the single source of truth for Python protobuf
# stubs used by accel_client.py and every Framework Adapter built on it
# (WBS SDK-04). Previously this was run ad-hoc by hand each session; this
# script replaces that so `clients/python/pyproject.toml`'s wheel build
# (and scripts/release/build_release.sh, SDK-16) can call it reliably.
#
# Requires: grpcio-tools (pip install grpcio-tools) -- not a runtime
# dependency of the SDK itself, only of this generation step.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
PROTO_DIR="$REPO_ROOT/proto"
OUT_DIR="$HERE/generated"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/__init__.py"

python3 -m grpc_tools.protoc \
    -I "$PROTO_DIR" \
    --python_out="$OUT_DIR" \
    --grpc_python_out="$OUT_DIR" \
    "$PROTO_DIR/resource_control.proto" \
    "$PROTO_DIR/accelerator_control.proto"

echo "Generated into $OUT_DIR:"
ls "$OUT_DIR"
