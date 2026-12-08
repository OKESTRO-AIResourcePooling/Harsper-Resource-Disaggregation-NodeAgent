#!/usr/bin/env bash
# Generates rdma_hostctl/generated/resource_control_pb2[.py|_grpc.py] from
# proto/resource_control.proto -- the single source of truth for this
# package's protobuf stubs.
#
# Deliberately scoped to resource_control.proto ONLY (HostControlService) --
# this package is a Control-Plane-only external client SDK (clients/python/
# already covers accelerator_control.proto + Accelerator Session + RDMA data
# plane for internal/full use; duplicating that here would just be a second
# copy of the same generated code, Ponytail "avoid duplicate implementations").
#
# Requires: grpcio-tools (pip install grpcio-tools) -- not a runtime
# dependency of the SDK itself, only of this generation step.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
PROTO_DIR="$REPO_ROOT/proto"
OUT_DIR="$HERE/rdma_hostctl/generated"

mkdir -p "$OUT_DIR"
touch "$OUT_DIR/__init__.py"

PYTHON="$(command -v python3 || command -v python)"

"$PYTHON" -m grpc_tools.protoc \
    -I "$PROTO_DIR" \
    --python_out="$OUT_DIR" \
    --grpc_python_out="$OUT_DIR" \
    "$PROTO_DIR/resource_control.proto"

# grpc_tools.protoc always emits a flat `import resource_control_pb2 as ...`
# in the _grpc.py file, which only works via sys.path hacks -- rewrite it to
# a package-relative import so this package installs/imports cleanly as a
# normal subpackage (rdma_hostctl.generated), with no sys.path mutation.
sed -i 's/^import resource_control_pb2 as resource__control__pb2$/from . import resource_control_pb2 as resource__control__pb2/' \
    "$OUT_DIR/resource_control_pb2_grpc.py"

echo "Generated into $OUT_DIR:"
ls "$OUT_DIR"
