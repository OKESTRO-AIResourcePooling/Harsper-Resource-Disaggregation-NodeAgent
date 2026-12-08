"""Exception hierarchy for rdma_resource (WBS SDK-04). Mirrors the C++ SDK's
StatusCode taxonomy (clients/cpp/rdma_resource/include/rdma_resource/
client.hpp) one-for-one, so both language bindings surface the same error
categories -- gRPC's raw grpc.RpcError is never left to leak out of this
package's public calls uncaught.
"""
import grpc

__all__ = [
    "RdmaResourceError",
    "ConnectionFailedError",
    "RdmaTimeoutError",
    "InvalidArgumentError",
    "AllocationFailedError",
    "SessionFailedError",
    "PermissionDeniedError",
    "InternalError",
]


class RdmaResourceError(Exception):
    """Base class for every error this SDK raises."""


class ConnectionFailedError(RdmaResourceError):
    """Could not reach Host/Node (grpc.StatusCode.UNAVAILABLE)."""


class RdmaTimeoutError(RdmaResourceError):
    """The RPC's deadline was exceeded (grpc.StatusCode.DEADLINE_EXCEEDED).

    Named RdmaTimeoutError, not TimeoutError, to avoid shadowing the builtin.
    """


class InvalidArgumentError(RdmaResourceError):
    """grpc.StatusCode.INVALID_ARGUMENT."""


class AllocationFailedError(RdmaResourceError):
    """Host rejected AllocateResource (capacity/scheduler), or an
    AcceleratorControlService call returned a non-OK StatusCode outside a
    session context."""


class SessionFailedError(RdmaResourceError):
    """An Accelerator Session create/execute call failed."""


class PermissionDeniedError(RdmaResourceError):
    """grpc.StatusCode.PERMISSION_DENIED / UNAUTHENTICATED (mTLS rejection)."""


class InternalError(RdmaResourceError):
    """Anything else -- the original gRPC message is always included."""


_GRPC_CODE_MAP = {
    grpc.StatusCode.UNAVAILABLE: ConnectionFailedError,
    grpc.StatusCode.DEADLINE_EXCEEDED: RdmaTimeoutError,
    grpc.StatusCode.INVALID_ARGUMENT: InvalidArgumentError,
    grpc.StatusCode.PERMISSION_DENIED: PermissionDeniedError,
    grpc.StatusCode.UNAUTHENTICATED: PermissionDeniedError,
}


def map_grpc_error(exc: grpc.RpcError, what: str) -> RdmaResourceError:
    """Converts a raw grpc.RpcError into the matching RdmaResourceError
    subclass, keeping the original gRPC message (never hides the detail --
    CLAUDE.md section 36 "DO NOT hide errors")."""
    code = exc.code() if hasattr(exc, "code") else None
    details = exc.details() if hasattr(exc, "details") else str(exc)
    cls = _GRPC_CODE_MAP.get(code, InternalError)
    return cls(f"{what} failed: {details}")
