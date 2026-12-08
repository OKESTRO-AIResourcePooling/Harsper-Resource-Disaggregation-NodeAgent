"""Exception hierarchy for rdma_hostctl.

Two independent failure layers exist in HostControlService (docs/
Client_Host_Agent_Protocol §4.1), and this module maps both onto the same
flat hierarchy so callers only ever need one except clause per concern:

  1. gRPC transport/authorization failures (grpc.RpcError) -- the RPC never
     even produced a reply body. Mapped by map_grpc_error().
  2. Business-level rejections carried in the reply body's own StatusCode
     field (STATUS_ERROR/STATUS_NO_RESOURCE/STATUS_NOT_FOUND/
     STATUS_INVALID_REQUEST) -- the RPC succeeded at the transport level but
     Host refused the request. Mapped by raise_for_status().

Never let a raw grpc.RpcError or an unchecked StatusCode escape this
package's public Client methods (CLAUDE.md section 36 "DO NOT hide errors").
"""
import grpc

__all__ = [
    "RdmaHostCtlError",
    "ConnectionFailedError",
    "RequestTimeoutError",
    "PermissionDeniedError",
    "InvalidArgumentError",
    "NoResourceError",
    "NotFoundError",
    "OperationError",
    "InternalError",
    "map_grpc_error",
    "raise_for_status",
]


class RdmaHostCtlError(Exception):
    """Base class for every error this SDK raises."""


class ConnectionFailedError(RdmaHostCtlError):
    """Could not reach Host Agent (grpc.StatusCode.UNAVAILABLE)."""


class RequestTimeoutError(RdmaHostCtlError):
    """The RPC's deadline was exceeded (grpc.StatusCode.DEADLINE_EXCEEDED).

    Named RequestTimeoutError, not TimeoutError, to avoid shadowing the
    builtin.
    """


class PermissionDeniedError(RdmaHostCtlError):
    """grpc.StatusCode.PERMISSION_DENIED / UNAUTHENTICATED -- the mTLS peer
    certificate's CN is not authorized for this RPC (see tls.py; Client-only
    RPCs require CN=rdma-client)."""


class InvalidArgumentError(RdmaHostCtlError):
    """grpc.StatusCode.INVALID_ARGUMENT, or a reply body with
    StatusCode.STATUS_INVALID_REQUEST (e.g. ownership_key mismatch, an
    idempotency_key reused for a different request, freeing a non-ACTIVE
    allocation)."""


class NoResourceError(RdmaHostCtlError):
    """StatusCode.STATUS_NO_RESOURCE -- no Node currently has enough free
    capacity to satisfy the request."""


class NotFoundError(RdmaHostCtlError):
    """StatusCode.STATUS_NOT_FOUND -- the alloc_id does not exist."""


class OperationError(RdmaHostCtlError):
    """StatusCode.STATUS_ERROR -- a generic business-level failure (e.g. the
    owning Node rejected the forwarded request); reply.message carries the
    reason verbatim."""


class InternalError(RdmaHostCtlError):
    """Anything else -- the original gRPC message is always included."""


_GRPC_CODE_MAP = {
    grpc.StatusCode.UNAVAILABLE: ConnectionFailedError,
    grpc.StatusCode.DEADLINE_EXCEEDED: RequestTimeoutError,
    grpc.StatusCode.INVALID_ARGUMENT: InvalidArgumentError,
    grpc.StatusCode.PERMISSION_DENIED: PermissionDeniedError,
    grpc.StatusCode.UNAUTHENTICATED: PermissionDeniedError,
}


def map_grpc_error(exc: grpc.RpcError, what: str) -> RdmaHostCtlError:
    """Converts a raw grpc.RpcError (transport/authorization layer) into the
    matching RdmaHostCtlError subclass, keeping the original gRPC message."""
    code = exc.code() if hasattr(exc, "code") else None
    details = exc.details() if hasattr(exc, "details") else str(exc)
    cls = _GRPC_CODE_MAP.get(code, InternalError)
    return cls(f"{what} failed: {details}")


# Lazily imported to avoid a hard dependency cycle with generated/ at module
# load time -- callers pass the already-imported pb2 module's StatusCode enum.
_STATUS_CODE_MAP_BUILT = None


def _status_code_map(pb2):
    global _STATUS_CODE_MAP_BUILT
    if _STATUS_CODE_MAP_BUILT is None:
        _STATUS_CODE_MAP_BUILT = {
            pb2.STATUS_ERROR: OperationError,
            pb2.STATUS_NO_RESOURCE: NoResourceError,
            pb2.STATUS_NOT_FOUND: NotFoundError,
            pb2.STATUS_INVALID_REQUEST: InvalidArgumentError,
        }
    return _STATUS_CODE_MAP_BUILT


def raise_for_status(reply, pb2, what: str) -> None:
    """Raises the matching RdmaHostCtlError subclass if reply.status is not
    STATUS_OK (business-level layer); a no-op otherwise."""
    if reply.status == pb2.STATUS_OK:
        return
    cls = _status_code_map(pb2).get(reply.status, OperationError)
    raise cls(f"{what}: {reply.message or pb2.StatusCode.Name(reply.status)}")
