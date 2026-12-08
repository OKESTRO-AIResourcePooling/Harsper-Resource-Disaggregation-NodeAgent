"""rdma_hostctl -- external Client SDK for the Client ↔ Host Agent Control
Plane (HostControlService) of the RDMA Resource Distribution System.

Scope (see README.md for the full explanation):
  - discover_nodes() / allocate() / free() / query_allocation() /
    get_scheduler_decisions()
  - optional mTLS (tls.TlsCredentials)

Out of scope (separate protocols, not wrapped here):
  - RDMA Data Plane transfer (Client connects directly to the Node Agent
    that owns the allocation -- this SDK only hands back the address/rkey)
  - GPU Accelerator Session (AcceleratorControlService, Client<->Node
    directly) -- see the project's internal rdma_resource SDK for that.
"""
from .client import Client, DEFAULT_PORT
from .exceptions import (
    ConnectionFailedError,
    InternalError,
    InvalidArgumentError,
    NoResourceError,
    NotFoundError,
    OperationError,
    PermissionDeniedError,
    RdmaHostCtlError,
    RequestTimeoutError,
)
from .models import (
    AllocationHandle,
    AllocationInfo,
    NodeStatus,
    ResourceType,
    SchedulerCandidate,
    SchedulerDecision,
)
from .tls import TlsCredentials

__version__ = "0.1.0"

__all__ = [
    "Client", "DEFAULT_PORT",
    "ResourceType", "NodeStatus", "AllocationHandle", "AllocationInfo",
    "SchedulerCandidate", "SchedulerDecision", "TlsCredentials",
    "RdmaHostCtlError", "ConnectionFailedError", "RequestTimeoutError",
    "PermissionDeniedError", "InvalidArgumentError", "NoResourceError",
    "NotFoundError", "OperationError", "InternalError",
    "__version__",
]
