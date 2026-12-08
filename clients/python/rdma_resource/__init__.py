"""rdma_resource -- ergonomic high-level SDK over this project's RDMA Remote
GPU Resource Distribution System. See client.py's module docstring for the
intended usage shape.
"""
from .client import Allocation, Client, InferenceResult, NodeInfo, NodeResources, ResourceRequest
from .exceptions import (
    AllocationFailedError,
    ConnectionFailedError,
    InternalError,
    InvalidArgumentError,
    PermissionDeniedError,
    RdmaResourceError,
    RdmaTimeoutError,
    SessionFailedError,
)

__version__ = "1.0.0"

__all__ = [
    "Client", "ResourceRequest", "Allocation", "InferenceResult", "NodeInfo", "NodeResources",
    "RdmaResourceError", "ConnectionFailedError", "RdmaTimeoutError",
    "InvalidArgumentError", "AllocationFailedError", "SessionFailedError",
    "PermissionDeniedError", "InternalError",
    "__version__",
]
