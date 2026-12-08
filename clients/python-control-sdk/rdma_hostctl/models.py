"""Plain dataclasses/enum for rdma_hostctl's public API -- callers never
need to import the generated protobuf module directly.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

__all__ = [
    "ResourceType",
    "NodeStatus",
    "AllocationHandle",
    "AllocationInfo",
    "SchedulerCandidate",
    "SchedulerDecision",
]


class ResourceType(Enum):
    MEMORY = "memory"
    GPU = "gpu"
    NPU = "npu"
    FPGA = "fpga"
    CUSTOM_ACCELERATOR = "custom"


@dataclass
class NodeStatus:
    """One Node's current status (GetResourceStatus's NodeStatus message,
    the subset relevant to control-plane decisions).

    NOTE: gpu_free/npu_free/fpga_free are the CURRENTLY AVAILABLE unit
    counts, not each Node's total configured capacity -- the wire message's
    own field names (gpu_count/npu_count/fpga_count) are misleading on this
    point (host_agent.cpp sets them from gpu_free/npu_free/fpga_free), so
    this SDK renames them on the way in rather than repeating that footgun.
    """
    node_uuid: str
    node_ip: str
    node_grpc_port: int
    node_rdma_port: int
    alive: bool
    total_memory_bytes: int
    free_memory_bytes: int
    gpu_free: int
    npu_free: int
    fpga_free: int
    hostname: str = ""
    rack: str = ""
    zone: str = ""


@dataclass
class AllocationHandle:
    """Result of Client.allocate() -- everything needed to either free the
    allocation again (alloc_id + ownership_key) or, for a MEMORY
    allocation, open an RDMA WRITE/READ connection directly to the owning
    Node (node_ip/node_rdma_port/remote_addr/rkey). This SDK does not
    perform the RDMA transfer itself (control-plane-only scope, see
    README.md) -- the caller's own RDMA (or ibverbs binding) is required
    for the Data Plane step.
    """
    alloc_id: int
    resource_type: ResourceType
    size: int
    node_uuid: str
    node_ip: str
    node_rdma_port: int
    node_grpc_port: int
    ownership_key: str
    remote_addr: int = 0  # meaningful for ResourceType.MEMORY only
    rkey: int = 0         # meaningful for ResourceType.MEMORY only


@dataclass
class AllocationInfo:
    """Result of Client.query_allocation() -- a fresh look-up of an
    existing alloc_id's current placement/RDMA info (e.g. after a Data
    Plane reconnect)."""
    alloc_id: int
    node_uuid: str
    node_ip: str
    node_rdma_port: int
    remote_addr: int
    rkey: int
    size: int


@dataclass
class SchedulerCandidate:
    node_id: int
    rejected: bool
    reject_reason: str = ""
    capacity_score: float = 0.0
    topology_score: float = 0.0
    score: float = 0.0


@dataclass
class SchedulerDecision:
    """One past Scheduler decision (diagnostic -- GetSchedulerDecisions)."""
    decision_id: int
    timestamp_ms: int
    requested_type: ResourceType
    requested_amount: int
    selected_node_id: int
    candidates: List[SchedulerCandidate] = field(default_factory=list)
