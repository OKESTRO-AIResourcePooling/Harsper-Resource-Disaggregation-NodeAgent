"""rdma_hostctl.client -- the Client ↔ Host Agent Control Plane, and nothing
else.

    from rdma_hostctl import Client, ResourceType

    with Client(host="192.168.0.100") as client:
        for node in client.discover_nodes():
            print(node.node_uuid, node.free_memory_bytes, "free")

        alloc = client.allocate(ResourceType.MEMORY, size=4096)
        try:
            ... connect to alloc.node_ip:alloc.node_rdma_port and RDMA
            ... WRITE/READ against (alloc.remote_addr, alloc.rkey) yourself ...
        finally:
            client.free(alloc.alloc_id, alloc.ownership_key)

This package wraps ONLY HostControlService (proto/resource_control.proto):
RegisterNode/SendHeartbeat/ReportAllocationFailure are Node Agent-only RPCs
and are intentionally not exposed here (see docs/architecture/
grpc-authorization.md §3.3 for the full Principal matrix). It does not
perform RDMA Data Plane transfers or open an AcceleratorControlService
session on a Node -- those are separate protocols/concerns documented in
"Client ↔ Host Agent 통신 프로토콜 및 연동 문서" §0 scope note. Every RPC call
here checks both failure layers (gRPC transport status, then the reply
body's own StatusCode) before returning -- see exceptions.py.
"""
from typing import List, Optional

import grpc

from .exceptions import map_grpc_error, raise_for_status
from .generated import resource_control_pb2 as pb2
from .generated import resource_control_pb2_grpc as pb2_grpc
from .models import (
    AllocationHandle,
    AllocationInfo,
    NodeStatus,
    ResourceType,
    SchedulerCandidate,
    SchedulerDecision,
)
from .tls import TlsCredentials, build_channel

DEFAULT_PORT = 15000  # config::DEFAULT_HOST_GRPC_PORT
DEFAULT_TIMEOUT_S = 5.0

_TO_PROTO_TYPE = {
    ResourceType.MEMORY: pb2.RESOURCE_MEMORY,
    ResourceType.GPU: pb2.RESOURCE_GPU,
    ResourceType.NPU: pb2.RESOURCE_NPU,
    ResourceType.FPGA: pb2.RESOURCE_FPGA,
    ResourceType.CUSTOM_ACCELERATOR: pb2.RESOURCE_CUSTOM_ACCELERATOR,
}
_FROM_PROTO_TYPE = {v: k for k, v in _TO_PROTO_TYPE.items()}


def _node_status_from_proto(n) -> NodeStatus:
    return NodeStatus(
        node_uuid=n.node_uuid,
        node_ip=n.node_ip,
        node_grpc_port=n.node_grpc_port,
        node_rdma_port=n.node_rdma_port,
        alive=n.alive,
        total_memory_bytes=n.total_memory,
        free_memory_bytes=n.free_memory,
        gpu_free=n.gpu_count,   # wire field name is misleading -- see models.NodeStatus docstring
        npu_free=n.npu_count,
        fpga_free=n.fpga_count,
        hostname=n.metadata.hostname,
        rack=n.metadata.rack,
        zone=n.metadata.zone,
    )


class Client:
    """Entry point. Holds one lazily-opened gRPC channel to Host Agent's
    HostControlService, reused across calls; close()/the context manager
    tears it down."""

    def __init__(self, host: str, port: int = DEFAULT_PORT, tls: Optional[TlsCredentials] = None,
                 timeout_s: float = DEFAULT_TIMEOUT_S):
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._channel = build_channel(host, port, tls)
        self._stub = pb2_grpc.HostControlServiceStub(self._channel)

    def close(self) -> None:
        self._channel.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---- discovery / status ------------------------------------------------

    def discover_nodes(self) -> List[NodeStatus]:
        """GetResourceStatus -- every Node currently known to Host, alive or not."""
        req = pb2.ResourceStatusRequest()
        try:
            reply = self._stub.GetResourceStatus(req, timeout=self.timeout_s)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "discover_nodes") from e
        return [_node_status_from_proto(n) for n in reply.nodes]

    # ---- allocation ---------------------------------------------------------

    def allocate(self, resource_type: ResourceType, *, size: int = 0, count: int = 1,
                 idempotency_key: str = "", trace_id: str = "") -> AllocationHandle:
        """AllocateResource. `size` (bytes) matters only for
        ResourceType.MEMORY; `count` matters only for GPU/NPU/FPGA/
        CUSTOM_ACCELERATOR (node_agent currently supports count=1 only --
        Host rejects anything else with STATUS_ERROR/STATUS_NO_RESOURCE,
        surfaced here as OperationError/NoResourceError, not silently
        clamped).

        A retried call with the same non-empty idempotency_key returns the
        original allocation's result again instead of allocating twice --
        safe to retry on RequestTimeoutError/ConnectionFailedError without
        checking first whether the earlier attempt actually landed.
        """
        req = pb2.ResourceAllocRequest(
            resource_type=_TO_PROTO_TYPE[resource_type],
            size=size,
            count=count,
            idempotency_key=idempotency_key,
            trace_id=trace_id,
        )
        try:
            reply = self._stub.AllocateResource(req, timeout=self.timeout_s)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "allocate") from e
        raise_for_status(reply, pb2, "allocate")

        return AllocationHandle(
            alloc_id=reply.alloc_id,
            resource_type=resource_type,
            size=reply.size,
            node_uuid=reply.node_uuid,
            node_ip=reply.node_ip,
            node_rdma_port=reply.node_rdma_port,
            node_grpc_port=reply.node_grpc_port,
            ownership_key=reply.ownership_key,
            remote_addr=reply.remote_addr,
            rkey=reply.rkey,
        )

    def free(self, alloc_id: int, ownership_key: str, *, trace_id: str = "") -> None:
        """FreeResource. ownership_key must be exactly the value
        AllocationHandle.ownership_key returned at allocation time -- Host
        rejects (InvalidArgumentError) a mismatch before ever contacting
        the owning Node."""
        req = pb2.ResourceFreeRequest(alloc_id=alloc_id, ownership_key=ownership_key, trace_id=trace_id)
        try:
            reply = self._stub.FreeResource(req, timeout=self.timeout_s)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "free") from e
        raise_for_status(reply, pb2, f"free(alloc_id={alloc_id})")

    def query_allocation(self, alloc_id: int) -> AllocationInfo:
        """QueryAllocation -- re-reads an existing allocation's current
        placement/RDMA info (e.g. to reconnect the Data Plane after a
        dropped RDMA connection, without re-allocating)."""
        req = pb2.AllocationQueryRequest(alloc_id=alloc_id)
        try:
            reply = self._stub.QueryAllocation(req, timeout=self.timeout_s)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "query_allocation") from e
        raise_for_status(reply, pb2, f"query_allocation(alloc_id={alloc_id})")

        return AllocationInfo(
            alloc_id=reply.alloc_id,
            node_uuid=reply.node_uuid,
            node_ip=reply.node_ip,
            node_rdma_port=reply.node_rdma_port,
            remote_addr=reply.remote_addr,
            rkey=reply.rkey,
            size=reply.size,
        )

    # ---- diagnostics ---------------------------------------------------------

    def get_scheduler_decisions(self, limit: int = 0) -> List[SchedulerDecision]:
        """GetSchedulerDecisions -- read-only diagnostic: which Nodes the
        Scheduler considered for recent AllocateResource calls, and why one
        was picked (or none). limit=0 means the server default (most
        recent 200)."""
        req = pb2.GetSchedulerDecisionsRequest(limit=limit)
        try:
            reply = self._stub.GetSchedulerDecisions(req, timeout=self.timeout_s)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "get_scheduler_decisions") from e

        decisions = []
        for d in reply.decisions:
            decisions.append(SchedulerDecision(
                decision_id=d.decision_id,
                timestamp_ms=d.timestamp_ms,
                requested_type=_FROM_PROTO_TYPE.get(d.requested_type, ResourceType.MEMORY),
                requested_amount=d.requested_amount,
                selected_node_id=d.selected_node_id,
                candidates=[
                    SchedulerCandidate(
                        node_id=c.node_id, rejected=c.rejected, reject_reason=c.reject_reason,
                        capacity_score=c.capacity_score, topology_score=c.topology_score, score=c.score,
                    )
                    for c in d.candidates
                ],
            ))
        return decisions
