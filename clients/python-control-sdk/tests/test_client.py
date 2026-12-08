"""Hermetic unit tests for rdma_hostctl.Client -- the gRPC stub is replaced
with a fake, so no real Host Agent/network is needed (same pattern as
demo_console/tests/test_e2e.py's subprocess monkeypatching)."""
import grpc
import pytest

from rdma_hostctl import (
    Client,
    InvalidArgumentError,
    NoResourceError,
    NotFoundError,
    OperationError,
    ResourceType,
)
from rdma_hostctl.generated import resource_control_pb2 as pb2
from rdma_hostctl.tls import TlsCredentials


class _FakeRpcError(grpc.RpcError):
    def __init__(self, code, details):
        self._code = code
        self._details = details

    def code(self):
        return self._code

    def details(self):
        return self._details


class FakeStub:
    """Swap-in replacement for pb2_grpc.HostControlServiceStub. Each test
    sets the canned reply/exception a given RPC method should produce."""

    def __init__(self):
        self.allocate_reply = None
        self.allocate_exc = None
        self.free_reply = None
        self.status_reply = None
        self.query_reply = None
        self.scheduler_reply = None
        self.last_allocate_req = None
        self.last_free_req = None

    def AllocateResource(self, req, timeout=None):
        self.last_allocate_req = req
        if self.allocate_exc:
            raise self.allocate_exc
        return self.allocate_reply

    def FreeResource(self, req, timeout=None):
        self.last_free_req = req
        return self.free_reply

    def GetResourceStatus(self, req, timeout=None):
        return self.status_reply

    def QueryAllocation(self, req, timeout=None):
        return self.query_reply

    def GetSchedulerDecisions(self, req, timeout=None):
        return self.scheduler_reply


@pytest.fixture
def fake_stub(monkeypatch):
    stub = FakeStub()
    monkeypatch.setattr("rdma_hostctl.client.pb2_grpc.HostControlServiceStub", lambda channel: stub)
    return stub


@pytest.fixture
def client(fake_stub):
    c = Client(host="127.0.0.1", port=15000)
    yield c
    c.close()


def test_allocate_success(client, fake_stub):
    fake_stub.allocate_reply = pb2.ResourceAllocReply(
        status=pb2.STATUS_OK, alloc_id=7, node_uuid="node-a", node_ip="10.0.0.5",
        node_rdma_port=25001, node_grpc_port=25002, remote_addr=0x1000, rkey=0xABCD,
        size=4096, ownership_key="secret-key",
    )
    alloc = client.allocate(ResourceType.MEMORY, size=4096)
    assert alloc.alloc_id == 7
    assert alloc.node_uuid == "node-a"
    assert alloc.ownership_key == "secret-key"
    assert alloc.remote_addr == 0x1000
    assert alloc.rkey == 0xABCD
    assert fake_stub.last_allocate_req.resource_type == pb2.RESOURCE_MEMORY
    assert fake_stub.last_allocate_req.size == 4096


def test_allocate_no_resource_raises(client, fake_stub):
    fake_stub.allocate_reply = pb2.ResourceAllocReply(
        status=pb2.STATUS_NO_RESOURCE, message="no node has sufficient memory resources")
    with pytest.raises(NoResourceError):
        client.allocate(ResourceType.MEMORY, size=1 << 40)


def test_allocate_transport_failure_maps_to_connection_error(client, fake_stub):
    fake_stub.allocate_exc = _FakeRpcError(grpc.StatusCode.UNAVAILABLE, "connection refused")
    from rdma_hostctl import ConnectionFailedError
    with pytest.raises(ConnectionFailedError):
        client.allocate(ResourceType.GPU, count=1)


def test_free_ownership_mismatch_raises_invalid_argument(client, fake_stub):
    fake_stub.free_reply = pb2.ResourceFreeReply(
        status=pb2.STATUS_INVALID_REQUEST, message="ownership_key does not match alloc_id=7")
    with pytest.raises(InvalidArgumentError):
        client.free(7, ownership_key="wrong-key")
    assert fake_stub.last_free_req.alloc_id == 7
    assert fake_stub.last_free_req.ownership_key == "wrong-key"


def test_free_not_found_raises(client, fake_stub):
    fake_stub.free_reply = pb2.ResourceFreeReply(status=pb2.STATUS_NOT_FOUND, message="alloc_id=999 not found")
    with pytest.raises(NotFoundError):
        client.free(999, ownership_key="whatever")


def test_free_generic_error_raises_operation_error(client, fake_stub):
    fake_stub.free_reply = pb2.ResourceFreeReply(status=pb2.STATUS_ERROR, message="node_id=3 failed to free alloc_id=7")
    with pytest.raises(OperationError):
        client.free(7, ownership_key="secret-key")


def test_discover_nodes_maps_free_count_fields(client, fake_stub):
    node = pb2.NodeStatus(
        node_uuid="node-a", node_ip="10.0.0.5", node_grpc_port=15001, node_rdma_port=15002,
        alive=True, total_memory=8_000_000_000, free_memory=3_000_000_000,
        gpu_count=2, npu_count=0, fpga_count=1,  # wire name is misleading -- these are FREE counts
    )
    node.metadata.hostname = "node-a.local"
    fake_stub.status_reply = pb2.ResourceStatusReply(nodes=[node])

    nodes = client.discover_nodes()
    assert len(nodes) == 1
    assert nodes[0].gpu_free == 2
    assert nodes[0].fpga_free == 1
    assert nodes[0].hostname == "node-a.local"


def test_query_allocation_success(client, fake_stub):
    fake_stub.query_reply = pb2.AllocationQueryReply(
        status=pb2.STATUS_OK, alloc_id=7, node_uuid="node-a", node_ip="10.0.0.5",
        node_rdma_port=25001, remote_addr=0x1000, rkey=0xABCD, size=4096,
    )
    info = client.query_allocation(7)
    assert info.alloc_id == 7
    assert info.rkey == 0xABCD


def test_tls_partial_credentials_raises_before_any_rpc():
    with pytest.raises(ValueError):
        Client(host="127.0.0.1", tls=TlsCredentials(ca_cert_path="ca.crt"))  # cert/key missing
