"""Shared Python client for AcceleratorControlService (WBS 15.1~15.6).

docs/architecture/framework-adapters-and-engine-cache.md §3.1. Every
Framework Adapter (pytorch_adapter.py, tensorflow_adapter.py) and the
TensorRT Engine Cache flow builds on this one module instead of each
reimplementing gRPC call boilerplate or the Mock RDMA wire protocol.

Data plane: this talks to node_agent's *Mock* RDMA listener (the plain-TCP
stand-in, middleware/src/rdma_endpoint.cpp), not real ibverbs -- there is no
Python ibverbs binding in this environment, and Mock Mode's wire protocol is
a deliberately simple, directly-reimplementable framing the project already
uses for every non-C++ test. The frame layout below is copied byte-for-byte
from MockFrameHeader/MockOp in rdma_endpoint.cpp (read directly from source,
not guessed -- CLAUDE.md §36):

    struct MockFrameHeader {   # packed, native/little-endian x86_64, 28 bytes
        uint32_t op;
        uint32_t rkey;
        uint64_t remote_addr;
        uint64_t size;
        uint32_t status;   # used by ACK/READ_RESP only
    }
    MOCK_OP_WRITE = 1, MOCK_OP_READ_REQ = 2, MOCK_OP_READ_RESP = 3,
    MOCK_OP_SEND = 4, MOCK_OP_ACK = 5

WRITE:  client sends hdr(WRITE, rkey, addr, size, 0) + payload
            -> server replies hdr(ACK, rkey, addr, 0, status)
READ:   client sends hdr(READ_REQ, rkey, addr, size, 0)
            -> server replies hdr(READ_RESP, rkey, addr, size_or_0, status)
               + payload bytes (only if status == 0)

The GPU compute side of this (SessionCreate's --accelerator-backend) can
still be 'real' (actual GPU hardware) even while the RDMA transport above is
Mock -- these are independent choices (node_agent.h's accelerator_backend_
vs the ENABLE_MOCK_RDMA build-time flag). Using Mock RDMA + Real CUDA is
exactly how this module is meant to be run.
"""
import logging
import socket
import struct
import sys
import time
from pathlib import Path

_log = logging.getLogger(__name__)

_GENERATED = Path(__file__).resolve().parent / "generated"
sys.path.insert(0, str(_GENERATED))

import grpc  # noqa: E402
import accelerator_control_pb2 as accel_pb2  # noqa: E402
import accelerator_control_pb2_grpc as accel_grpc  # noqa: E402
import resource_control_pb2 as host_pb2  # noqa: E402
import resource_control_pb2_grpc as host_grpc  # noqa: E402

_HDR = struct.Struct("<IIQQI")  # op, rkey, remote_addr, size, status -- 28 bytes
_MOCK_OP_WRITE = 1
_MOCK_OP_READ_REQ = 2
_MOCK_OP_READ_RESP = 3
_MOCK_OP_ACK = 5

STATUS_OK = host_pb2.STATUS_OK

OP_VECTOR_ADD = 1
OP_TRT_ENGINE_EXECUTE = 2


class AccelClientError(RuntimeError):
    pass


def _check(ok, label, message=""):
    if not ok:
        raise AccelClientError(f"{label}: {message}")


class MockRdmaConn:
    """One Mock RDMA data-plane TCP connection to a node_agent."""

    def __init__(self, node_ip: str, rdma_port: int):
        self._sock = socket.create_connection((node_ip, rdma_port))
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        self._sock.close()

    def _send_all(self, data: bytes):
        self._sock.sendall(data)

    def _recv_all(self, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise AccelClientError("Mock RDMA connection closed unexpectedly")
            buf += chunk
        return bytes(buf)

    def write(self, data: bytes, remote_addr: int, rkey: int):
        hdr = _HDR.pack(_MOCK_OP_WRITE, rkey, remote_addr, len(data), 0)
        self._send_all(hdr + data)
        ack = self._recv_all(_HDR.size)
        op, _rkey, _addr, _size, status = _HDR.unpack(ack)
        _check(op == _MOCK_OP_ACK, "rdma_write", "no ACK received")
        _check(status == 0, "rdma_write", f"remote reported failure status={status}")

    def read(self, size: int, remote_addr: int, rkey: int) -> bytes:
        hdr = _HDR.pack(_MOCK_OP_READ_REQ, rkey, remote_addr, size, 0)
        self._send_all(hdr)
        resp = self._recv_all(_HDR.size)
        op, _rkey, _addr, resp_size, status = _HDR.unpack(resp)
        _check(op == _MOCK_OP_READ_RESP, "rdma_read", "no response received")
        _check(status == 0, "rdma_read", f"remote reported failure status={status}")
        return self._recv_all(size)


class AccelSession:
    """One AcceleratorControlService session against one node, plus its
    Mock RDMA data-plane connection. Mirrors app/accel_test_client.cpp's
    call sequence (SessionCreate -> Memory/TensorCreate -> RdmaBind ->
    WRITE -> CommitH2D -> Execute -> Synchronize -> FetchD2H -> READ)."""

    def __init__(self, host_ip: str, host_port: int, client_id: str = "python-accel-client"):
        # PERF-03 (tests/perf/timing_schema.py와 동일 필드 이름): 생성자 내부 4단계를 각각
        # time.monotonic()으로 감싼다 -- 기존 호출자(AccelSession(...)을 직접 쓰는 모든 코드)는
        # 이 속성을 무시해도 동작/시그니처가 전혀 바뀌지 않는 순수 additive 계측이다.
        self.stage_timings_ms = {}

        t0 = time.monotonic()
        self._host_channel = grpc.insecure_channel(f"{host_ip}:{host_port}")
        self._host_stub = host_grpc.HostControlServiceStub(self._host_channel)
        self.stage_timings_ms["host_connection"] = (time.monotonic() - t0) * 1000.0

        t0 = time.monotonic()
        alloc_req = host_pb2.ResourceAllocRequest(resource_type=host_pb2.RESOURCE_GPU, count=1)
        alloc_reply = self._host_stub.AllocateResource(alloc_req, timeout=5)
        _check(alloc_reply.status == STATUS_OK, "AllocateResource(GPU)", alloc_reply.message)
        self.stage_timings_ms["resource_allocation"] = (time.monotonic() - t0) * 1000.0
        self._alloc_id = alloc_reply.alloc_id
        self._ownership_key = alloc_reply.ownership_key
        node_ip = alloc_reply.node_ip
        node_grpc_port = alloc_reply.node_grpc_port
        node_rdma_port = alloc_reply.node_rdma_port
        # Public (not just internal bookkeeping) -- callers that want to show
        # "which node/alloc this session landed on" (e.g. a CLI banner) need
        # these; AcceleratorSession itself has no device_id to expose (the
        # protocol never returns one, see accelerator_control.proto's
        # AcceleratorSession message -- only accelerator_alloc_id).
        self.alloc_id = alloc_reply.alloc_id
        self.node_id = alloc_reply.node_id
        self.node_uuid = alloc_reply.node_uuid
        self.node_ip = node_ip
        self.node_grpc_port = node_grpc_port

        # WBS E2E-07: AssetRegister's `blob` (a PyTorch model file, tens of MB
        # for even a small CNN) exceeds gRPC's compiled-in 4MB default --
        # matches grpc_node_server.cpp's SetMaxReceiveMessageSize(-1), see
        # that file's comment for why -1 (AssetRegister's own 2GiB cap is the
        # real limit, not this transport default). Channel construction is
        # lazy (no I/O yet) so it isn't given its own stage timer -- folding
        # it into session_creation's t0 would double-count a few lazy
        # microseconds, not meaningfully wrong either way, but starting the
        # timer right at the actual RPC call is the honest boundary.
        self._node_channel = grpc.insecure_channel(
            f"{node_ip}:{node_grpc_port}",
            options=[("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)])
        self.stub = accel_grpc.AcceleratorControlServiceStub(self._node_channel)

        t0 = time.monotonic()
        sc_reply = self.stub.SessionCreate(accel_pb2.SessionCreateRequest(
            client_id=client_id, accelerator_alloc_id=self._alloc_id,
            backend_type=accel_pb2.BACKEND_CUDA), timeout=5)
        _check(sc_reply.status == STATUS_OK, "SessionCreate", sc_reply.message)
        self.stage_timings_ms["session_creation"] = (time.monotonic() - t0) * 1000.0
        self.session_id = sc_reply.session.session_id
        self.session_token = sc_reply.session_token
        # WBS rdma_resource SDK: the backend's own runtime device ordinal this
        # session is bound to (accelerator_control.proto's AcceleratorSession.
        # device_id, additive field -- SessionEntry.device_id was already
        # tracked internally, just never returned to the client before).
        self.device_id = sc_reply.session.device_id

        t0 = time.monotonic()
        self.rdma = MockRdmaConn(node_ip, node_rdma_port)
        self.stage_timings_ms["transport_setup"] = (time.monotonic() - t0) * 1000.0
        self._tensors = []  # for cleanup
        self._bound = {}  # WBS 16.3: tensor_id -> (remote_addr, rkey), see _rdma_bind()

    def alloc_tensor(self, n_floats: int) -> str:
        """MemoryAlloc + TensorCreate for an n-float32 1-D tensor; returns tensor_id."""
        bytes_ = n_floats * 4
        ma = self.stub.MemoryAlloc(accel_pb2.MemoryAllocRequest(
            session_id=self.session_id, bytes=bytes_, session_token=self.session_token), timeout=5)
        _check(ma.status == STATUS_OK, "MemoryAlloc", ma.message)
        tc = self.stub.TensorCreate(accel_pb2.TensorCreateRequest(
            session_id=self.session_id, memory_handle=ma.memory_handle, dtype="float32",
            shape=[n_floats], session_token=self.session_token), timeout=5)
        _check(tc.status == STATUS_OK, "TensorCreate", tc.message)
        self._tensors.append(tc.tensor_id)
        return tc.tensor_id

    def _rdma_bind(self, tensor_id: str):
        # WBS 16.3 (docs/architecture/accelerator-sla-benchmark.md): TensorRdmaBind
        # registers the bounce buffer's MR -- a one-time "Pre-registered MR"
        # provisioning step (docs/REMOTE_ACCELERATOR_ARCHITECTURE.md §13), not
        # something the Steady-State Fast Path should pay for on every single
        # upload()/download() call. Before this cache existed, every call
        # re-issued the RPC (server-side idempotent, but still a wasted
        # round-trip client-side) -- cheap enough not to matter for
        # correctness, but it was silently inflating exactly the latency this
        # WBS measures. prebind() below lets a caller pay this cost once,
        # explicitly, during its own provisioning phase.
        if tensor_id in self._bound:
            return self._bound[tensor_id]
        rb = self.stub.TensorRdmaBind(accel_pb2.TensorRdmaBindRequest(
            session_id=self.session_id, tensor_id=tensor_id, session_token=self.session_token), timeout=5)
        _check(rb.status == STATUS_OK, "TensorRdmaBind", rb.message)
        self._bound[tensor_id] = (rb.remote_addr, rb.rkey)
        return self._bound[tensor_id]

    def prebind(self, tensor_id: str):
        """Explicitly pays TensorRdmaBind's RPC cost now (provisioning), so
        later upload()/download() calls on this tensor hit the cache."""
        self._rdma_bind(tensor_id)

    def upload(self, tensor_id: str, data: bytes):
        """RDMA WRITE `data` into tensor_id's bounce buffer, then commit H2D."""
        remote_addr, rkey = self._rdma_bind(tensor_id)
        self.rdma.write(data, remote_addr, rkey)
        c = self.stub.TensorCommitH2D(accel_pb2.TensorCommitH2DRequest(
            session_id=self.session_id, tensor_id=tensor_id, session_token=self.session_token), timeout=5)
        _check(c.status == STATUS_OK, "TensorCommitH2D", c.message)

    def download(self, tensor_id: str, n_bytes: int) -> bytes:
        """RDMA-bind (registers the bounce buffer, a no-op if already bound --
        matches TensorRdmaBind's own idempotency), fetch D2H, then RDMA READ
        tensor_id's bytes back. Bind must precede FetchD2H: the server
        requires an already-registered bounce buffer (accelerator_session_
        manager.cpp's TensorFetchD2H check), not the other way around."""
        remote_addr, rkey = self._rdma_bind(tensor_id)
        f = self.stub.TensorFetchD2H(accel_pb2.TensorFetchD2HRequest(
            session_id=self.session_id, tensor_id=tensor_id, session_token=self.session_token), timeout=5)
        _check(f.status == STATUS_OK, "TensorFetchD2H", f.message)
        return self.rdma.read(n_bytes, remote_addr, rkey)

    def execute_vector_add(self, a_id: str, b_id: str, out_id: str, n_floats: int):
        descriptor = struct.pack("<iQ", OP_VECTOR_ADD, n_floats)
        ex = self.stub.Execute(accel_pb2.ExecuteRequest(
            session_id=self.session_id, opaque_descriptor=descriptor,
            input_tensor_ids=[a_id, b_id], output_tensor_ids=[out_id],
            session_token=self.session_token), timeout=5)
        _check(ex.status == STATUS_OK, "Execute(OP_VECTOR_ADD)", ex.message)
        self.synchronize()

    def register_asset(self, framework: str, blob: bytes) -> str:
        ar = self.stub.AssetRegister(accel_pb2.AssetRegisterRequest(
            session_id=self.session_id, framework=framework, blob=blob,
            session_token=self.session_token), timeout=30)
        _check(ar.status == STATUS_OK, "AssetRegister", ar.message)
        return ar.asset_id

    def release_asset(self, asset_id: str):
        rel = self.stub.AssetRelease(accel_pb2.AssetReleaseRequest(
            session_id=self.session_id, asset_id=asset_id, session_token=self.session_token), timeout=5)
        _check(rel.status == STATUS_OK, "AssetRelease", rel.message)

    def execute_engine(self, asset_id: str, input_ids, output_ids):
        """반환값: gpu_preparation(T09, model_load_ms)의 ms, 측정 안 됐으면 None.
        PERF-08 후속(2026-10-30) -- ExecuteReply.gpu_preparation_ms(framework="pytorch"일
        때만, 측정 성공했을 때만 채워짐)를 그대로 호출자에게 넘긴다, 값을 추정/보정하지 않음."""
        descriptor = struct.pack("<i", OP_TRT_ENGINE_EXECUTE) + asset_id.encode("utf-8")
        ex = self.stub.Execute(accel_pb2.ExecuteRequest(
            session_id=self.session_id, opaque_descriptor=descriptor,
            input_tensor_ids=list(input_ids), output_tensor_ids=list(output_ids),
            session_token=self.session_token), timeout=30)
        _check(ex.status == STATUS_OK, "Execute(OP_TRT_ENGINE_EXECUTE)", ex.message)
        self.synchronize()
        return ex.gpu_preparation_ms if ex.HasField("gpu_preparation_ms") else None

    def synchronize(self):
        sy = self.stub.Synchronize(accel_pb2.SynchronizeRequest(
            session_id=self.session_id, session_token=self.session_token), timeout=30)
        _check(sy.status == STATUS_OK, "Synchronize", sy.message)

    def close(self):
        # 과거에는 이 세 RPC 모두 grpc.RpcError만 조용히 삼키고(.status 비검사) 아무 로그도
        # 남기지 않아서, 실패 시(타임아웃/거부) alloc_id/session_id가 ACTIVE로 영원히 남을
        # 때까지(결국 node_agent의 idle-timeout reaper가 회수) 원인을 알 방법이 없었다
        # (2026-11-13 GPU 할당 불가 증상 조사로 발견) -- best-effort(예외를 올리지 않음)
        # 성격은 유지하되, 실패는 전부 로그로 남겨 CLAUDE.md §36 "DO NOT hide errors"를
        # 지킨다.
        for tid in self._tensors:
            try:
                self.stub.TensorRelease(accel_pb2.TensorReleaseRequest(
                    session_id=self.session_id, tensor_id=tid, session_token=self.session_token), timeout=5)
            except grpc.RpcError as e:
                _log.warning("close: TensorRelease RPC failed tensor_id=%s session_id=%s: %s",
                             tid, self.session_id, e)
        try:
            sr = self.stub.SessionRelease(accel_pb2.SessionReleaseRequest(
                session_id=self.session_id, session_token=self.session_token), timeout=5)
            if sr.status != STATUS_OK:
                _log.warning("close: SessionRelease rejected session_id=%s: %s", self.session_id, sr.message)
        except grpc.RpcError as e:
            _log.warning("close: SessionRelease RPC failed session_id=%s: %s", self.session_id, e)
        try:
            fr = self._host_stub.FreeResource(host_pb2.ResourceFreeRequest(
                alloc_id=self._alloc_id, ownership_key=self._ownership_key), timeout=5)
            if fr.status != STATUS_OK:
                _log.warning("close: FreeResource rejected alloc_id=%s: %s", self._alloc_id, fr.message)
        except grpc.RpcError as e:
            _log.warning("close: FreeResource RPC failed alloc_id=%s: %s", self._alloc_id, e)
        self.rdma.close()
        self._node_channel.close()
        self._host_channel.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
