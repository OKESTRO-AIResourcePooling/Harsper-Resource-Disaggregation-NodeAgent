"""rdma_resource -- ergonomic high-level SDK for this project's RDMA Remote
GPU Resource Distribution System.

    from rdma_resource import Client, ResourceRequest

    with Client(host="192.168.0.100") as client:
        request = ResourceRequest(gpu_count=1, gpu_memory_mb=2048, rdma_required=True)
        with client.allocate(request) as allocation:
            print("Allocated Node:", allocation.node_id)
            print("Allocated GPU:", allocation.gpu_id)
            result = allocation.infer(model="cat_dog", image="cat.jpg")
            print("Prediction:", result.label)
            print("Confidence:", result.confidence)

This is explicitly NOT a new system -- every operation below is a thin
wrapper over accel_client.AccelSession (the one shared, already-tested RDMA/
gRPC client Framework Adapters (WBS 15.2+) and the Cat/Dog E2E test (WBS
Phase 18) both already use), plus rdma_resource.models for the built-in
"cat_dog" model's preprocessing/classification. No RDMA/gRPC logic is
reimplemented here.

WBS SDK-04 honesty note on timeouts (ISSUE-035): every RPC AccelSession
issues already has a fixed per-call deadline (5s/30s, hardcoded in
accel_client.py) -- exceeding it surfaces here as rdma_resource.
RdmaTimeoutError (see exceptions.py), so timeouts are never silent. What
this SDK does NOT yet offer is a caller-configurable timeout_ms parameter,
because accel_client.py is shared infrastructure (also used by
pytorch_adapter.py/tensorflow_adapter.py/tensorrt_adapter.py/tests/e2e/
cat_dog) and changing its fixed deadlines is out of this Task's blast
radius. Tracked, not hidden -- see ISSUE-035.
"""
import os
import sys
from dataclasses import dataclass
from typing import Optional

import grpc
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))  # clients/python/ -- accel_client.py
from accel_client import AccelClientError, AccelSession  # noqa: E402

from . import models as _models  # noqa: E402
from .exceptions import AllocationFailedError, SessionFailedError, map_grpc_error  # noqa: E402

DEFAULT_PORT = 15000  # config::DEFAULT_HOST_GRPC_PORT

import resource_control_pb2 as _host_pb2  # noqa: E402 -- generated/ already on sys.path
import resource_control_pb2_grpc as _host_grpc  # noqa: E402 -- via accel_client's import above


@dataclass
class NodeInfo:
    """Summary view for Client.discover_nodes() (WBS SDK-06 Example 01)."""
    node_uuid: str
    hostname: str
    node_ip: str
    alive: bool


@dataclass
class NodeResources:
    """Fuller view for Client.query_resources() (WBS SDK-06 Example 02) --
    CPU/Memory/GPU/RDMA, mirroring resource_client.cpp's --status output."""
    node_uuid: str
    node_ip: str
    total_memory_bytes: int
    free_memory_bytes: int
    gpu_count: int
    npu_count: int
    fpga_count: int
    alive: bool
    rdma_active_qp: int
    rdma_active_mr: int


@dataclass
class ResourceRequest:
    gpu_count: int = 1
    gpu_memory_mb: Optional[int] = None
    rdma_required: bool = True
    # `gpu_memory_mb`/`rdma_required` are accepted for API ergonomics but are
    # NOT enforced server-side today: HostControlService.AllocateResource is
    # count-based only for GPU (docs/tests/CAT_DOG_E2E_GAP_ANALYSIS.md
    # ISSUE-032 -- no VRAM-aware node selection exists), and RDMA is this
    # project's only data plane, so there is no non-RDMA path `rdma_required`
    # could opt in/out of. `gpu_memory_mb` instead becomes a POST-allocation,
    # client-side, best-effort sanity check (Allocation logs a warning, never
    # raises, if real VRAM telemetry for the assigned device says less than
    # requested, or skips the check entirely with a different warning if that
    # telemetry isn't available -- e.g. Mock backend never models a VRAM
    # total, see accelerator_backend.h's GpuTelemetry.vram_total_bytes
    # comment -- never silently claims the check passed without evidence).


class InferenceResult:
    def __init__(self, label: str, confidence: float):
        self.label = label
        self.confidence = confidence

    def __repr__(self):
        return f"InferenceResult(label={self.label!r}, confidence={self.confidence:.1f})"


class Allocation:
    """A live Accelerator Session on one allocated GPU. Use as a context
    manager -- __exit__ releases every registered asset, then the session
    and its underlying GPU allocation (AccelSession.close() already does
    the asset/session/allocation teardown; this only adds asset cleanup on
    top since Allocation, unlike AccelSession, caches assets across
    multiple infer() calls)."""

    def __init__(self, session: AccelSession, request: ResourceRequest):
        self._session = session
        self._request = request
        self._asset_cache = {}   # model name -> asset_id
        self._tensor_cache = {}  # model name -> (in_tensor_id, out_tensor_id)

        self.node_id = session.node_id
        self.node_uuid = session.node_uuid
        self.gpu_id = session.device_id
        self._warn_if_gpu_memory_unmet()

    def _warn_if_gpu_memory_unmet(self):
        if self._request.gpu_memory_mb is None:
            return
        telemetry = self._fetch_gpu_telemetry()
        if telemetry is None:
            print(f"[rdma_resource] NOTE: requested gpu_memory_mb={self._request.gpu_memory_mb} "
                  f"could not be checked against real telemetry for device_id={self.gpu_id} "
                  f"(not reported by this node/backend) -- allocation proceeded anyway; "
                  f"AllocateResource does not do VRAM-aware node selection either way.")
            return
        if telemetry.vram_total_bytes == 0:
            print(f"[rdma_resource] NOTE: device_id={self.gpu_id}'s backend reports "
                  f"vram_total_bytes=0 (not modeled, e.g. Mock backend) -- cannot verify "
                  f"gpu_memory_mb={self._request.gpu_memory_mb} was met.")
            return
        requested_bytes = self._request.gpu_memory_mb * 1024 * 1024
        if telemetry.vram_total_bytes < requested_bytes:
            print(f"[rdma_resource] WARNING: device_id={self.gpu_id} has "
                  f"{telemetry.vram_total_bytes // (1024 * 1024)} MiB VRAM, less than the "
                  f"requested gpu_memory_mb={self._request.gpu_memory_mb} -- "
                  f"HostControlService.AllocateResource does not check this server-side yet.")

    def _fetch_gpu_telemetry(self):
        """Reads this node's most recent accel_telemetry.gpu[] from Host
        (WBS 16.2) and returns the entry matching self.gpu_id, or None if
        unavailable. Reuses AccelSession's already-open host channel/stub --
        opens no new connection."""
        if self.gpu_id is None:
            return None
        import resource_control_pb2 as pb  # noqa: E402 -- accel_client.py already put
        # clients/python/generated/ on sys.path (flat import, same as accel_client.py's own
        # `import resource_control_pb2 as host_pb2`), so this resolves without a new path entry.
        try:
            reply = self._session._host_stub.GetResourceStatus(pb.ResourceStatusRequest(), timeout=5)
        except grpc.RpcError:
            return None  # best-effort check -- a transient failure here must not crash allocate()
        for node in reply.nodes:
            if node.node_uuid != self.node_uuid:
                continue
            for gpu in node.accel_telemetry.gpu:
                if gpu.device_id == self.gpu_id and gpu.available:
                    return gpu
        return None

    def infer(self, model: str, image: str) -> InferenceResult:
        """Runs `model` (a built-in model name, see rdma_resource.models.
        MODEL_REGISTRY) on `image` using this Allocation's GPU, over RDMA.
        The model is uploaded (AssetRegister) once per Allocation and reused
        across calls -- Steady-State Fast Path, same design as this
        project's own SLA benchmark (docs/architecture/
        accelerator-sla-benchmark.md)."""
        spec = _models.resolve_model(model)
        try:
            asset_id = self._get_or_register_asset(model, spec)
            in_id, out_id = self._get_or_alloc_tensors(model, spec)

            arr = _models.load_and_preprocess_image(image, spec["input_shape"])
            self._session.upload(in_id, arr.tobytes())
            self._session.execute_engine(asset_id, [in_id], [out_id])

            n_bytes = len(spec["class_names"]) * 4
            raw = self._session.download(out_id, n_bytes)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "infer") from e
        except AccelClientError as e:
            raise SessionFailedError(f"infer: {e}") from e
        logits = np.frombuffer(raw, dtype=np.float32)
        label, confidence = _models.classify(logits, spec["class_names"])
        return InferenceResult(label, confidence)

    def _get_or_register_asset(self, model, spec):
        if model not in self._asset_cache:
            with open(spec["path"], "rb") as f:
                blob = f.read()
            self._asset_cache[model] = self._session.register_asset(spec["framework"], blob)
        return self._asset_cache[model]

    def _get_or_alloc_tensors(self, model, spec):
        if model not in self._tensor_cache:
            n_in = 1
            for d in spec["input_shape"]:
                n_in *= d
            in_id = self._session.alloc_tensor(n_in)
            self._session.prebind(in_id)
            out_id = self._session.alloc_tensor(len(spec["class_names"]))
            self._session.prebind(out_id)
            self._tensor_cache[model] = (in_id, out_id)
        return self._tensor_cache[model]

    def close(self):
        for asset_id in self._asset_cache.values():
            try:
                self._session.release_asset(asset_id)
            except Exception:
                pass  # best-effort -- session.close() below still releases the whole session
        self._session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class Client:
    """Entry point. Holds no live connection itself -- each `allocate()`
    call opens its own AccelSession (Host channel + Node channel + RDMA
    data-plane connection), owned by the returned Allocation."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self.host = host
        self.port = port

    def _get_resource_status(self):
        """Opens a short-lived HostControlService channel and calls the
        existing GetResourceStatus RPC (no new RPC) -- used by both
        discover_nodes() and query_resources() below."""
        channel = grpc.insecure_channel(f"{self.host}:{self.port}")
        stub = _host_grpc.HostControlServiceStub(channel)
        try:
            return stub.GetResourceStatus(_host_pb2.ResourceStatusRequest(), timeout=5)
        except grpc.RpcError as e:
            raise map_grpc_error(e, "discover_nodes/query_resources") from e
        finally:
            channel.close()

    def discover_nodes(self):
        """Example 01 (WBS SDK-06): lists every Node currently registered."""
        reply = self._get_resource_status()
        return [
            NodeInfo(node_uuid=n.node_uuid, hostname=n.metadata.hostname, node_ip=n.node_ip, alive=n.alive)
            for n in reply.nodes
        ]

    def query_resources(self):
        """Example 02 (WBS SDK-06): CPU/Memory/GPU/RDMA info per Node."""
        reply = self._get_resource_status()
        return [
            NodeResources(
                node_uuid=n.node_uuid, node_ip=n.node_ip,
                total_memory_bytes=n.total_memory, free_memory_bytes=n.free_memory,
                gpu_count=n.gpu_count, npu_count=n.npu_count, fpga_count=n.fpga_count,
                alive=n.alive,
                rdma_active_qp=n.rdma_counters.active_qp, rdma_active_mr=n.rdma_counters.active_mr,
            )
            for n in reply.nodes
        ]

    def allocate(self, request: ResourceRequest) -> Allocation:
        if request.gpu_count != 1:
            raise NotImplementedError(
                "rdma_resource currently supports gpu_count=1 per Allocation "
                "(AccelSession.SessionCreate is one Accelerator Session per "
                "accelerator_alloc_id) -- call allocate() multiple times for more GPUs")
        try:
            session = AccelSession(self.host, self.port, client_id="rdma-resource-sdk-client")
        except grpc.RpcError as e:
            raise map_grpc_error(e, "allocate") from e
        except AccelClientError as e:
            # AllocateResource/SessionCreate returned a non-OK status (e.g.
            # "no node has sufficient gpu resources") -- a logic-level
            # failure, not a transport error, so it doesn't come through
            # grpc.RpcError. accel_client.py raises this as a plain
            # RuntimeError subclass for every reply.status check it makes.
            raise AllocationFailedError(f"allocate: {e}") from e
        return Allocation(session, request)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        pass  # Client itself opens nothing -- each Allocation owns its own connections
