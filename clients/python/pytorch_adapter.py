"""PyTorch Adapter PoC (WBS 15.2, docs/architecture/framework-adapters-and-
engine-cache.md §3.2).

Wraps the same Execute(OP_VECTOR_ADD) remote call accel_client.py already
proved out (smoke_vector_add.py) -- the only thing this adds is PyTorch
tensor <-> raw-bytes conversion, so PyTorch code never has to know the wire
format underneath. Not a general remote-tensor framework integration (that
is WBS 15.1's RemoteTensor API, accelerator_runtime/include/remote_tensor.h)
-- just the one representative op this PoC's Execute() opcode supports.
"""
import sys

import torch

from accel_client import AccelSession


def remote_add(session: AccelSession, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Computes a + b on the node_agent's GPU (via Execute(OP_VECTOR_ADD)),
    not locally. a/b must be 1-D float32 CPU tensors of the same length --
    this PoC's remote op has no broadcasting/dtype promotion (same
    restriction as the underlying AccelOpcode.OP_VECTOR_ADD itself)."""
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("remote_add: only float32 tensors are supported by OP_VECTOR_ADD")
    if a.shape != b.shape or a.dim() != 1:
        raise ValueError("remote_add: a and b must be 1-D tensors of equal length")
    n = a.shape[0]

    # Tensor lifetime: left registered with `session` (its own close()
    # releases every tensor it allocated) -- same as accel_client.py's other
    # callers; a remote tensor usable across several remote_add() calls is
    # the whole point, not something to tear down after one op.
    a_id = session.alloc_tensor(n)
    b_id = session.alloc_tensor(n)
    out_id = session.alloc_tensor(n)
    session.upload(a_id, a.contiguous().numpy().tobytes())
    session.upload(b_id, b.contiguous().numpy().tobytes())
    session.execute_vector_add(a_id, b_id, out_id, n)
    out_bytes = session.download(out_id, n * 4)
    return torch.frombuffer(bytearray(out_bytes), dtype=torch.float32).clone()


if __name__ == "__main__":
    host_ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    host_port = int(sys.argv[2]) if len(sys.argv) > 2 else 51000

    a = torch.arange(1024, dtype=torch.float32)
    b = torch.arange(1024, dtype=torch.float32) * 2 + 1
    expected = a + b

    with AccelSession(host_ip, host_port, client_id="pytorch-adapter-demo") as sess:
        out = remote_add(sess, a, b)

    ok = torch.allclose(out, expected)
    print(f"pytorch_adapter remote_add ok={bool(ok)} sample out[0]={out[0].item()} "
          f"expected={expected[0].item()}")
    sys.exit(0 if ok else 1)
