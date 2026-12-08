"""TensorFlow Adapter PoC (WBS 15.3, docs/architecture/framework-adapters-
and-engine-cache.md §3.2). Same shape as pytorch_adapter.py -- only the
tensor <-> raw-bytes conversion differs (tf.Tensor via .numpy() instead of
torch's .numpy()); the remote call sequence underneath is identical because
both go through the same accel_client.py/Execute(OP_VECTOR_ADD) path.
"""
import sys

import numpy as np
import tensorflow as tf

from accel_client import AccelSession


def remote_add(session: AccelSession, a: tf.Tensor, b: tf.Tensor) -> tf.Tensor:
    """Computes a + b on the node_agent's GPU (via Execute(OP_VECTOR_ADD)),
    not locally. a/b must be 1-D float32 tensors of the same length."""
    if a.dtype != tf.float32 or b.dtype != tf.float32:
        raise ValueError("remote_add: only float32 tensors are supported by OP_VECTOR_ADD")
    if a.shape != b.shape or len(a.shape) != 1:
        raise ValueError("remote_add: a and b must be 1-D tensors of equal length")
    n = int(a.shape[0])

    a_id = session.alloc_tensor(n)
    b_id = session.alloc_tensor(n)
    out_id = session.alloc_tensor(n)
    session.upload(a_id, np.ascontiguousarray(a.numpy()).tobytes())
    session.upload(b_id, np.ascontiguousarray(b.numpy()).tobytes())
    session.execute_vector_add(a_id, b_id, out_id, n)
    out_bytes = session.download(out_id, n * 4)
    return tf.convert_to_tensor(np.frombuffer(out_bytes, dtype=np.float32))


if __name__ == "__main__":
    host_ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    host_port = int(sys.argv[2]) if len(sys.argv) > 2 else 51000

    a = tf.range(1024, dtype=tf.float32)
    b = tf.range(1024, dtype=tf.float32) * 2 + 1
    expected = a + b

    with AccelSession(host_ip, host_port, client_id="tensorflow-adapter-demo") as sess:
        out = remote_add(sess, a, b)

    ok = bool(tf.reduce_all(tf.abs(out - expected) < 1e-6))
    print(f"tensorflow_adapter remote_add ok={ok} sample out[0]={out[0].numpy()} "
          f"expected={expected[0].numpy()}")
    sys.exit(0 if ok else 1)
