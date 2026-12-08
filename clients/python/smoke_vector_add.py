"""Standalone sanity check for accel_client.py's Mock RDMA reimplementation
and OP_VECTOR_ADD path, before building anything on top of it (WBS 15.1
groundwork for 15.2~15.6). Not itself a WBS deliverable.
"""
import struct
import sys

from accel_client import AccelSession

HOST_IP = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
HOST_PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 51000
N = 1024

with AccelSession(HOST_IP, HOST_PORT) as sess:
    a_id = sess.alloc_tensor(N)
    b_id = sess.alloc_tensor(N)
    out_id = sess.alloc_tensor(N)

    a = [float(i) for i in range(N)]
    b = [float(2 * i + 1) for i in range(N)]
    expected = [x + y for x, y in zip(a, b)]

    sess.upload(a_id, struct.pack(f"<{N}f", *a))
    sess.upload(b_id, struct.pack(f"<{N}f", *b))
    sess.execute_vector_add(a_id, b_id, out_id, N)
    out_bytes = sess.download(out_id, N * 4)
    out = struct.unpack(f"<{N}f", out_bytes)

    ok = all(abs(o - e) < 1e-6 for o, e in zip(out, expected))
    print(f"roundtrip_ok={ok} sample out[0]={out[0]} expected={expected[0]}")
    sys.exit(0 if ok else 1)
