"""TensorRT Adapter / Engine Cache PoC (WBS 15.4, docs/architecture/
framework-adapters-and-engine-cache.md §3.3).

Builds a small elementwise-add TensorRT engine (Python Builder API --
proven standalone earlier against this same environment), uploads it once
via AssetRegister (node_agent caches the bytes + validates them by actually
deserializing on the server, RealCudaBackend::register_engine() ->
node_agent/scripts/trt_run_once.py --validate), then runs it through
Execute(OP_TRT_ENGINE_EXECUTE) -- the server shells out to the same helper
script to actually execute the engine on the real GPU (see
accelerator_runtime/src/real_cuda_backend.cpp's execute_engine() for why:
TensorRT's pip wheels ship no C++ headers, so this can't be a dlopen+vtable
call the way cudart/cublas are).
"""
import sys

import numpy as np
import tensorrt as trt

from accel_client import AccelSession


def build_elementwise_add_engine(n: int) -> bytes:
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network()
    a = network.add_input("a", trt.float32, (n,))
    b = network.add_input("b", trt.float32, (n,))
    out = network.add_elementwise(a, b, trt.ElementWiseOperation.SUM).get_output(0)
    out.name = "out"
    network.mark_output(out)
    config = builder.create_builder_config()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("build_serialized_network returned None")
    return bytes(serialized)


def main():
    host_ip = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    host_port = int(sys.argv[2]) if len(sys.argv) > 2 else 51000
    n = 1024

    engine_blob = build_elementwise_add_engine(n)
    print(f"built TensorRT engine: {len(engine_blob)} bytes")

    a = np.arange(n, dtype=np.float32)
    b = (np.arange(n, dtype=np.float32) * 2) + 1
    expected = a + b

    with AccelSession(host_ip, host_port, client_id="tensorrt-adapter-demo") as sess:
        asset_id = sess.register_asset("tensorrt", engine_blob)
        print(f"AssetRegister OK asset_id={asset_id}")

        a_id = sess.alloc_tensor(n)
        b_id = sess.alloc_tensor(n)
        out_id = sess.alloc_tensor(n)
        sess.upload(a_id, a.tobytes())
        sess.upload(b_id, b.tobytes())

        sess.execute_engine(asset_id, [a_id, b_id], [out_id])
        out_bytes = sess.download(out_id, n * 4)
        out = np.frombuffer(out_bytes, dtype=np.float32)

        sess.release_asset(asset_id)
        print("AssetRelease OK")

    ok = bool(np.allclose(out, expected))
    print(f"tensorrt_adapter engine_execute ok={ok} sample out[0]={out[0]} expected={expected[0]}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
