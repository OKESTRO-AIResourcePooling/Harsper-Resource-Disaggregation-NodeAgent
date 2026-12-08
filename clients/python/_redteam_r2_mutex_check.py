import sys, time, threading
sys.path.insert(0, ".")
from accel_client import AccelSession
import tensorrt_adapter

HOST_IP, HOST_PORT = "127.0.0.1", 25100
N = 1024

engine_blob = tensorrt_adapter.build_elementwise_add_engine(N)

sessA = AccelSession(HOST_IP, HOST_PORT, client_id="r2-A")
asset_id = sessA.register_asset("tensorrt", engine_blob)
a_id = sessA.alloc_tensor(N); b_id = sessA.alloc_tensor(N); out_id = sessA.alloc_tensor(N)
sessA.upload(a_id, b"\x00\x00\x80\x3f" * N)  # dummy floats
sessA.upload(b_id, b"\x00\x00\x80\x3f" * N)

timings = {}

def run_execute():
    t0 = time.time()
    sessA.execute_engine(asset_id, [a_id, b_id], [out_id])
    timings["execute_seconds"] = time.time() - t0

def run_unrelated_getsessionstatus():
    # Bypasses HostControlService.AllocateResource entirely (no GPU needed) --
    # hits node_agent's AcceleratorControlService/AcceleratorSessionManager
    # directly, the same mutex_ Execute(OP_TRT_ENGINE_EXECUTE) holds.
    import accelerator_control_pb2 as accel_pb2
    time.sleep(0.05)  # let execute_engine grab the lock first
    t0 = time.time()
    req = accel_pb2.SessionStatusRequest(session_id=sessA.session_id, session_token=sessA.session_token)
    sessA.stub.GetSessionStatus(req, timeout=10)
    timings["unrelated_getsessionstatus_seconds"] = time.time() - t0

t1 = threading.Thread(target=run_execute)
t2 = threading.Thread(target=run_unrelated_getsessionstatus)
t1.start(); t2.start()
t1.join(); t2.join()

print("RESULT", timings)
sessA.release_asset(asset_id)
sessA.close()
