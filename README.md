# RDMA Resource Distribution System — Node Agent

Data Plane component of the RDMA Resource Distribution System: owns the
RDMA-capable Memory/GPU/NPU/FPGA/Custom-Accelerator resources on a node, and
the Remote Accelerator Runtime that actually executes PyTorch/TensorRT
inference requests on behalf of a remote client.

```
Control Plane = gRPC    -- Harsper-Resource-Disaggregation-HostAgent
Data Plane    = RDMA   <-- this repo (node_agent, middleware/)
```

Sibling repository: [Harsper-Resource-Disaggregation-HostAgent](https://github.com/Harsper-Resource-Disaggregation/Harsper-Resource-Disaggregation-HostAgent)

## Layout

| Path | Contents |
|---|---|
| `node_agent/` | DeviceManager, ResourceAllocator, ResourceMonitor, gRPC server glue |
| `middleware/` | RDMA middleware (libibverbs/librdmacm-based: Context/PD/MR/CQ/QP lifecycle, `RdmaEndpoint`) |
| `driver_interface/` / `firmware_interface/` | Mock GPU/NPU/FPGA driver and firmware simulation (Phase 0-13) |
| `accelerator_runtime/` | Remote Accelerator Runtime — `MockCudaBackend`/`RealCudaBackend`, `AcceleratorSessionManager`, `RemoteTensor` |
| `grpc_control/` | Node-side half of the Control Plane transport: `grpc_node_server` (serves `NodeControlService` + `AcceleratorControlService`) + `grpc_host_client` (register/heartbeat calls to the Host) |
| `common/` | Shared utilities (logging, resource types, latency counters) |
| `proto/` | `resource_control.proto` / `accelerator_control.proto` (shared with the Host Agent repo) |
| `app/` | CLI clients: `resource_client`, `cmd_rtt_client`, `accel_test_client`, `cat_dog_rdma_client`, `object_detect_rdma_client`, `e2e_bandwidth_client`, `rdma_test_client` |
| `clients/` | Python SDK, Python Host-Control SDK, C++ SDK (`rdma_resource_sdk`) |

## Build

```bash
mkdir build-real && cd build-real
cmake -DENABLE_MOCK_RDMA=OFF ..   # Real RDMA Mode -- needs an actual RDMA NIC
make -j
```

Requires: a C++17 compiler, CMake >= 3.16, `protobuf-compiler`,
`protobuf-compiler-grpc`, `libprotobuf-dev`, `libgrpc++-dev`,
`libibverbs-dev`, `librdmacm-dev`.

For development/CI without RDMA hardware, use Mock RDMA Mode instead
(`-DENABLE_MOCK_RDMA=ON`, plain TCP + memcpy standing in for the RDMA data
path) — **never mix a Mock-built binary with a Real-built one; the wire
protocol differs.**

Run: `./node_agent --node-id 1 --host-ip <host> --gpu 4
--accelerator-backend real ...` (see `node_agent/src/main.cpp` for the full
flag list).
