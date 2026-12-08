# About this split

This repository was split out of a larger monorepo
(`rdma-resource-system_fixed`) so Host Agent and Node Agent could each have
their own GitHub repository. The split point was decided from an actual
source-level dependency check, not a guess:

- Node Agent owns the Data Plane: `middleware/` (RDMA), `driver_interface/` +
  `firmware_interface/` (Mock GPU/NPU/FPGA simulation), and
  `accelerator_runtime/` (Mock/Real CUDA backends, PyTorch/TensorRT
  execution, `AcceleratorSessionManager`) — none of which Host Agent needs.
- `grpc_control/` in the original monorepo compiles *both*
  `grpc_host_server.cpp` (needs `host_agent.h`) and `grpc_node_server.cpp`
  (needs `node_agent.h`) into one library. Here, only the Node-side half
  (`grpc_node_server.cpp` + `grpc_host_client.cpp`) is built — the Host-side
  half lives in the sibling repo below.
- The bundled `app/` CLI clients and `clients/` SDKs are duplicated into both
  repos by project decision, so either repo is a complete, independently
  buildable unit.

Verified: this repo configures and builds cleanly with
`-DENABLE_MOCK_RDMA=OFF` (Real RDMA Mode, matching production) on a host with
an actual RDMA NIC, and both `-DENABLE_MOCK_RDMA=ON`/`OFF` configure+build on
a plain GitHub Actions runner with no RDMA hardware
(`.github/workflows/build.yml`, every push).

Sibling repository: [Harsper-Resource-Disaggregation-HostAgent](https://github.com/Harsper-Resource-Disaggregation/Harsper-Resource-Disaggregation-HostAgent)
