#pragma once
#include "resource_control.pb.h"

// Fills an AcceleratorTopology proto for this node (WBS 14.1,
// docs/REMOTE_ACCELERATOR_ARCHITECTURE.md). Thin wrapper around
// hw_discovery::discover_numa_topology/discover_pci_accelerators/
// discover_rdma_nic_topology -- this file only maps their output into the
// wire format and logs it; all discovery logic lives in hardware_discovery.
// Always opt-in via --auto-detect, same as WBS 3.5's hardware_discovery
// (DEC pattern: new flag off by default, zero behavior change otherwise).
rdma_resource::AcceleratorTopology collect_accelerator_topology();
