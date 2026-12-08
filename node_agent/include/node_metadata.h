#pragma once
#include <string>
#include <vector>
#include "resource_control.pb.h"

// Fills a NodeMetadata proto for this node (WBS 4.2,
// docs/architecture/node-metadata.md §3.4).
//
// hostname/machine_id/primary_mac/rdma_device_guid/os_release/kernel_version
// are auto-discovered best-effort -- any field that can't be read is left
// empty and registration still proceeds (never fatal). `host_ip` is used only
// to choose which local interface's MAC to report. rack/zone/extra_capabilities
// are operator-supplied (CLI) and may be empty. `capabilities` always contains
// at least "mock-rdma" or "real-rdma".
rdma_resource::NodeMetadata collect_node_metadata(const std::string& host_ip,
                                                  const std::string& rack,
                                                  const std::string& zone,
                                                  const std::vector<std::string>& extra_capabilities);
