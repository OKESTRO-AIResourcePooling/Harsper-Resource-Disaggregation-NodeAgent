#include "accelerator_topology.h"
#include "hardware_discovery.h"
#include "log.h"

rdma_resource::AcceleratorTopology collect_accelerator_topology() {
    rdma_resource::AcceleratorTopology t;

    for (const auto& n : hw_discovery::discover_numa_topology()) {
        auto* out = t.add_numa_nodes();
        out->set_node_id(n.node_id);
        out->set_cpu_list(n.cpu_list);
        out->set_memory_bytes(n.memory_bytes.value_or(0));
    }

    for (const auto& a : hw_discovery::discover_pci_accelerators()) {
        auto* out = t.add_accelerators();
        out->set_pci_address(a.pci_address);
        out->set_vendor_id(a.vendor_id);
        out->set_device_id(a.device_id);
        out->set_pci_class(a.pci_class);
        out->set_numa_node(a.numa_node);
    }

    for (const auto& r : hw_discovery::discover_rdma_nic_topology()) {
        auto* out = t.add_rdma_nics();
        out->set_device_name(r.device_name);
        out->set_pci_address(r.pci_address);
        out->set_numa_node(r.numa_node);
    }

    LOG_INFO("AcceleratorTopology", "collected numa_nodes=" << t.numa_nodes_size()
             << " accelerators=" << t.accelerators_size()
             << " rdma_nics=" << t.rdma_nics_size());
    return t;
}
