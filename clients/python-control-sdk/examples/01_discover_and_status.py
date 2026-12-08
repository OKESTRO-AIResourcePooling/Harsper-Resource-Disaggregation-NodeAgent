#!/usr/bin/env python3
"""Example 01: list every Node Host Agent currently knows about, and its
free capacity.

Usage:
    python 01_discover_and_status.py <host> [port]
"""
import sys

from rdma_hostctl import Client


def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <host> [port]", file=sys.stderr)
        return 1
    host = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 15000

    with Client(host=host, port=port) as client:
        nodes = client.discover_nodes()
        if not nodes:
            print("(no nodes registered with this Host Agent yet)")
            return 0
        for n in nodes:
            print(f"node_uuid={n.node_uuid} host={n.hostname or '?'} alive={n.alive}")
            print(f"  memory: {n.free_memory_bytes}/{n.total_memory_bytes} bytes free")
            print(f"  gpu_free={n.gpu_free} npu_free={n.npu_free} fpga_free={n.fpga_free}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
