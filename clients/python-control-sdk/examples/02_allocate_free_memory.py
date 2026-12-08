#!/usr/bin/env python3
"""Example 02: allocate a small Memory region, inspect its RDMA info, then
free it -- covers both the success path and the "free with a deliberately
wrong ownership_key" rejection path, so a new integrator sees both shapes.

Usage:
    python 02_allocate_free_memory.py <host> [port]
"""
import sys

from rdma_hostctl import Client, InvalidArgumentError, ResourceType


def main():
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <host> [port]", file=sys.stderr)
        return 1
    host = sys.argv[1]
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 15000

    with Client(host=host, port=port) as client:
        alloc = client.allocate(ResourceType.MEMORY, size=4096)
        print(f"ALLOC SUCCESS alloc_id={alloc.alloc_id} node_uuid={alloc.node_uuid}")
        print(f"  RDMA target: {alloc.node_ip}:{alloc.node_rdma_port} "
              f"remote_addr=0x{alloc.remote_addr:x} rkey=0x{alloc.rkey:x} size={alloc.size}")
        print("  (실제 RDMA WRITE/READ는 이 SDK 범위 밖 -- 호출자 자신의 RDMA 코드로 수행)")

        # Deliberately wrong key -- demonstrates Host rejects before contacting the Node.
        try:
            client.free(alloc.alloc_id, ownership_key="not-the-real-key")
        except InvalidArgumentError as e:
            print(f"EXPECTED REJECTION (wrong ownership_key): {e}")

        client.free(alloc.alloc_id, alloc.ownership_key)
        print(f"FREE SUCCESS alloc_id={alloc.alloc_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
