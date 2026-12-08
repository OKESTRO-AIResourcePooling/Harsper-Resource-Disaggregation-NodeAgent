#!/usr/bin/env python3
"""Example 03: mTLS channel setup + idempotency_key retry safety.

mTLS requires a Host Agent actually started with --tls-ca/--tls-cert/
--tls-key and a client.crt/client.key issued for the "rdma-client" role
(scripts/gen_certs.sh) -- pass --insecure to skip that part and only
exercise the idempotency_key behavior against a plain-text Host Agent.

Usage:
    python 03_mtls_and_idempotency.py <host> <ca.crt> <client.crt> <client.key> [port]
    python 03_mtls_and_idempotency.py <host> --insecure [port]
"""
import sys

from rdma_hostctl import Client, ResourceType, TlsCredentials


def main():
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 1
    host = sys.argv[1]

    if sys.argv[2] == "--insecure":
        tls = None
        port = int(sys.argv[3]) if len(sys.argv) > 3 else 15000
    else:
        if len(sys.argv) < 5:
            print(__doc__, file=sys.stderr)
            return 1
        ca_cert, client_cert, client_key = sys.argv[2], sys.argv[3], sys.argv[4]
        tls = TlsCredentials(ca_cert_path=ca_cert, client_cert_path=client_cert, client_key_path=client_key)
        port = int(sys.argv[5]) if len(sys.argv) > 5 else 15000

    with Client(host=host, port=port, tls=tls) as client:
        key = "example-03-demo-key"
        first = client.allocate(ResourceType.MEMORY, size=1024, idempotency_key=key)
        print(f"first call  -> alloc_id={first.alloc_id}")

        # Same idempotency_key, same type/size: returns the SAME allocation,
        # does not allocate a second time.
        retry = client.allocate(ResourceType.MEMORY, size=1024, idempotency_key=key)
        print(f"retry call  -> alloc_id={retry.alloc_id} (should match first)")
        assert retry.alloc_id == first.alloc_id, "idempotent replay did not return the same alloc_id"

        client.free(first.alloc_id, first.ownership_key)
        print("FREE SUCCESS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
