"""Optional mTLS channel setup for rdma_hostctl.

Mirrors the server's TlsConfig (grpc_control/include/tls_config.h) and
Client-role certificate convention (docs/architecture/grpc-authorization.md
§3.2): all three paths set => mutual TLS; none set => plain-text
(InsecureChannelCredentials, this package's default); one or two set => a
misconfiguration, raised loudly rather than silently downgraded.

Client-only RPCs (AllocateResource/FreeResource) require the peer
certificate's CN to be "rdma-client" when the Host Agent itself has mTLS
enabled -- pass the client.crt/client.key issued for that role.
"""
from dataclasses import dataclass
from typing import Optional

import grpc

__all__ = ["TlsCredentials", "build_channel"]


@dataclass
class TlsCredentials:
    ca_cert_path: str = ""
    client_cert_path: str = ""
    client_key_path: str = ""

    def _count_set(self) -> int:
        return sum(1 for v in (self.ca_cert_path, self.client_cert_path, self.client_key_path) if v)

    def enabled(self) -> bool:
        return self._count_set() == 3

    def partial(self) -> bool:
        n = self._count_set()
        return 0 < n < 3


def build_channel(host: str, port: int, tls: Optional[TlsCredentials]) -> grpc.Channel:
    """Builds the gRPC channel this package's Client uses for every call.
    Raises ValueError eagerly on a partial TlsCredentials (same policy as
    the C++/Host side: a half-configured mTLS setup must fail loudly, not
    silently fall back to plain-text)."""
    target = f"{host}:{port}"
    if tls is None or not (tls.enabled() or tls.partial()):
        return grpc.insecure_channel(target)
    if tls.partial():
        raise ValueError(
            "TlsCredentials.ca_cert_path/client_cert_path/client_key_path must all be set "
            "together, or all left empty for plain-text -- refusing a half-configured mTLS setup")

    with open(tls.ca_cert_path, "rb") as f:
        ca_cert = f.read()
    with open(tls.client_cert_path, "rb") as f:
        client_cert = f.read()
    with open(tls.client_key_path, "rb") as f:
        client_key = f.read()

    creds = grpc.ssl_channel_credentials(
        root_certificates=ca_cert, private_key=client_key, certificate_chain=client_cert)
    return grpc.secure_channel(target, creds)
