# rdma-host-control-sdk

외부 Client 개발자를 위한, **Client ↔ Host Agent Control Plane 전용** Python SDK다.
`HostControlService`(proto/resource_control.proto) 중 Client 역할이 실제로 호출하는 RPC만 감싼다:

- `discover_nodes()` — `GetResourceStatus`
- `allocate()` / `free()` — `AllocateResource` / `FreeResource`
- `query_allocation()` — `QueryAllocation`
- `get_scheduler_decisions()` — `GetSchedulerDecisions` (진단용)

자세한 프로토콜 설명(인증 모델, 메시지 필드, 시퀀스)은 저장소 루트의
"Client ↔ Host Agent 통신 프로토콜 및 연동 문서"를 참고한다. 이 SDK는 그 문서에 기술된
Control Plane 계약을 코드로 옮긴 것이다.

## 범위 밖 (이 SDK가 하지 않는 일)

- **RDMA Data Plane 전송.** `allocate()`가 MEMORY 자원에 대해 돌려주는 `node_ip`/
  `node_rdma_port`/`remote_addr`/`rkey`로 실제 RDMA WRITE/READ를 수행하는 것은 호출자의
  몫이다 — Host Agent는 이 경로에 전혀 관여하지 않으며, 이 SDK도 흉내내지 않는다
  (프로젝트의 핵심 불변식: Control Plane = gRPC, Data Plane = RDMA, 둘은 완전히 분리됨).
- **GPU Accelerator Session.** GPU 자원을 `allocate()`한 뒤 `node_grpc_port`로 Node에
  직접 연결해 `AcceleratorControlService`(SessionCreate/Execute 등)를 여는 것은 별도
  프로토콜이며 이 SDK의 범위 밖이다. 내부 전용 `clients/python/rdma_resource` SDK가
  이 기능(+ PyTorch/TensorFlow/TensorRT 어댑터)까지 포함한다 — 이 패키지와는 목적이 다른
  별개 패키지다.

## 설치

```bash
pip install -e .
```

## 빠른 사용 예시

```python
from rdma_hostctl import Client, ResourceType

with Client(host="192.168.0.100") as client:
    for node in client.discover_nodes():
        print(node.node_uuid, node.alive, node.free_memory_bytes, "bytes free")

    alloc = client.allocate(ResourceType.MEMORY, size=4096)
    try:
        print("alloc_id:", alloc.alloc_id)
        print("RDMA target:", alloc.node_ip, alloc.node_rdma_port, hex(alloc.remote_addr), hex(alloc.rkey))
        # ... 여기서 호출자 자신의 RDMA 코드로 alloc.node_ip:alloc.node_rdma_port에
        # ... 접속해 (alloc.remote_addr, alloc.rkey)를 대상으로 WRITE/READ 수행 ...
    finally:
        client.free(alloc.alloc_id, alloc.ownership_key)
```

## mTLS (선택)

Host Agent가 mTLS로 기동되어 있다면(§`--tls-ca/cert/key`), `rdma-client` 역할로 발급된
인증서(`client.crt`/`client.key`, CA는 `ca.crt`)를 `TlsCredentials`로 넘긴다. 셋 중
하나라도 빠지면(절반만 설정) 조용히 평문으로 내려가지 않고 즉시 `ValueError`를 낸다.

```python
from rdma_hostctl import Client, TlsCredentials

tls = TlsCredentials(ca_cert_path="ca.crt", client_cert_path="client.crt", client_key_path="client.key")
with Client(host="192.168.0.100", tls=tls) as client:
    ...
```

아무것도 넘기지 않으면(기본값) 평문(insecure) 채널을 사용한다 — Host Agent가 mTLS 없이
기동된 내부/테스트 환경과 호환되는 기본 동작이다.

## 에러 처리

모든 공개 메서드는 두 계층의 실패를 동일한 예외 계층구조(`rdma_hostctl.exceptions`)로
통일해서 올린다:

| 계층 | 예시 | 예외 |
|---|---|---|
| gRPC 전송/인가 실패 (응답 바디 자체가 없음) | Host에 연결 불가 | `ConnectionFailedError` |
| | 데드라인 초과 | `RequestTimeoutError` |
| | mTLS 역할 불일치 | `PermissionDeniedError` |
| 비즈니스 레벨 거부 (StatusCode) | 가용 자원 없음 | `NoResourceError` |
| | alloc_id 없음 | `NotFoundError` |
| | ownership_key 불일치 등 | `InvalidArgumentError` |
| | 그 외 거부 | `OperationError` |

전부 `RdmaHostCtlError`의 서브클래스라 필요하면 한 번에 잡을 수 있다.

## 재생성

`rdma_hostctl/generated/`는 `proto/resource_control.proto`로부터 생성된 코드다. 프로토콜이
바뀌면 재생성한다(런타임 의존성 아님, `grpcio-tools`만 필요):

```bash
./generate_protos.sh
```

## 예제

`examples/`에 세 가지 최소 예제가 있다:

- `01_discover_and_status.py` — Node 목록/가용 자원 조회
- `02_allocate_free_memory.py` — Memory 할당 → 해제 (성공/실패 경로 모두)
- `03_mtls_and_idempotency.py` — mTLS 채널 구성 + idempotency_key 재시도 안전성
