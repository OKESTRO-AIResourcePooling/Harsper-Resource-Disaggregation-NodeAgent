# rdma-resource-sdk

Ergonomic Python SDK for the RDMA Remote GPU Resource Distribution System.

```python
from rdma_resource import Client, ResourceRequest

with Client(host="192.168.0.100") as client:
    request = ResourceRequest(gpu_count=1, gpu_memory_mb=2048, rdma_required=True)
    with client.allocate(request) as allocation:
        print("Allocated Node:", allocation.node_id)
        print("Allocated GPU:", allocation.gpu_id)
        result = allocation.infer(model="cat_dog", image="cat.jpg")
        print("Prediction:", result.label)
        print("Confidence:", result.confidence)
```

See `docs/release/SDK_API_DESIGN.md` and `docs/06_SDK_API_Reference.md` (root of this
repository) for the full API reference, error handling, and known limitations.

License: MIT.
