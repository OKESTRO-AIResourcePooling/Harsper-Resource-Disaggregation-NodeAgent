#pragma once
#include <cstdint>
#include <string>
#include <vector>

// Common Tensor representation shared by every Framework Adapter (WBS 15.1,
// docs/architecture/remote-tensor-framework-api.md). PyTorch/TensorFlow/
// TensorRT adapters (WBS 15.2/15.3/15.4) all consume this same type instead
// of inventing their own -- that convergence is this header's entire job.
//
// rdma_descriptor (remote_addr+rkey) is deliberately NOT a field here: the
// Tensor's bulk data location is tracked separately by rdma-data-agent's
// Tensor RDMA session machinery, referenced only by tensor_id (design doc
// §3.1/§3.4) -- Control Plane metadata and Data Plane location stay split,
// same as everywhere else in this project.
namespace accel {

enum class DType { FLOAT32, FLOAT16, INT32, INT64, UINT8, BOOL };
enum class MemoryType { HOST_DDR, GPU_VRAM };
enum class TensorState { CREATED, READY, RELEASED, FAILED };

struct RemoteTensor {
    std::string tensor_id;
    std::string session_id;
    DType dtype = DType::FLOAT32;
    std::vector<int64_t> shape;
    std::vector<int64_t> stride;      // always derived (§3.2) -- never set directly by callers
    uint64_t size_bytes = 0;          // always derived (§3.2) -- never set directly by callers
    MemoryType memory_type = MemoryType::HOST_DDR;
    std::string memory_handle;        // Virtual GPU Handle (opaque) -- never a real pointer
    std::string accelerator_id;
    uint64_t generation = 0;
    int64_t lease_expires_ms = 0;
    TensorState state = TensorState::CREATED;
};

namespace remote_tensor {

// Bytes per element for `dtype` (e.g. FLOAT32 -> 4, INT64 -> 8, UINT8 -> 1).
size_t dtype_size_bytes(DType dtype);

// Rejects shapes that could not possibly describe a real tensor: empty,
// zero, or negative dimensions. Does not reject "large" shapes -- that is a
// capacity/allocation-time concern, not a shape-validity one.
bool validate_shape(const std::vector<int64_t>& shape, std::string& error_out);

// product(shape) * dtype_size_bytes(dtype). Caller must validate_shape()
// first -- this does not re-validate (callers that skip validation get
// whatever a negative/zero dimension's product computes to, by design: a
// cheap pure function, not a second enforcement point).
uint64_t compute_size_bytes(DType dtype, const std::vector<int64_t>& shape);

// The default (and, for this design, only) stride a RemoteTensor is ever
// given: row-major/C-contiguous. No Framework Adapter needs a non-default
// stride yet (Ponytail -- don't add what nothing uses).
std::vector<int64_t> row_major_contiguous_stride(const std::vector<int64_t>& shape);

// Convenience factory: validates shape, derives stride/size_bytes, fills in
// the rest of the fields verbatim. Returns false (and leaves *out
// untouched) if the shape is invalid.
bool make_tensor(const std::string& tensor_id, const std::string& session_id, DType dtype,
                  const std::vector<int64_t>& shape, MemoryType memory_type,
                  const std::string& memory_handle, const std::string& accelerator_id,
                  RemoteTensor* out, std::string& error_out);

} // namespace remote_tensor
} // namespace accel
