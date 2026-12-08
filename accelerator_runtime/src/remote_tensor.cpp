#include "remote_tensor.h"

namespace accel {
namespace remote_tensor {

size_t dtype_size_bytes(DType dtype) {
    switch (dtype) {
        case DType::FLOAT32: return 4;
        case DType::FLOAT16: return 2;
        case DType::INT32:   return 4;
        case DType::INT64:   return 8;
        case DType::UINT8:   return 1;
        case DType::BOOL:    return 1;
        default:             return 0; // unreachable for a valid enum value
    }
}

bool validate_shape(const std::vector<int64_t>& shape, std::string& error_out) {
    if (shape.empty()) {
        error_out = "shape must have at least one dimension";
        return false;
    }
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] <= 0) {
            error_out = "shape[" + std::to_string(i) + "]=" + std::to_string(shape[i])
                        + " must be positive";
            return false;
        }
    }
    return true;
}

uint64_t compute_size_bytes(DType dtype, const std::vector<int64_t>& shape) {
    uint64_t elems = 1;
    for (int64_t d : shape) elems *= static_cast<uint64_t>(d);
    return elems * static_cast<uint64_t>(dtype_size_bytes(dtype));
}

std::vector<int64_t> row_major_contiguous_stride(const std::vector<int64_t>& shape) {
    std::vector<int64_t> stride(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    return stride;
}

bool make_tensor(const std::string& tensor_id, const std::string& session_id, DType dtype,
                  const std::vector<int64_t>& shape, MemoryType memory_type,
                  const std::string& memory_handle, const std::string& accelerator_id,
                  RemoteTensor* out, std::string& error_out) {
    if (!out) {
        error_out = "out must not be null";
        return false;
    }
    if (!validate_shape(shape, error_out)) return false;

    RemoteTensor t;
    t.tensor_id = tensor_id;
    t.session_id = session_id;
    t.dtype = dtype;
    t.shape = shape;
    t.stride = row_major_contiguous_stride(shape);
    t.size_bytes = compute_size_bytes(dtype, shape);
    t.memory_type = memory_type;
    t.memory_handle = memory_handle;
    t.accelerator_id = accelerator_id;
    t.state = TensorState::CREATED;
    *out = std::move(t);
    return true;
}

} // namespace remote_tensor
} // namespace accel
