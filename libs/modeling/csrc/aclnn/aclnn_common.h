#pragma once

#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <acl/acl.h>
#include <aclnn/acl_meta.h>

#include <cstdint>

namespace lobotomy::aclnn {

inline void check_status(aclnnStatus status, const char* op) {
  TORCH_CHECK(status == 0, op, " failed with aclnn status ", status);
}

inline void check_npu_f32_contiguous(const at::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1, name, " must be on NPU");
  TORCH_CHECK(tensor.scalar_type() == at::kFloat, name, " must be float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

inline aclTensor* create_tensor(const at::Tensor& tensor) {
  check_npu_f32_contiguous(tensor, "tensor");
  const auto sizes = tensor.sizes();
  const auto strides = tensor.strides();
  aclTensor* descriptor = aclCreateTensor(
      sizes.data(),
      static_cast<uint64_t>(sizes.size()),
      ACL_FLOAT,
      strides.data(),
      0,
      ACL_FORMAT_ND,
      sizes.data(),
      static_cast<uint64_t>(sizes.size()),
      tensor.data_ptr());
  TORCH_CHECK(descriptor != nullptr, "aclCreateTensor failed");
  return descriptor;
}

class TensorHandle {
 public:
  explicit TensorHandle(const at::Tensor& tensor) : descriptor_(create_tensor(tensor)) {}
  ~TensorHandle() {
    if (descriptor_ != nullptr) {
      aclDestroyTensor(descriptor_);
    }
  }
  TensorHandle(const TensorHandle&) = delete;
  TensorHandle& operator=(const TensorHandle&) = delete;
  aclTensor* get() const { return descriptor_; }

 private:
  aclTensor* descriptor_;
};

class ScalarHandle {
 public:
  explicit ScalarHandle(float value) : value_(value), descriptor_(aclCreateScalar(&value_, ACL_FLOAT)) {
    TORCH_CHECK(descriptor_ != nullptr, "aclCreateScalar failed");
  }
  ~ScalarHandle() {
    if (descriptor_ != nullptr) {
      aclDestroyScalar(descriptor_);
    }
  }
  ScalarHandle(const ScalarHandle&) = delete;
  ScalarHandle& operator=(const ScalarHandle&) = delete;
  aclScalar* get() const { return descriptor_; }

 private:
  float value_;
  aclScalar* descriptor_;
};

inline aclrtStream current_stream(const at::Tensor& tensor) {
  // Drain the torch-npu task queue before returning the raw stream so direct
  // ACLNN launches stay ordered after earlier queued PyTorch and Triton ops.
  return c10_npu::getCurrentNPUStream(tensor.device().index()).stream(true);
}

class Workspace {
 public:
  Workspace(uint64_t size, const at::Tensor& reference) : size_(size) {
    if (size_ != 0) {
      tensor_ = at::empty({static_cast<int64_t>(size_)}, reference.options().dtype(at::kByte));
      pointer_ = tensor_.data_ptr();
    }
  }
  void* get() const { return pointer_; }
  uint64_t size() const { return size_; }

 private:
  uint64_t size_;
  at::Tensor tensor_;
  void* pointer_ = nullptr;
};

}  // namespace lobotomy::aclnn
