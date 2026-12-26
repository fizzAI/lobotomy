#include "aclnn_common.h"
#include "aclnnop/aclnn_add.h"

namespace lobotomy::aclnn {

at::Tensor add_f32(const at::Tensor& self, const at::Tensor& other) {
  check_npu_f32_contiguous(self, "self");
  check_npu_f32_contiguous(other, "other");
  TORCH_CHECK(other.device() == self.device(), "tensors must be on the same NPU");
  TORCH_CHECK(self.sizes() == other.sizes(), "tensors must have the same shape");

  at::Tensor out = at::empty_like(self);
  TensorHandle self_desc(self);
  TensorHandle other_desc(other);
  TensorHandle out_desc(out);
  ScalarHandle alpha(1.0f);

  uint64_t workspace_size = 0;
  aclOpExecutor* executor = nullptr;
  check_status(
      aclnnAddGetWorkspaceSize(
          self_desc.get(),
          other_desc.get(),
          alpha.get(),
          out_desc.get(),
          &workspace_size,
          &executor),
      "aclnnAddGetWorkspaceSize");
  Workspace workspace(workspace_size, self);
  check_status(
      aclnnAdd(workspace.get(), workspace.size(), executor, current_stream(self)),
      "aclnnAdd");
  return out;
}

}  // namespace lobotomy::aclnn
