#pragma once

#include <ATen/ATen.h>

namespace lobotomy::aclnn {

at::Tensor add_f32(const at::Tensor& self, const at::Tensor& other);

}  // namespace lobotomy::aclnn
