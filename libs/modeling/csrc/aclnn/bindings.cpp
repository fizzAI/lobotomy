#include <torch/extension.h>

#include "aclnn_ops.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("add_f32", &lobotomy::aclnn::add_f32, "ACLNN float32 tensor addition (infrastructure example)");
}
