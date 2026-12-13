add_library(qwengine_kernels_gdn STATIC
  storage.cpp
  conv.cu
  norm.cu
  recurrent.cu
  prefill.cu
)
qwengine_cuda_target(qwengine_kernels_gdn)
qwengine_internal_includes(qwengine_kernels_gdn)
target_link_libraries(qwengine_kernels_gdn PUBLIC qwengine_core)
