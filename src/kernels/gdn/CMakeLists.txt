add_library(qwengine_kernels_gdn STATIC
  storage.cpp
  conv.cu
  norm.cu
  recurrent.cu
  prefill.cu
)
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "121a")
  set_source_files_properties(recurrent.cu PROPERTIES COMPILE_DEFINITIONS QWENGINE_GB10_TREE_FOLD=1)
endif()
qwengine_cuda_target(qwengine_kernels_gdn)
qwengine_internal_includes(qwengine_kernels_gdn)
target_link_libraries(qwengine_kernels_gdn PUBLIC qwengine_core)
