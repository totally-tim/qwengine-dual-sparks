# Gated-residual stream norm + inject (see gr.h).
add_library(qwengine_kernels_gr STATIC gr.cu)
if(CMAKE_CUDA_ARCHITECTURES STREQUAL "121a")
  target_compile_definitions(qwengine_kernels_gr PRIVATE QWENGINE_GB10_GR_TILES=1)
endif()
qwengine_cuda_target(qwengine_kernels_gr)
qwengine_internal_includes(qwengine_kernels_gr)
target_link_libraries(qwengine_kernels_gr PUBLIC qwengine_core)
