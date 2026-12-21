rad_add_plugin(sealkv kernels SOURCES registry.cpp HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/native.hip
               ${CMAKE_CURRENT_SOURCE_DIR}/wmma.hip
               GPU_TARGETS gfx1201 INCLUDES ${CMAKE_SOURCE_DIR}/libr4d ${CMAKE_SOURCE_DIR}/kernelcommon)
set_source_files_properties(wmma.hip PROPERTIES COMPILE_OPTIONS "-mllvm=-amdgpu-enable-vopd=false")
target_compile_options(sealkv PRIVATE -ffp-contract=off)
