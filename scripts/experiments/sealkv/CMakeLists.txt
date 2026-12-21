rad_add_plugin(sealkv kernels SOURCES registry.cpp HIP_SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/native.hip
               GPU_TARGETS gfx1201 INCLUDES ${CMAKE_SOURCE_DIR}/libr4d)
target_compile_options(sealkv PRIVATE -ffp-contract=off)
