add_executable(limbox_hello hello.cu)
target_link_libraries(limbox_hello PRIVATE limbox::limbox)

# Fractal examples: one CUDA object per precision so that they build in parallel.
find_package(PNG)
if(NOT PNG_FOUND)
    message(STATUS "libpng not found: fractal examples disabled")
    return()
endif()

add_library(fractal_engine STATIC renderer.cu)
target_link_libraries(fractal_engine PUBLIC limbox::limbox)
target_include_directories(fractal_engine PUBLIC ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})

# 0 is native double, 2 is FloatFloat, the others are the number of 32 bit limbs.
foreach(prec 0 2 3 4 6 8 12 16)
    add_library(fractal_kernels_${prec} OBJECT kernels.cu)
    target_compile_definitions(fractal_kernels_${prec} PRIVATE FRACTAL_LIMBS=${prec})
    target_link_libraries(fractal_kernels_${prec} PRIVATE limbox::limbox)
    target_sources(fractal_engine PRIVATE $<TARGET_OBJECTS:fractal_kernels_${prec}>)
endforeach()

add_executable(limbox_render render.cpp)
target_link_libraries(limbox_render PRIVATE fractal_engine PNG::PNG)

add_executable(limbox_raymarch raymarch.cu)
target_link_libraries(limbox_raymarch PRIVATE limbox::limbox PNG::PNG)

find_package(OpenGL)
find_package(glfw3 QUIET)
find_package(GLEW QUIET)
if(OpenGL_FOUND AND glfw3_FOUND AND GLEW_FOUND)
    add_executable(limbox_viewer viewer.cpp)
    target_link_libraries(limbox_viewer PRIVATE fractal_engine PNG::PNG glfw GLEW::GLEW OpenGL::GL)
else()
    message(STATUS "OpenGL, GLFW or GLEW not found: fractal viewer disabled")
endif()

# Pseudospectra with Eigen, compiled at run time: needs eigen-nvrtc.
if(LIMBOX_EIGEN_DIR)
    find_package(CUDAToolkit REQUIRED)
    list(GET CUDAToolkit_INCLUDE_DIRS 0 LIMBOX_CUDA_INCLUDE)
    foreach(name pseudospectrum wilkinson newton_system pendulum lyapunov)
        add_executable(limbox_${name} ${name}.cpp)
        target_include_directories(limbox_${name} PRIVATE
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} ${LIMBOX_EIGEN_DIR})
        target_compile_definitions(limbox_${name} PRIVATE
            LIMBOX_INCLUDE="${PROJECT_SOURCE_DIR}/include" EIGEN_INCLUDE="${LIMBOX_EIGEN_DIR}"
            CUDA_INCLUDE="${LIMBOX_CUDA_INCLUDE}" EXAMPLES_INCLUDE="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(limbox_${name} PRIVATE limbox::limbox CUDA::nvrtc CUDA::cuda_driver PNG::PNG)
        set_source_files_properties(${name}.cpp PROPERTIES COMPILE_OPTIONS "-x;c++")
    endforeach()
endif()
