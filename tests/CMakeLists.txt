find_library(MPFR_LIBRARY mpfr)
find_library(GMP_LIBRARY gmp)
if(NOT MPFR_LIBRARY OR NOT GMP_LIBRARY)
    message(STATUS "limbox: MPFR not found, tests disabled")
    return()
endif()

add_executable(test_host test_host.cpp)
target_link_libraries(test_host PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
add_test(NAME host_vs_mpfr COMMAND test_host)

add_executable(test_edges test_edges.cpp)
target_link_libraries(test_edges PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
add_test(NAME corner_cases COMMAND test_edges)

add_executable(test_working_error test_working_error.cpp)
target_link_libraries(test_working_error PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
add_test(NAME working_error COMMAND test_working_error)

add_test(NAME reduction_certificate
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/../tools/check_reduction.py)

add_executable(test_floatfloat test_floatfloat.cpp)
target_link_libraries(test_floatfloat PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
add_test(NAME floatfloat_vs_mpfr COMMAND test_floatfloat)

add_executable(test_floatfloat_math test_floatfloat_math.cpp)
target_link_libraries(test_floatfloat_math PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
add_test(NAME floatfloat_math COMMAND test_floatfloat_math)

if(LIMBOX_HAS_CUDA)
    configure_file(test_floatfloat.cpp ${CMAKE_CURRENT_BINARY_DIR}/test_floatfloat_gpu.cu COPYONLY)
    add_executable(test_floatfloat_gpu ${CMAKE_CURRENT_BINARY_DIR}/test_floatfloat_gpu.cu)
    target_link_libraries(test_floatfloat_gpu PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
    add_test(NAME floatfloat_gpu COMMAND test_floatfloat_gpu)

    configure_file(test_floatfloat_math.cpp ${CMAKE_CURRENT_BINARY_DIR}/test_floatfloat_math_gpu.cu COPYONLY)
    add_executable(test_floatfloat_math_gpu ${CMAKE_CURRENT_BINARY_DIR}/test_floatfloat_math_gpu.cu)
    target_link_libraries(test_floatfloat_math_gpu PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
    add_test(NAME floatfloat_math_gpu COMMAND test_floatfloat_math_gpu)

    # One translation unit per precision, so that they compile in parallel.
    set(gpu_sources test_gpu.cu)
    foreach(n 1 2 3 4 5 6 7 8 16)
        set(unit ${CMAKE_CURRENT_BINARY_DIR}/gpu_kernels_${n}.cu)
        file(CONFIGURE OUTPUT ${unit} CONTENT "#include \"gpu_kernels.cuh\"\nLIMBOX_TEST_INSTANTIATE(${n})\n")
        list(APPEND gpu_sources ${unit})
    endforeach()
    add_executable(test_gpu ${gpu_sources})
    target_include_directories(test_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(test_gpu PRIVATE limbox::limbox ${MPFR_LIBRARY} ${GMP_LIBRARY})
    add_test(NAME gpu_vs_mpfr COMMAND test_gpu)
endif()

# NVRTC: limbox alone, then with https://github.com/keckj/eigen-nvrtc.
set(LIMBOX_EIGEN_DIR "" CACHE PATH "Root of eigen-nvrtc, to test and build the NVRTC examples")
if(LIMBOX_HAS_CUDA)
    find_package(CUDAToolkit REQUIRED)
    list(GET CUDAToolkit_INCLUDE_DIRS 0 LIMBOX_CUDA_INCLUDE)
    function(limbox_nvrtc_test target name)
        add_executable(${target} ${target}.cpp)
        target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/examples
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
        target_compile_definitions(${target} PRIVATE
            LIMBOX_INCLUDE="${PROJECT_SOURCE_DIR}/include"
            CUDA_INCLUDE="${LIMBOX_CUDA_INCLUDE}" TEST_INCLUDE="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(${target} PRIVATE limbox::limbox CUDA::nvrtc CUDA::cuda_driver)
        set_source_files_properties(${target}.cpp PROPERTIES COMPILE_OPTIONS "-x;c++")
        add_test(NAME ${name} COMMAND ${target})
    endfunction()
    limbox_nvrtc_test(test_nvrtc_standalone nvrtc_standalone)
    if(LIMBOX_EIGEN_DIR)
        limbox_nvrtc_test(test_nvrtc nvrtc_eigen)
        target_include_directories(test_nvrtc PRIVATE ${LIMBOX_EIGEN_DIR})
        target_compile_definitions(test_nvrtc PRIVATE EIGEN_INCLUDE="${LIMBOX_EIGEN_DIR}")
    endif()
endif()
