# Getting started

## Requirements

- A C++17 compiler. For kernels, CUDA; on the host alone, nothing else.
- For the tests, [MPFR](https://www.mpfr.org/) (`libmpfr-dev`).

## Add it to a project

limbox is made of headers only: copying `include/limbox` is enough. With CMake:

```cmake
include(FetchContent)
FetchContent_Declare(limbox
    GIT_REPOSITORY https://github.com/keckj/limbox.git
    GIT_TAG v1.1.0)
FetchContent_MakeAvailable(limbox)
target_link_libraries(app PRIVATE limbox::limbox)
```

`add_subdirectory(limbox)` and, once installed, `find_package(limbox)` work too.

## A first program

```cpp
--8<-- "examples/hello.cu"
```

```sh
nvcc -std=c++17 -arch=native -I limbox/include hello.cu -o hello && ./hello
```

It prints the first 50 digits of the square root of 2, computed on the GPU.

## Build the tests and the examples

```sh
git clone https://github.com/keckj/limbox.git && cd limbox
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure
```

Without CUDA, add `-DLIMBOX_CUDA=OFF`: the host tests and the CPU examples are
still built. The fractal programs also need libpng, the viewer GLFW and GLEW,
and the [Eigen examples](guide/eigen.md) eigen-nvrtc.
