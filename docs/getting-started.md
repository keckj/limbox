# Getting started

limbox is a C++17 header-only library. It needs neither MPFR nor CMake.

## Download

```sh
git clone https://github.com/keckj/limbox.git
cd limbox
```

This is the `main` branch, which these pages describe. For the last release, add
`--branch v1.1.0`: it has no Eigen or NVRTC support and fewer examples.

The commands below run from the root of the repository.

## First CUDA program

You need an NVIDIA GPU and a CUDA toolkit with `nvcc`.

```sh
nvcc -std=c++17 -arch=native -Iinclude examples/hello.cu -o hello
./hello
```

It computes \(\sqrt{2}\) on the GPU with 192 significant bits:

```text
1.4142135623730950488016887242096980785696718753769e0
```

The whole program:

```cpp
--8<-- "examples/hello.cu"
```

`Float<6>` stores six limbs of 32 bits. The kernel writes its result to device
memory, the host copies it back and converts it to decimal. On a machine without
the target GPU, replace `-arch=native` with its architecture, such as
`-arch=sm_90`.

## First CPU program

Save this as `hello.cpp`:

```cpp
#include <iostream>

#include <limbox/io.hpp>
#include <limbox/limbox.hpp>

int main() {
    using Real = limbox::Float<6>;
    std::cout << limbox::to_string(limbox::sqrt(Real(2)), 50) << '\n';
}
```

```sh
c++ -O2 -std=c++17 -Iinclude hello.cpp -o hello_cpu
./hello_cpu
```

It prints the same 50 digits.

## In a CMake project

With a source file `main.cu`:

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_app LANGUAGES CXX CUDA)
set(CMAKE_CUDA_STANDARD 17)

include(FetchContent)
FetchContent_Declare(limbox
    GIT_REPOSITORY https://github.com/keckj/limbox.git
    GIT_TAG main)  # or v1.1.0
FetchContent_MakeAvailable(limbox)

add_executable(my_app main.cu)
target_link_libraries(my_app PRIVATE limbox::limbox)
```

```sh
cmake -S . -B build
cmake --build build
```

## Install the headers

```sh
cmake -S . -B build-install -DLIMBOX_CUDA=OFF -DLIMBOX_BUILD_TESTS=OFF \
    -DLIMBOX_BUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX="$HOME/.local"
cmake --install build-install
```

An installed copy provides a CMake package:

```cmake
find_package(limbox CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE limbox::limbox)
```

## Next steps

- [Choose the precision of a calculation](guide/numbers.md)
- [Write a CUDA kernel](guide/gpu.md)
- [Run the examples](examples.md)
