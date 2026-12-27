# Building and testing

```sh
cmake -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure --no-tests=error
```

| Part | Needs |
|:-----|:------|
| library | a C++17 compiler; CUDA for kernels |
| tests | CMake, MPFR and GMP (`libmpfr-dev`), Python 3 |
| GPU tests and examples | CUDA toolkit, CMake 3.24 |
| fractal and ray marching examples | libpng |
| viewer | OpenGL, GLFW, GLEW |
| Eigen examples | NVRTC, [eigen-nvrtc](https://github.com/keckj/eigen-nvrtc), libpng |

`-DLIMBOX_CUDA=OFF` builds the host tests and CPU examples only. Without libpng,
all the examples that write images are disabled.

## This site

```sh
pip install "mkdocs-material>=9.6,<10" "mkdocs-glightbox>=0.4" "pymdown-extensions<12"
gh release download media --dir docs/media --pattern '*.mp4'
mkdocs serve
```

The videos are not in git: they are attached to the release `media`. The charts
are drawn by `tools/plot_docs.py` from the CSV files in `docs/data`.
