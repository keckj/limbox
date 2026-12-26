# Complex numbers

`limbox/complex.hpp` provides `limbox::Complex<T>` for `T` equal to `Float<N>`,
`FloatFloat` or `double`, so the same code runs in all three.

```cpp
#include <limbox/complex.hpp>

using limbox::Complex;
using Real = limbox::Float<6>;

__host__ __device__ int escape(const Complex<Real>& c, int max_iter) {
    Complex<Real> z = {Real(0.0), Real(0.0)};
    for (int n = 0; n < max_iter; ++n) {
        z = sqr(z) + c;
        if (limbox::to_double(norm(z)) > 4.0) return n;
    }
    return max_iter;
}
```

Available: `+ - * /`, `sqr`, `norm`, `abs`, `arg`, `conj`, `sqrt`, `exp`,
`log`, `sin`, `cos`. These are compositions of real operations: their parts are
accurate, but not correctly rounded.
