# Complex numbers

`limbox::Complex<T>` works with `T` equal to `Float<N>`, `FloatFloat` or
`double`, so the same code runs in all three.

```cpp
#include <limbox/limbox.hpp>

using limbox::Complex;
using Real = limbox::Float<6>;

LIMBOX_HD int escape(const Complex<Real>& c, int max_iter) {
    Complex<Real> z = {Real(0.0), Real(0.0)};
    for (int n = 0; n < max_iter; ++n) {
        z = sqr(z) + c;
        if (limbox::to_double(norm(z)) > 4.0) return n;
    }
    return max_iter;
}
```

`Complex<T>` is a plain pair `{re, im}`, with `+ - * /`, `sqr`, `norm` (the
squared modulus), `abs`, `arg`, `conj`, `sqrt`, `exp`, `log`, `sin` and `cos`.
These combine real operations: their parts are accurate, not correctly rounded.
