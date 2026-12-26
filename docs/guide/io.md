# Decimal input and output

`limbox/io.hpp` converts to and from decimal strings, on the host only.

```cpp
#include <limbox/io.hpp>

auto x = limbox::from_string<4>("3.14159265358979323846264338327950288");
std::string all = limbox::to_string(x);       // enough digits for the precision
std::string some = limbox::to_string(x, 20);  // 20 significant digits

limbox::FloatFloat f = limbox::floatfloat_from_string("0.1");
```

The conversions are faithful: the error is below one unit in the last place.
