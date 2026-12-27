# Ray marching in 3D

The Mandelbox and the Mandelbulb, sphere traced with **every point of every ray
iterated in multiprecision**.

The Mandelbulb seen from \(10^{-15}\), in `double` on the left and in `Float<4>`
on the right. In `double`, neighbouring points round to the same coordinates and
the surface turns into blocks.

![double against Float<4> at 1e-15](../media/raymarch_compare.jpg)

## Zoom into the Mandelbulb

<video controls loop muted playsinline preload="metadata" poster="../../media/raymarch_bulb.jpg">
<source src="../../media/mandelbulb.mp4" type="video/mp4">
</video>
<figcaption>From the whole bulb down to a distance of 1e-18, at the precision each
depth needs.</figcaption>

![The Mandelbulb of power 8](../media/raymarch_bulb.jpg)

## The Mandelbox

![The Mandelbox](../media/raymarch_box.jpg)

At \(10^{-20}\):

![The Mandelbox at 1e-20](../media/raymarch_deep.jpg)

## The two objects

The Mandelbox folds the point into a box, then into a sphere, scales and
translates it:

\[ z_{n+1} = -\tfrac32 \, S\big(B(z_n)\big) + c, \qquad
B(x) = \begin{cases} 2 - x & x > 1 \\ -2 - x & x < -1 \\ x & \text{otherwise} \end{cases},
\qquad S(z) = \frac{z}{\min\big(1, \max(\lVert z \rVert^2, \tfrac14)\big)} \]

Only additions, products and comparisons, and one division.

The Mandelbulb raises a point to the power 8 in spherical coordinates. With
\(\rho = \sqrt{x^2 + y^2}\), the complex number \((\rho + i z)^8\) holds the new
latitude and \((x + i y)^8 / \rho^8\) the new longitude, so it needs no
trigonometry: six complex squarings, one square root and one division.

## Marching

A ray advances by the distance estimate \(\lVert z_n \rVert / |z_n'|\) (for the
bulb, \(\tfrac12 \lVert z_n \rVert \ln \lVert z_n \rVert / |z_n'|\)) until that
distance is smaller than a pixel.

Only one sum needs the full precision. The camera position \(O\) is a
multiprecision number, the displacement \(s \, d\) along a ray is small and
stays in `double`, and the point iterated is \(O + s\,d\):

```cpp
const Point<R> p = {eye.x + R(offset.x), eye.y + R(offset.y), eye.z + R(offset.z)};
```

The point zoomed on is found by marching one ray down to the surface with its
length in `Float<8>`. The segment behind it is empty space, so the camera can
slide along it to any depth.

## Where to zoom on the bulb

On the equator \(z = 0\), the Mandelbulb is the set of \(w \mapsto w^8 + c\) in
the complex plane, and the map is conformal there: relief stays round at every
scale instead of being stretched into filaments. `--point k,p,re,im` solves, by
Newton's method in `Float<8>`, for the point near \(c = \text{re} + i\,\text{im}\)
whose orbit is preperiodic,

\[ f_c^{k+p}(0) = f_c^{k}(0), \qquad f_c(w) = w^8 + c . \]

Such a Misiurewicz point lies on the boundary, and the set around it looks the
same at every scale: there is always something to see.

## Run it

```sh
cmake --build build --target limbox_raymarch
point=2,1,0.924902542170786,0.266459832113029

./build/examples/limbox_raymarch --object bulb --point $point --from 0.3,0.2,1 \
    --depth 1e-15 --out bulb.png
./build/examples/limbox_raymarch --object bulb --point $point --from 0.3,0.2,1 \
    --depth 1e-15 --limbs 0 --out double.png
mkdir -p bulb
./build/examples/limbox_raymarch --object bulb --point $point --from 0.3,0.2,1 \
    --depth 1e-18 --zoom 1440 --size 960x540 --out 'bulb/%04d.png'
./build/examples/limbox_raymarch --object box --explore 2 --depth 1e-20 --out box.png
```

`--explore seed` descends step by step towards places where the relief is rough
in every direction. The source is
[`examples/raymarch.cu`](https://github.com/keckj/limbox/blob/main/examples/raymarch.cu).
