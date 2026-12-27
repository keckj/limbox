# Ray marching in 3D

The Mandelbox and the Mandelbulb, sphere traced with **every point of every ray
iterated in multiprecision**, so that the camera can get as close as \(10^{-20}\)
to the surface.

![The Mandelbox](../media/raymarch_box.jpg)

![The Mandelbulb of power 8](../media/raymarch_bulb.jpg)

## Zoom into the Mandelbulb

<video autoplay loop muted playsinline controls poster="../../media/raymarch_bulb.jpg">
<source src="../../media/mandelbulb.mp4" type="video/mp4">
</video>
<figcaption>From the whole bulb down to a distance of 1e-3. At this depth double
precision would be enough.</figcaption>

## Deep into the Mandelbox

![The Mandelbox at 1e-20](../media/raymarch_deep.jpg)

## Where double precision stops

The same view at \(10^{-14}\), `double` on the left and `Float<4>` on the right.
The coordinates of neighbouring points round to the same few numbers, and the
surface turns into blocks.

![double against Float<4> at 1e-14](../media/raymarch_compare.jpg)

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
distance is smaller than a pixel. This is an estimate, not a proof: no interval
arithmetic is involved.

Only one sum needs the full precision. The camera position \(O\) is a
multiprecision number, the displacement \(s \, d\) along a ray is small and
stays in `double`, and the point iterated is \(O + s\,d\):

```cpp
const Point<R> p = {eye.x + R(offset.x), eye.y + R(offset.y), eye.z + R(offset.z)};
```

The point zoomed on is found by marching one ray down to the surface with its
length in `Float<8>`. The segment behind it is empty space, so the camera can
slide along it to any depth.

The deep zoom is on the Mandelbox only. Deep down, the surface of the bulb is
stretched into long smooth streaks that make poor pictures.

## Run it

```sh
./build/examples/limbox_raymarch --object bulb --aim 0,0 --depth 3 --out bulb.png
./build/examples/limbox_raymarch --object bulb --explore 2 --depth 1e-3 --zoom 720 --out 'bulb/%04d.png'
./build/examples/limbox_raymarch --object box --explore 2 --depth 1e-20 --out deep.png
./build/examples/limbox_raymarch --object box --explore 2 --depth 1e-14 --limbs 0 --out double.png
./build/examples/limbox_raymarch --object box --explore 2 --depth 1e-20 --zoom 720 --out 'zoom/%04d.png'
```

`--explore seed` descends step by step towards places where the relief is rough
in every direction. The source is
[`examples/raymarch.cu`](https://github.com/keckj/limbox/blob/main/examples/raymarch.cu).
