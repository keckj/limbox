# Rendering and viewing

The renderer iterates every pixel directly on the GPU, at a precision chosen from
the spacing of the pixels and the size of the coordinates, with 20 guard bits.

## PNG files

```sh
cmake --build build --target limbox_render
```

The same region in double precision, then at 192 bits:

```sh
./build/examples/limbox_render --deep 5 --size 960x540 --limbs 0 --out double.png
./build/examples/limbox_render --deep 5 --size 960x540 --limbs 6 --out limbox.png
```

![Double precision and 192 bits](../double_vs_limbox.jpg)

The region is \(3.5 \times 10^{-31}\) wide: in `double`, adding the offset of a
pixel to the centre loses the offset.

`--limbs 0` is `double`, `--limbs 2` is `FloatFloat` (not `Float<2>`), and 3, 4,
6, 8, 12 and 16 are the `Float<N>` of that size.

To find a new view, `--explore` zooms towards detail, prints its coordinates and,
with `--out`, draws it:

```sh
./build/examples/limbox_render --fractal nova --explore 1e-40 --seed 3 --out nova.png
```

## Interactive viewer

`limbox_viewer` draws with CUDA into an OpenGL texture, without a round trip
through the CPU. It needs OpenGL, GLFW and GLEW.

```sh
cmake --build build --target limbox_viewer
./build/examples/limbox_viewer --deep 5
```

| Input | Action |
|:------|:-------|
| mouse wheel | zoom at the cursor |
| left drag | move |
| `1` to `9`, `0`, `J`, `B` | choose the fractal |
| `V` | next deep view |
| `D` | force double precision, to compare when zoomed in |
| `[` `]` `A` | force fewer or more limbs, back to automatic |
| `+` `-` | more or fewer iterations |
| `P`, `S` | print the view, save a screenshot |
| `R`, `H`, `Esc` | reset, help, quit |

The computation is cut into short kernel launches, so the display stays
responsive when the same GPU drives the screen.
