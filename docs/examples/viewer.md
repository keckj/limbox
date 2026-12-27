# The interactive viewer

`limbox_viewer` draws the fractals with CUDA into an OpenGL texture, without a
round trip through the CPU. It needs GLFW and GLEW.

```sh
./build/examples/limbox_viewer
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

Without a window, `limbox_render` writes PNG files:

```sh
./build/examples/limbox_render --deep 5 --size 1920x1080 --out exp.png
./build/examples/limbox_render --fractal nova --explore 1e-40 --seed 3
```
