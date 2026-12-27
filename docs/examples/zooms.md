# Zoom videos

Each frame is computed pixel by pixel at the precision its depth needs:
`FloatFloat` first, then `double`, 96, 128 and 192 bits.

## Where double precision stops

<video controls loop muted playsinline preload="metadata">
<source src="../../media/zoom_double_vs_limbox.mp4" type="video/mp4">
</video>
<figcaption>exp(z) + c: double precision on the left, limbox on the right.
</figcaption>

## A Julia set of McMullen

<video controls loop muted playsinline preload="metadata">
<source src="../../media/zoom_mcmullen.mp4" type="video/mp4">
</video>
<figcaption>z² - 1 / (16 z²): the holes repeat at every scale, here down to 1e-31.
</figcaption>

## Newton's flower

<video controls loop muted playsinline preload="metadata">
<source src="../../media/zoom_flower.mp4" type="video/mp4">
</video>
<figcaption>Newton's method on z^8 + 15 z^4 - 16.</figcaption>

## Mandelbrot

<video controls loop muted playsinline preload="metadata">
<source src="../../media/zoom_mandelbrot.mp4" type="video/mp4">
</video>
<figcaption>The reference case, the one that perturbation methods handle well.
</figcaption>

## Make your own

```sh
mkdir -p zoom
./build/examples/limbox_render --deep 5 --size 960x540 --zoom 300 --out 'zoom/%04d.png'
ffmpeg -framerate 30 -i zoom/%04d.png -c:v libx264 -pix_fmt yuv420p zoom.mp4
python3 tools/slow_zoom.py zoom.mp4 slow.mp4 --ratio 1.2741
```

At 30 rendered frames per second this zoom crosses three orders of magnitude per
second. `slow_zoom.py` makes it ten times slower by computing the frames in
between; its ratio is that of the spans of two consecutive frames,
(home span / final span)^(1 / (frames - 1)). It
needs FFmpeg, Python and Pillow.
