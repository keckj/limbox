# Examples

All of them are in [`examples/`](https://github.com/keckj/limbox/tree/main/examples).

## Fractals

Every pixel is iterated at full precision, with formulas that do not lend
themselves to perturbation theory.

<div class="grid cards" markdown>

-   [![A tetration fractal at 1e-31](media/thumb/deep_tetration.jpg){ .no-zoom }](examples/fractals.md)

    **[Gallery of fractals](examples/fractals.md)**

    Twelve formulas with divisions, exponentials, folds and jumps, far beyond double precision.

-   [![A frame of a zoom into a Julia set](media/thumb/deep_mcmullen.jpg){ .no-zoom }](examples/zooms.md)

    **[Zoom videos](examples/zooms.md)**

    From the whole plane down to 31 orders of magnitude, and what double precision shows on the way.

-   [![Newton's method on a polynomial of degree 8](media/thumb/home_flower.jpg){ .no-zoom }](examples/viewer.md)

    **[Interactive viewer](examples/viewer.md)**

    CUDA and OpenGL: zoom with the wheel, switch precision with a key.

-   [![The Mandelbulb, ray marched](media/thumb/raymarch.jpg){ .no-zoom }](examples/raymarch.md)

    **[Ray marching in 3D](examples/raymarch.md)**

    Mandelbox and Mandelbulb, down to 1e-20 of their surface.

</div>

## When double is not enough

Plain CPU programs, no dependency besides limbox.

<div class="grid cards" markdown>

-   [![Basins of Newton's method](media/thumb/home_newton.jpg){ .no-zoom }](examples/pitfalls.md)

    **[When double is completely wrong](examples/pitfalls.md)**

    Three classic computations where all the digits are false.

-   [![x(t) of the Lorenz system in five precisions](media/thumb/lorenz.jpg){ .no-zoom }](examples/lorenz.md)

    **[Trusting a chaotic trajectory](examples/lorenz.md)**

    How many bits does it take to follow the Lorenz system up to a given time?

</div>

## Eigen, compiled at run time

Eigen's solvers on the GPU, with `double` and limbox scalars side by side,
through NVRTC. See the [guide](guide/eigen.md) for the setup.

<div class="grid cards" markdown>

-   [![Pseudospectrum of a non normal matrix](media/thumb/pseudospectrum.jpg){ .no-zoom }](examples/pseudospectra.md)

    **[Pseudospectra](examples/pseudospectra.md)**

    Level lines that go down to 1e-40, where doubles stop at 1e-18.

-   [![Roots of the Wilkinson polynomial computed in double](media/thumb/wilkinson.jpg){ .no-zoom }](examples/eigen.md#wilkinsons-polynomial)

    **[Wilkinson's polynomial](examples/eigen.md#wilkinsons-polynomial)**

    Thousands of perturbed polynomials, and the roots that double invents.

-   [![A border between Newton basins at width 6e-20](media/thumb/newton.jpg){ .no-zoom }](examples/eigen.md#newton-on-your-own-equations)

    **[Newton on your equations](examples/eigen.md#newton-on-your-own-equations)**

    Type two equations: they are differentiated and compiled for you.

-   [![Smallest Lyapunov exponent over two parameters](media/thumb/lyapunov.jpg){ .no-zoom }](examples/eigen.md#lyapunov-exponents)

    **[Lyapunov exponents](examples/eigen.md#lyapunov-exponents)**

    The plain product of Jacobians, which double cannot hold.

-   [![Flip map of a triple pendulum](media/thumb/pendulum.jpg){ .no-zoom }](examples/eigen.md#the-flip-map-of-a-triple-pendulum)

    **[Triple pendulum](examples/eigen.md#the-flip-map-of-a-triple-pendulum)**

    A flip map. Here more bits change almost nothing.

</div>
