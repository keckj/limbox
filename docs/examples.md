# Examples

All of them are in [`examples/`](https://github.com/keckj/limbox/tree/main/examples).
To build them, see [Building and testing](development.md).

## Fractals

Every pixel is iterated at full precision, with formulas that do not lend
themselves to perturbation theory.

<div class="grid cards" markdown>

-   [![The Mandelbulb, ray marched](media/thumb/raymarch.jpg){ .no-zoom }](examples/raymarch.md)

    **[Ray marching in 3D](examples/raymarch.md)**

    The Mandelbulb down to 1e-18, the Mandelbox down to 1e-20.

-   [![A tetration fractal at 1e-31](media/thumb/deep_tetration.jpg){ .no-zoom }](examples/fractals.md)

    **[Gallery of fractals](examples/fractals.md)**

    Divisions, exponentials, folds and jumps, far beyond double precision.

-   [![A frame of a zoom into a Julia set](media/thumb/deep_mcmullen.jpg){ .no-zoom }](examples/zooms.md)

    **[Zoom videos](examples/zooms.md)**

    From the whole plane down 31 orders of magnitude.

-   [![Newton's method on a polynomial of degree 8](media/thumb/home_flower.jpg){ .no-zoom }](examples/viewer.md)

    **[Rendering and viewing](examples/viewer.md)**

    PNG files, or CUDA and OpenGL interactively.

</div>

## Numerical computations

CPU programs, no dependency besides limbox.

<div class="grid cards" markdown>

-   **[Cancellation and ill-conditioning](examples/pitfalls.md)**

    Rump, Muller and Hilbert at increasing precisions.

-   [![x(t) of the Lorenz system in five precisions](media/thumb/lorenz.jpg){ .no-zoom }](examples/lorenz.md)

    **[Lorenz trajectories](examples/lorenz.md)**

    How long can a chaotic trajectory be followed?

</div>

## Linear algebra with Eigen

Eigen's solvers on the GPU, compiled at run time, with `double` and limbox
scalars side by side. See the [setup](guide/eigen.md#build-the-examples).

<div class="grid cards" markdown>

-   [![Pseudospectrum of a non normal matrix](media/thumb/pseudospectrum.jpg){ .no-zoom }](examples/pseudospectra.md)

    **[Pseudospectra](examples/pseudospectra.md)**

    Singular values down to 1e-41, where doubles cannot resolve below 1e-18.

-   [![Roots of the Wilkinson polynomial](media/thumb/wilkinson.jpg){ .no-zoom }](examples/wilkinson.md)

    **[Wilkinson's polynomial](examples/wilkinson.md)**

    The roots that double invents.

-   [![A border between Newton basins at width 6e-20](media/thumb/newton.jpg){ .no-zoom }](examples/newton.md)

    **[Newton on your equations](examples/newton.md)**

    Typed at run time, differentiated and compiled for you.

-   [![Smallest Lyapunov exponent over two parameters](media/thumb/lyapunov.jpg){ .no-zoom }](examples/lyapunov.md)

    **[Lyapunov exponents](examples/lyapunov.md)**

    The plain product of Jacobians.

-   [![Flip map of a triple pendulum](media/thumb/pendulum.jpg){ .no-zoom }](examples/pendulum.md)

    **[Triple pendulum](examples/pendulum.md)**

    A chaotic flip map.

</div>
