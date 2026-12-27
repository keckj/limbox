# Flip map of a triple pendulum

Each pixel is a pair of initial angles, the last two masses starting at the same
angle. The kernel integrates the motion with RK4, solving the \(3 \times 3\) mass
matrix with `ldlt`, and keeps the time of the first flip. Dark pixels do not flip
within the 30 simulated seconds.

![Flip times, double on the left and Float<3> on the right](../media/pendulum.jpg)

Between `double` and `Float<3>`, the time of the first flip, counted in steps of
\(1/128\) s, differs on 0.02 % of the pixels: chaotic as the system is, this
quantity barely depends on the precision over 30 s.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_pendulum
./build/examples/limbox_pendulum 640 out.png 30
```

At 640 pixels this takes about 100 s on an RTX 5090.
