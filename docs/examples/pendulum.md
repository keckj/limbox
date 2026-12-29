# Flip map of a triple pendulum

Each pixel is a pair of initial angles, the last two masses starting at the same
angle. The kernel integrates the motion with RK4, solving the \(3 \times 3\) mass
matrix with `ldlt`, and keeps the time of the first flip. Dark pixels do not flip
within the 30 simulated seconds.

![Flip times in double, flip times in Float<3>, and in pink the pixels where they differ](../media/pendulum.jpg)

The two maps look the same: the time of the first flip, counted in steps of
\(1/128\) s, differs between `double` (left) and `Float<3>` (middle) on 0.02 % of
the pixels only. The right panel shows those pixels in pink, grown by a few
pixels so that they can be seen. Over 30 s this quantity barely depends on the
precision.

## Run it

After the [setup](../guide/eigen.md#build-the-examples):

```sh
cmake --build build --target limbox_pendulum
./build/examples/limbox_pendulum 640 out.png 30
```

At 640 pixels this takes about 100 s on an RTX 5090.
