// How long can a trajectory of the Lorenz system be trusted? The same
// integration, a Taylor series method, in several precisions.
//
//   limbox_lorenz [t_max] [out.csv]    (default t_max: 130)
//
// The system is chaotic: an error grows like exp(0.9 t), so every extra bit of
// precision buys a fixed extra time. The truncation error of the series is kept
// below the rounding error, so only the precision differs between the runs.
// SPDX-License-Identifier: MIT
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <limbox/limbox.hpp>

namespace {

struct Point {
    double x, y, z;
};

// Time step 1/64, one sample every 4 steps.
constexpr int steps_per_unit = 64;
constexpr int sample_every = 4;

template <class R>
std::vector<Point> integrate(int order, int t_max) {
    const R sigma(10.0), rho(28.0), beta = R(8.0) / R(3.0), h(1.0 / steps_per_unit);
    std::vector<R> x(order + 1), y(order + 1), z(order + 1), inverse(order + 1);
    for (int k = 1; k <= order; ++k) inverse[k] = R(1.0) / R(static_cast<double>(k));
    R px(1.0), py(1.0), pz(1.0);
    std::vector<Point> out;
    for (int step = 0; step <= t_max * steps_per_unit; ++step) {
        using limbox::to_double;
        if (step % sample_every == 0) out.push_back({to_double(px), to_double(py), to_double(pz)});
        // Taylor coefficients of the solution through the current point.
        x[0] = px;
        y[0] = py;
        z[0] = pz;
        for (int k = 0; k < order; ++k) {
            R xz(0.0), xy(0.0);
            for (int i = 0; i <= k; ++i) {
                xz = xz + x[i] * z[k - i];
                xy = xy + x[i] * y[k - i];
            }
            x[k + 1] = sigma * (y[k] - x[k]) * inverse[k + 1];
            y[k + 1] = (rho * x[k] - y[k] - xz) * inverse[k + 1];
            z[k + 1] = (xy - beta * z[k]) * inverse[k + 1];
        }
        px = x[order];
        py = y[order];
        pz = z[order];
        for (int k = order - 1; k >= 0; --k) {
            px = px * h + x[k];
            py = py * h + y[k];
            pz = pz * h + z[k];
        }
    }
    return out;
}

// First time at which a run is farther than 1 from the reference, or -1.
double lost_at(const std::vector<Point>& run, const std::vector<Point>& reference) {
    for (std::size_t i = 0; i < run.size(); ++i) {
        const double d = std::hypot(run[i].x - reference[i].x, run[i].y - reference[i].y,
                                    run[i].z - reference[i].z);
        if (!(d < 1.0)) return static_cast<double>(i * sample_every) / steps_per_unit;
    }
    return -1.0;
}

}  // namespace

int main(int argc, char** argv) {
    const int t_max = argc > 1 ? std::atoi(argv[1]) : 130;
    const std::string csv = argc > 2 ? argv[2] : "";

    struct Run {
        const char* name;
        std::vector<Point> points;
    };
    // The order of the series follows the precision: about 3 bits per term.
    const std::vector<Run> runs = {
        {"FloatFloat", integrate<limbox::FloatFloat>(22, t_max)},
        {"double", integrate<double>(24, t_max)},
        {"96 bits", integrate<limbox::Float<3>>(38, t_max)},
        {"128 bits", integrate<limbox::Float<4>>(48, t_max)},
        {"192 bits", integrate<limbox::Float<6>>(70, t_max)},
    };
    // The reference is itself checked against a more precise run.
    const std::vector<Point> reference = integrate<limbox::Float<8>>(92, t_max);
    const std::vector<Point> check = integrate<limbox::Float<10>>(112, t_max);
    if (lost_at(reference, check) >= 0) {
        std::fprintf(stderr, "t_max = %d is too long for the 256 bit reference\n", t_max);
        return 1;
    }

    for (const Run& run : runs) {
        const double t = lost_at(run.points, reference);
        if (t < 0) std::printf("%-10s right up to t = %d\n", run.name, t_max);
        else std::printf("%-10s lost at t = %.1f\n", run.name, t);
    }

    if (!csv.empty()) {
        std::FILE* f = std::fopen(csv.c_str(), "w");
        if (!f) return 1;
        std::fprintf(f, "t");
        for (const Run& run : runs) std::fprintf(f, ",%s x,%s y,%s z", run.name, run.name, run.name);
        std::fprintf(f, ",reference x,reference y,reference z\n");
        for (std::size_t i = 0; i < reference.size(); ++i) {
            std::fprintf(f, "%g", static_cast<double>(i * sample_every) / steps_per_unit);
            for (const Run& run : runs) {
                std::fprintf(f, ",%.6f,%.6f,%.6f", run.points[i].x, run.points[i].y, run.points[i].z);
            }
            std::fprintf(f, ",%.6f,%.6f,%.6f\n", reference[i].x, reference[i].y, reference[i].z);
        }
        std::fclose(f);
    }
    return 0;
}
