// Deep zooms on the surface of the Mandelbox and of the Mandelbulb, by sphere
// tracing with every point of every ray iterated in multiprecision.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include <limbox/limbox.hpp>

#include "png.hpp"

#define CHECK(call)                                                                   \
    do {                                                                              \
        const cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__,                   \
                         cudaGetErrorString(err_));                                   \
            std::exit(2);                                                             \
        }                                                                             \
    } while (0)

namespace {

using Fine = limbox::Float<8>;  // the point the camera looks at

enum Object : int { Box, Bulb };

struct Vec {
    double x, y, z;
};
LIMBOX_HD Vec operator+(Vec a, Vec b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
LIMBOX_HD Vec operator*(double s, Vec a) { return {s * a.x, s * a.y, s * a.z}; }
LIMBOX_HD double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
LIMBOX_HD Vec normalize(Vec a) { return (1.0 / ::sqrt(dot(a, a))) * a; }
LIMBOX_HD Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <class R>
struct Point {
    R x, y, z;
};

LIMBOX_HD double value(double x) { return x; }
template <int N>
LIMBOX_HD double value(const limbox::Float<N>& x) { return limbox::to_double(x); }

template <class R>
struct From {
    static LIMBOX_HD R fine(const Fine& x) { return R(x); }
};
template <>
struct From<double> {
    static LIMBOX_HD double fine(const Fine& x) { return limbox::to_double(x); }
};

struct Sample {
    double distance;  // estimated distance to the surface
    double trap;      // closest approach of the orbit to the origin, for the colour
};

// Mandelbox of scale -1.5: box fold, sphere fold, scale, translate.
template <class R>
LIMBOX_HD Sample mandelbox(const Point<R>& c, int iterations) {
    Point<R> z = c;
    double dr = 1.0, r2 = 0.0, trap = 1e30;
    const auto fold = [](R& v) {
        if (value(v) > 1.0) v = R(2.0) - v;
        else if (value(v) < -1.0) v = R(-2.0) - v;
    };
    for (int i = 0; i < iterations; ++i) {
        fold(z.x);
        fold(z.y);
        fold(z.z);
        const R q = z.x * z.x + z.y * z.y + z.z * z.z;
        const double qd = value(q);
        if (qd < 1.0) {
            const R k = qd < 0.25 ? R(4.0) : R(1.0) / q;
            z.x = z.x * k;
            z.y = z.y * k;
            z.z = z.z * k;
            dr *= qd < 0.25 ? 4.0 : 1.0 / qd;
        }
        z.x = R(-1.5) * z.x + c.x;
        z.y = R(-1.5) * z.y + c.y;
        z.z = R(-1.5) * z.z + c.z;
        dr = 1.5 * dr + 1.0;
        const double x = value(z.x), y = value(z.y), w = value(z.z);
        r2 = x * x + y * y + w * w;
        trap = ::fmin(trap, r2);
        if (r2 > 1e4) break;
    }
    return {::sqrt(r2) / dr, trap};
}

// (a + i b)^8 by three squarings.
template <class R>
LIMBOX_HD void power8(R& a, R& b) {
    for (int k = 0; k < 3; ++k) {
        const R re = a * a - b * b;
        const R ab = a * b;
        a = re;
        b = ab + ab;
    }
}

// Mandelbulb of power 8. With rho = |(x, y)|, (rho + i z)^8 holds the new
// latitude and (x + i y)^8 / rho^8 the new longitude: no trigonometry.
template <class R>
LIMBOX_HD Sample mandelbulb(const Point<R>& c, int iterations) {
    using ::sqrt;
    Point<R> z = c;
    double dr = 1.0, trap = 1e30;
    double r = ::sqrt(value(c.x) * value(c.x) + value(c.y) * value(c.y) + value(c.z) * value(c.z));
    for (int i = 0; i < iterations && r < 4.0; ++i) {
        const double r3 = r * r * r;
        dr = 8.0 * r3 * r3 * r * dr + 1.0;
        const R rho2 = z.x * z.x + z.y * z.y;
        R lat_re = sqrt(rho2), lat_im = z.z;
        power8(lat_re, lat_im);
        R lon_re = z.x, lon_im = z.y;
        power8(lon_re, lon_im);
        if (value(rho2) > 0.0) {
            const R rho4 = rho2 * rho2;
            const R scale = lat_re / (rho4 * rho4);
            z.x = scale * lon_re + c.x;
            z.y = scale * lon_im + c.y;
        } else {
            z.x = c.x;
            z.y = c.y;
        }
        z.z = lat_im + c.z;
        const double x = value(z.x), y = value(z.y), w = value(z.z);
        r = ::sqrt(x * x + y * y + w * w);
        trap = ::fmin(trap, r * r);
    }
    if (r < 4.0) return {0.0, trap};  // never escaped: inside
    return {0.5 * ::log(r) * r / dr, trap};
}

struct Job {
    Object object;
    Point<Fine> eye;
    Vec forward, right, up;
    double distance;  // from the eye to the point looked at
    double pixel;     // angle subtended by one pixel
    int width, height;
    int iterations;
    int first, count;  // pixels of this launch
    int chunk;         // march steps of this launch
};

struct Ray {
    double s;  // distance travelled
    int steps;
    bool done;
    bool hit;
};

constexpr int max_steps = 1200;

template <class R>
LIMBOX_HD Sample estimate(const Job& job, const Point<R>& eye, const Vec& offset) {
    const Point<R> p = {eye.x + R(offset.x), eye.y + R(offset.y), eye.z + R(offset.z)};
    return job.object == Box ? mandelbox(p, job.iterations) : mandelbulb(p, job.iterations);
}

LIMBOX_HD std::uint32_t pack(Vec c) {
    const auto byte = [](double v) {
        return static_cast<std::uint32_t>(255.0 * ::pow(::fmin(::fmax(v, 0.0), 1.0), 1.0 / 2.2) + 0.5);
    };
    return byte(c.x) | (byte(c.y) << 8) | (byte(c.z) << 16) | 0xff000000u;
}

// The displacement from the eye is small and only needs double: the sum with
// the eye is the one operation where the zoom depth shows up.
template <class R>
__global__ void march_kernel(const Job job, Ray* rays, std::uint32_t* image) {
    const int index = job.first + blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= job.first + job.count) return;
    Ray ray = rays[index];
    if (ray.done) return;

    const int px = index % job.width, py = index / job.width;
    const Vec dir = normalize(job.forward +
                              ((px + 0.5 - 0.5 * job.width) * job.pixel) * job.right +
                              ((0.5 * job.height - py - 0.5) * job.pixel) * job.up);
    const Point<R> eye = {From<R>::fine(job.eye.x), From<R>::fine(job.eye.y),
                          From<R>::fine(job.eye.z)};
    const double relax = job.object == Box ? 0.8 : 0.7;
    const double far = 4.0 * job.distance;

    bool hit = false;
    double trap = 0.0;
    for (int k = 0; k < job.chunk; ++k) {
        const Sample sample = estimate(job, eye, ray.s * dir);
        if (sample.distance < 0.5 * job.pixel * ray.s) {
            hit = true;
            trap = sample.trap;
            break;
        }
        ray.s += relax * sample.distance;
        if (++ray.steps >= max_steps || ray.s > far) {
            ray.done = true;
            break;
        }
    }

    const Vec sky = {0.012, 0.016, 0.03};
    if (ray.done) image[index] = pack(sky);
    if (hit) {
        // Normal from four estimates around the hit point.
        const double e = 0.7 * job.pixel * ray.s;
        const Vec corners[4] = {{1, -1, -1}, {-1, -1, 1}, {-1, 1, -1}, {1, 1, 1}};
        Vec g = {0, 0, 0};
        for (const Vec& corner : corners) {
            g = g + estimate(job, eye, ray.s * dir + e * corner).distance * corner;
        }
        const Vec n = dot(g, g) > 0.0 ? normalize(g) : (-1.0) * dir;
        const Vec light = normalize((-0.6) * job.forward + 0.7 * job.up + (-0.5) * job.right);
        const double diffuse = ::fmax(dot(n, light), 0.0);
        const double rim = ::pow(1.0 - ::fmax(dot(n, (-1.0) * dir), 0.0), 3.0);
        // Crevices take many steps to reach: cheap ambient occlusion.
        const double occlusion = ::exp(-ray.steps / 160.0);
        // Two close tones, so that the colour stays put during a zoom.
        const double t = ::fmin(::fmax(0.5 * trap, 0.0), 1.0);
        const Vec base = (1.0 - t) * Vec{0.75, 0.42, 0.22} + t * Vec{0.78, 0.74, 0.66};
        Vec color = ((0.12 + 1.15 * diffuse) * (0.25 + 0.75 * occlusion)) * base;
        color = color + (0.25 * rim * occlusion) * Vec{0.4, 0.6, 1.0};
        const double fog = ::fmin(::fmax(ray.s / job.distance - 1.0, 0.0) / 3.0, 1.0);
        image[index] = pack((1.0 - fog) * color + fog * sky);
        ray.done = true;
        ray.hit = true;
    }
    rays[index] = ray;
}

__global__ void count_kernel(const Ray* rays, int n, int* left) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !rays[i].done) atomicAdd(left, 1);
}

// Distance travelled by one ray until it is within eps of the surface. Unlike
// the rays of a picture, it needs full precision: its end is the point zoomed on.
__global__ void probe_kernel(Object object, Point<Fine> eye, Point<Fine> dir, double eps,
                             int iterations, int chunk, Fine* s, int* state) {
    for (int k = 0; k < chunk && *state == 0; ++k) {
        const Point<Fine> p = {eye.x + *s * dir.x, eye.y + *s * dir.y, eye.z + *s * dir.z};
        const Sample sample = object == Box ? mandelbox(p, iterations) : mandelbulb(p, iterations);
        if (sample.distance < eps) {
            *state = 1;
            break;
        }
        *s = *s + Fine((object == Box ? 0.8 : 0.7) * sample.distance);
        if (value(*s) > 40.0) *state = 2;
    }
}

int iterations_for(Object object, double resolution) {
    const double rate = object == Box ? 1.5 : 4.0;
    return 12 + static_cast<int>(::log(::fmax(1.0 / resolution, 1.0)) / ::log(rate));
}

struct Scene {
    Object object = Box;
    Vec from = {0.45, 0.35, 1.0};  // direction of the eye seen from the target
    double aim_x = 0.12, aim_y = 0.07;
    Point<Fine> target{};
    Vec forward{}, right{}, up{};
};

void look(Scene& scene, const Vec& dir) {
    scene.forward = dir;
    scene.right = normalize(cross(dir, Vec{0, 1, 0}));
    scene.up = cross(scene.right, dir);
}

// Marches one ray down to within eps of the surface. The segment behind the hit
// point is empty space, so the eye can then slide along it to any depth.
bool trace(Scene& scene, const Point<Fine>& eye, const Vec& dir, double eps) {
    const int iterations = iterations_for(scene.object, eps);
    Fine* s = nullptr;
    int* state = nullptr;
    CHECK(cudaMallocManaged(&s, sizeof(Fine)));
    CHECK(cudaMallocManaged(&state, sizeof(int)));
    *s = Fine(0.0);
    *state = 0;
    const Point<Fine> line = {Fine(dir.x), Fine(dir.y), Fine(dir.z)};
    for (int launch = 0; launch < 4000 && *state == 0; ++launch) {
        probe_kernel<<<1, 1>>>(scene.object, eye, line, eps, iterations, 20, s, state);
        CHECK(cudaDeviceSynchronize());
    }
    const bool found = *state == 1;
    if (found) {
        scene.target = {eye.x + *s * line.x, eye.y + *s * line.y, eye.z + *s * line.z};
        look(scene, dir);
    }
    CHECK(cudaFree(s));
    CHECK(cudaFree(state));
    return found;
}

// The ray from far away that gives the starting point of every zoom.
bool locate(Scene& scene, double eps) {
    const Vec from = normalize(scene.from);
    look(scene, (-1.0) * from);
    const double start = scene.object == Box ? 12.0 : 4.0;
    const Point<Fine> eye = {Fine(start * from.x), Fine(start * from.y), Fine(start * from.z)};
    const Vec dir = normalize(scene.forward + scene.aim_x * scene.right + scene.aim_y * scene.up);
    return trace(scene, eye, dir, eps);
}

// Newton iteration for a point c of the equator plane whose orbit under
// z^8 + c becomes periodic after k steps, with period p. The bulb is stretched
// equally in all directions there, and looks alike at every scale around c.
bool preperiodic(Scene& scene, int k, int p, double re, double im) {
    using C = limbox::Complex<Fine>;
    C c{Fine(re), Fine(im)};
    for (int step = 0; step < 40; ++step) {
        C z{Fine(0.0), Fine(0.0)}, d = z, zk = z, dk = z;
        for (int i = 1; i <= k + p; ++i) {
            const C z2 = z * z, z4 = z2 * z2, z7 = z4 * z2 * z;
            d = C{Fine(8.0), Fine(0.0)} * z7 * d + C{Fine(1.0), Fine(0.0)};
            z = z7 * z + c;
            if (i == k) {
                zk = z;
                dk = d;
            }
        }
        c = c - (z - zk) / (d - dk);
    }
    scene.target = {c.re, c.im, Fine(0.0)};
    look(scene, (-1.0) * normalize(scene.from));
    return std::isfinite(limbox::to_double(c.re));
}

constexpr double field = 0.9;  // width of the screen at unit distance

std::vector<std::uint32_t> render(const Scene& scene, double distance, int limbs, int width,
                                  int height, int ss, std::vector<Ray>* hits = nullptr) {
    Job job;
    job.object = scene.object;
    job.width = width * ss;
    job.height = height * ss;
    job.distance = distance;
    job.pixel = field / job.width;
    job.forward = scene.forward;
    job.right = scene.right;
    job.up = scene.up;
    job.iterations = iterations_for(scene.object, distance * job.pixel);
    job.eye = {scene.target.x - Fine(distance * scene.forward.x),
               scene.target.y - Fine(distance * scene.forward.y),
               scene.target.z - Fine(distance * scene.forward.z)};

    const int n = job.width * job.height;
    Ray* rays = nullptr;
    std::uint32_t* device = nullptr;
    int* left = nullptr;
    CHECK(cudaMalloc(&rays, sizeof(Ray) * n));
    CHECK(cudaMalloc(&device, sizeof(std::uint32_t) * n));
    CHECK(cudaMalloc(&left, sizeof(int)));
    CHECK(cudaMemset(rays, 0, sizeof(Ray) * n));

    // Short launches, so that a GPU driving a display stays responsive.
    constexpr int batch = 1 << 16;
    job.chunk = 1;
    for (int remaining = n; remaining > 0;) {
        double slowest = 0;
        for (job.first = 0; job.first < n; job.first += batch) {
            job.count = std::min(batch, n - job.first);
            const auto begin = std::chrono::steady_clock::now();
            const int blocks = (job.count + 127) / 128;
            switch (limbs) {
                case 0: march_kernel<double><<<blocks, 128>>>(job, rays, device); break;
                case 4: march_kernel<limbox::Float<4>><<<blocks, 128>>>(job, rays, device); break;
                default: march_kernel<limbox::Float<6>><<<blocks, 128>>>(job, rays, device); break;
            }
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
            slowest = std::max(slowest, std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - begin)
                                            .count());
        }
        if (slowest < 30.0) job.chunk = std::min(64, job.chunk * 2);
        else if (slowest > 120.0) job.chunk = std::max(1, job.chunk / 2);
        CHECK(cudaMemset(left, 0, sizeof(int)));
        count_kernel<<<(n + 255) / 256, 256>>>(rays, n, left);
        CHECK(cudaMemcpy(&remaining, left, sizeof(int), cudaMemcpyDeviceToHost));
    }

    std::vector<std::uint32_t> large(n);
    CHECK(cudaMemcpy(large.data(), device, sizeof(std::uint32_t) * n, cudaMemcpyDeviceToHost));
    if (hits) {
        hits->resize(n);
        CHECK(cudaMemcpy(hits->data(), rays, sizeof(Ray) * n, cudaMemcpyDeviceToHost));
    }
    CHECK(cudaFree(rays));
    CHECK(cudaFree(device));
    CHECK(cudaFree(left));

    std::vector<std::uint32_t> small(static_cast<std::size_t>(width) * height);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            std::uint32_t sum[3] = {0, 0, 0};
            for (int j = 0; j < ss; ++j) {
                for (int i = 0; i < ss; ++i) {
                    const std::uint32_t c = large[(y * ss + j) * job.width + x * ss + i];
                    for (int k = 0; k < 3; ++k) sum[k] += (c >> (8 * k)) & 0xff;
                }
            }
            std::uint32_t c = 0xff000000u;
            for (int k = 0; k < 3; ++k) c |= (sum[k] / (ss * ss)) << (8 * k);
            small[y * width + x] = c;
        }
    }
    return small;
}

// Zooms step by step towards places where the relief is rough in every
// direction, at every scale.
void explore(Scene& scene, double depth, unsigned seed) {
    constexpr int w = 160, h = 90, radius = 10;
    std::mt19937 rng(seed);
    for (double d = scene.object == Box ? 1.0 : 0.3; d > depth; d /= 4.0) {
        std::vector<Ray> rays;
        render(scene, d, 4, w, h, 1, &rays);
        // Bends of the relief along the four directions of the pixel grid.
        const int step[4] = {1, w, w + 1, w - 1};
        std::vector<int> bend(4 * w * h, 0);
        for (int y = 1; y + 1 < h; ++y) {
            for (int x = 1; x + 1 < w; ++x) {
                const int i = y * w + x;
                for (int k = 0; k < 4; ++k) {
                    const Ray &a = rays[i - step[k]], &b = rays[i], &c = rays[i + step[k]];
                    bend[4 * i + k] = a.hit != b.hit || b.hit != c.hit ||
                                      (b.hit && std::fabs(a.s - 2 * b.s + c.s) > 0.004 * d);
                }
            }
        }
        std::vector<std::pair<int, int>> candidates;
        for (int y = h / 4; y < h - h / 4; ++y) {
            for (int x = w / 4; x < w - w / 4; ++x) {
                if (!rays[y * w + x].hit) continue;
                int sum[4] = {0, 0, 0, 0};
                for (int dy = -radius; dy <= radius; ++dy) {
                    for (int dx = -radius; dx <= radius; ++dx) {
                        for (int k = 0; k < 4; ++k) sum[k] += bend[4 * ((y + dy) * w + x + dx) + k];
                    }
                }
                candidates.push_back({*std::min_element(sum, sum + 4), y * w + x});
            }
        }
        if (candidates.empty()) break;
        const std::size_t keep = std::max<std::size_t>(1, candidates.size() / 50);
        std::partial_sort(candidates.begin(), candidates.begin() + keep, candidates.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        const int chosen = candidates[rng() % keep].second;
        const double pixel = field / w;
        const Vec dir = normalize(scene.forward + ((chosen % w + 0.5 - 0.5 * w) * pixel) * scene.right +
                                  ((0.5 * h - chosen / w - 0.5) * pixel) * scene.up);
        const Point<Fine> eye = {scene.target.x - Fine(d * scene.forward.x),
                                 scene.target.y - Fine(d * scene.forward.y),
                                 scene.target.z - Fine(d * scene.forward.z)};
        if (!trace(scene, eye, dir, d * 1e-5)) break;
    }
}

const char* usage =
    "limbox_raymarch [--object box|bulb] [--depth d] [--limbs 0|4|6] [--size WxH]\n"
    "                [--ss factor] [--aim x,y] [--from x,y,z] [--zoom frames]\n"
    "                [--explore seed] [--point k,p,re,im] [--out file.png]\n"
    "--depth is the distance from the camera to the surface, --limbs 0 is double.\n"
    "--explore zooms towards rough places instead of the ray given by --aim.\n"
    "--point zooms on the point of the bulb equator near re + im i whose orbit is\n"
    "preperiodic: k steps, then a cycle of length p.\n"
    "--zoom writes that many frames from the whole object down to --depth; --out is\n"
    "then a pattern such as zoom/%04d.png.";

}  // namespace

int main(int argc, char** argv) {
    Scene scene;
    double depth = 1e-20;
    int limbs = 4, width = 1280, height = 720, ss = 2, frames = 0, seed = -1;
    std::string out = "raymarch.png";
    int k = 0, p = 0;
    double re = 0, im = 0;
    for (int i = 1; i < argc; i += 2) {
        const std::string a = argv[i];
        const char* v = i + 1 < argc ? argv[i + 1] : nullptr;
        bool ok = v != nullptr;
        if (ok && a == "--object") scene.object = std::string(v) == "bulb" ? Bulb : Box;
        else if (ok && a == "--depth") depth = std::atof(v);
        else if (ok && a == "--limbs") limbs = std::atoi(v);
        else if (ok && a == "--size") ok = std::sscanf(v, "%dx%d", &width, &height) == 2;
        else if (ok && a == "--ss") ss = std::atoi(v);
        else if (ok && a == "--aim") ok = std::sscanf(v, "%lf,%lf", &scene.aim_x, &scene.aim_y) == 2;
        else if (ok && a == "--from")
            ok = std::sscanf(v, "%lf,%lf,%lf", &scene.from.x, &scene.from.y, &scene.from.z) == 3;
        else if (ok && a == "--point")
            ok = std::sscanf(v, "%d,%d,%lf,%lf", &k, &p, &re, &im) == 4;
        else if (ok && a == "--explore") seed = std::atoi(v);
        else if (ok && a == "--zoom") frames = std::atoi(v);
        else if (ok && a == "--out") out = v;
        else ok = false;
        if (!ok) {
            std::puts(usage);
            return 1;
        }
    }
    if (!(depth > 0) || width < 1 || height < 1 || ss < 1 || (limbs != 0 && limbs != 4 && limbs != 6)) {
        std::puts(usage);
        return 1;
    }

    // An explored path starts shallow and refines the point on its way down.
    if (p > 0) {
        preperiodic(scene, k, p, re, im);
    } else if (!locate(scene, seed < 0 ? depth * 1e-5 : 1e-6)) {
        std::fprintf(stderr, "the ray misses the surface: try another --aim\n");
        return 1;
    }
    if (seed >= 0) explore(scene, depth, static_cast<unsigned>(seed));
    const double whole = scene.object == Box ? 11.0 : 3.0;
    for (int f = 0; f < std::max(frames, 1); ++f) {
        const double d = frames > 1 ? whole * std::pow(depth / whole, double(f) / (frames - 1)) : depth;
        char name[1024];
        std::snprintf(name, sizeof(name), out.c_str(), f);
        const auto begin = std::chrono::steady_clock::now();
        const auto image = render(scene, d, limbs, width, height, ss);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (!fractal::write_png(name, image, width, height)) {
            std::fprintf(stderr, "cannot write %s\n", name);
            return 1;
        }
        std::fprintf(stderr, "%s: depth %.2e, %.1f s\n", name, d, s);
    }
    return 0;
}
