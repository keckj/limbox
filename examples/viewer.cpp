// Interactive viewer. CUDA writes straight into an OpenGL pixel buffer object,
// which is then copied to a texture and drawn, without going through the host.
// SPDX-License-Identifier: MIT
#include <GL/glew.h>
//
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <limbox/io.hpp>

#include "png.hpp"
#include "presets.hpp"
#include "renderer.hpp"

using namespace fractal;

namespace {

const char* help =
    "mouse wheel   zoom at the cursor\n"
    "left drag     move\n"
    "1 ... 9, 0    mandelbrot newton nova magnet collatz exponential sine tetration\n"
    "              mcmullen flower\n"
    "J  B          jump, mandelbox slice\n"
    "V             next deep view (presets)\n"
    "D             toggle forced double precision (to compare when zoomed in)\n"
    "[ ] / A       force fewer or more limbs / back to automatic\n"
    "+ -           more or fewer iterations\n"
    "R             reset the view\n"
    "P             print the current view\n"
    "S             save a screenshot\n"
    "H             this help\n"
    "Esc           quit";

struct App {
    View view = home_view(Mandelbrot);
    Renderer renderer;
    int forced_limbs = -1;
    bool dirty = true;
    bool dragging = false;
    double last_x = 0, last_y = 0;
    int preset = 0;
    int width = 0, height = 0;
    GLuint pbo = 0, texture = 0;
    cudaGraphicsResource* resource = nullptr;
};

void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

void resize(App& app, int width, int height) {
    if (width <= 0 || height <= 0) return;
    if (app.resource) {
        check(cudaGraphicsUnregisterResource(app.resource), "unregister");
        app.resource = nullptr;
    }
    app.width = width;
    app.height = height;
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, app.pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, 4ll * width * height, nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, app.texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    check(cudaGraphicsGLRegisterBuffer(&app.resource, app.pbo,
                                       cudaGraphicsRegisterFlagsWriteDiscard),
          "cudaGraphicsGLRegisterBuffer");
    app.renderer.resize(width, height);
    app.dirty = true;
}

// Fills the PBO from CUDA and copies it into the texture.
void present(App& app) {
    check(cudaGraphicsMapResources(1, &app.resource), "map");
    std::uint32_t* rgba = nullptr;
    std::size_t bytes = 0;
    check(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&rgba), &bytes,
                                               app.resource),
          "mapped pointer");
    app.renderer.colorize(rgba);
    check(cudaGraphicsUnmapResources(1, &app.resource), "unmap");

    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, app.pbo);
    glBindTexture(GL_TEXTURE_2D, app.texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, app.width, app.height, GL_RGBA, GL_UNSIGNED_BYTE,
                    nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
}

void draw(const App& app, int fb_width, int fb_height) {
    glViewport(0, 0, fb_width, fb_height);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, app.texture);
    glBegin(GL_QUADS);
    // Row 0 of the image is the top of the window.
    glTexCoord2f(0, 1);
    glVertex2f(-1, -1);
    glTexCoord2f(1, 1);
    glVertex2f(1, -1);
    glTexCoord2f(1, 0);
    glVertex2f(1, 1);
    glTexCoord2f(0, 0);
    glVertex2f(-1, 1);
    glEnd();
}

// The image as it went through OpenGL.
bool screenshot(const App& app, const std::string& path) {
    std::vector<std::uint32_t> pixels(static_cast<std::size_t>(app.width) * app.height);
    glBindTexture(GL_TEXTURE_2D, app.texture);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    return write_png(path, pixels, app.width, app.height);
}

void print_view(const App& app) {
    const int digits = std::max(17, static_cast<int>(-std::log10(app.view.span)) + 10);
    std::printf("--fractal %s --re %s --im %s --span %.6g --iter %d\n",
                kind_info(app.view.kind).name, limbox::to_string(app.view.re, digits).c_str(),
                limbox::to_string(app.view.im, digits).c_str(), app.view.span, app.view.max_iter);
    std::fflush(stdout);
}

void set_title(GLFWwindow* window, const App& app) {
    const int limbs = app.renderer.limbs();
    char title[256];
    std::snprintf(title, sizeof(title), "limbox - %s - span %.2e - %s %d bits%s - %d iterations%s",
                  kind_info(app.view.kind).name, app.view.span, limbs == 2 ? "FloatFloat" : limbs ? "limbox" : "double",
                  limbs == 2 ? 48 : limbs ? 32 * limbs : 53, app.forced_limbs < 0 ? "" : " (forced)",
                  app.view.max_iter, app.renderer.done() ? "" : " - computing");
    glfwSetWindowTitle(window, title);
}

App& app_of(GLFWwindow* window) { return *static_cast<App*>(glfwGetWindowUserPointer(window)); }

// Cursor position in framebuffer pixels, relative to the center of the image.
void cursor_offset(GLFWwindow* window, double x, double y, double& dx, double& dy) {
    const App& app = app_of(window);
    int w = 1, h = 1;
    glfwGetWindowSize(window, &w, &h);
    dx = x * app.width / w - 0.5 * app.width;
    dy = y * app.height / h - 0.5 * app.height;
}

void on_scroll(GLFWwindow* window, double, double amount) {
    App& app = app_of(window);
    double x, y, dx, dy;
    glfwGetCursorPos(window, &x, &y);
    cursor_offset(window, x, y, dx, dy);
    const double old_pixel = app.view.span / app.width;
    app.view.span = std::min(64.0, std::max(1e-140, app.view.span * std::pow(0.8, amount)));
    const double new_pixel = app.view.span / app.width;
    // The point under the cursor stays where it is.
    app.view.re = app.view.re + Coord(dx * (old_pixel - new_pixel));
    app.view.im = app.view.im - Coord(dy * (old_pixel - new_pixel));
    app.dirty = true;
}

void on_button(GLFWwindow* window, int button, int action, int) {
    App& app = app_of(window);
    if (button != GLFW_MOUSE_BUTTON_LEFT) return;
    app.dragging = action == GLFW_PRESS;
    glfwGetCursorPos(window, &app.last_x, &app.last_y);
}

void on_cursor(GLFWwindow* window, double x, double y) {
    App& app = app_of(window);
    if (!app.dragging) return;
    double ax, ay, bx, by;
    cursor_offset(window, app.last_x, app.last_y, ax, ay);
    cursor_offset(window, x, y, bx, by);
    const double pixel = app.view.span / app.width;
    app.view.re = app.view.re - Coord((bx - ax) * pixel);
    app.view.im = app.view.im + Coord((by - ay) * pixel);
    app.last_x = x;
    app.last_y = y;
    app.dirty = true;
}

// The character callback follows the keyboard layout (AZERTY included).
void on_char(GLFWwindow* window, unsigned int c) {
    App& app = app_of(window);
    const int all[] = {2, 0, 3, 4, 6, 8, 12, 16};
    int index = 0;
    for (int i = 0; i < 8; ++i) {
        if (all[i] == app.renderer.limbs()) index = i;
    }
    if (c == 'd' || c == 'D') {
        app.forced_limbs = app.forced_limbs == 0 ? -1 : 0;
    } else if (c == '[') {
        app.forced_limbs = all[std::max(0, index - 1)];
    } else if (c == ']') {
        app.forced_limbs = all[std::min(7, index + 1)];
    } else if (c == 'a' || c == 'A') {
        app.forced_limbs = -1;
    } else if (c == '+') {
        app.view.max_iter = std::min(1 << 20, app.view.max_iter * 3 / 2 + 1);
    } else if (c == '-') {
        app.view.max_iter = std::max(20, app.view.max_iter * 2 / 3);
    } else if (c == 'r' || c == 'R') {
        app.view = home_view(app.view.kind);
    } else if (c == 'v' || c == 'V') {
        app.view = preset_view(app.preset);
        app.preset = (app.preset + 1) % preset_count;
        app.forced_limbs = -1;
    } else if (c == 'p' || c == 'P') {
        print_view(app);
        return;
    } else if (c == 's' || c == 'S') {
        if (screenshot(app, "limbox_screenshot.png")) std::puts("limbox_screenshot.png written");
        return;
    } else if (c == 'h' || c == 'H') {
        std::puts(help);
        return;
    } else {
        return;
    }
    app.dirty = true;
}

void on_key(GLFWwindow* window, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    App& app = app_of(window);
    if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, 1);
    // Number row and keypad, independent of the layout.
    int digit = -1;
    if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9) digit = key - GLFW_KEY_1;
    if (key >= GLFW_KEY_KP_1 && key <= GLFW_KEY_KP_9) digit = key - GLFW_KEY_KP_1;
    if (key == GLFW_KEY_0 || key == GLFW_KEY_KP_0) digit = 9;
    if (key == GLFW_KEY_J) digit = Jump;
    if (key == GLFW_KEY_B) digit = Mandelbox;
    static_assert(KindCount == 12, "one key per fractal");
    if (digit >= 0) {
        app.view = home_view(digit);
        app.dirty = true;
    }
}

}  // namespace

// limbox_viewer [--fractal name --re x --im y --span w --iter n]
//               [--offscreen file.png]  renders one frame in a hidden window
int main(int argc, char** argv) {
    App app;
    std::string offscreen;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        const char* v = argv[i + 1];
        if (a == "--fractal" && kind_from_name(v) >= 0) app.view = home_view(kind_from_name(v));
        else if (a == "--re") app.view.re = limbox::from_string<16>(v);
        else if (a == "--im") app.view.im = limbox::from_string<16>(v);
        else if (a == "--span") app.view.span = std::atof(v);
        else if (a == "--iter") app.view.max_iter = std::atoi(v);
        else if (a == "--offscreen") offscreen = v;
        else if (a == "--deep") app.view = preset_view(std::max(0, std::atoi(v)) % preset_count);
        else {
            std::fprintf(stderr, "unknown argument %s %s\n", a.c_str(), v);
            return 1;
        }
    }

    if (!glfwInit()) {
        std::fprintf(stderr, "cannot initialise GLFW, is a display available?\n");
        return 1;
    }
    if (!offscreen.empty()) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* window = glfwCreateWindow(1280, 720, "limbox", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "cannot create an OpenGL window\n");
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    if (glewInit() != GLEW_OK) {
        std::fprintf(stderr, "cannot initialise GLEW\n");
        return 1;
    }
    unsigned int count = 0;
    int devices[8];
    if (cudaGLGetDevices(&count, devices, 8, cudaGLDeviceListAll) != cudaSuccess || count == 0) {
        std::fprintf(stderr, "the OpenGL context is not on a CUDA device\n");
        return 1;
    }
    check(cudaSetDevice(devices[0]), "cudaSetDevice");

    glGenBuffers(1, &app.pbo);
    glGenTextures(1, &app.texture);
    glBindTexture(GL_TEXTURE_2D, app.texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glfwSetWindowUserPointer(window, &app);
    glfwSetScrollCallback(window, on_scroll);
    glfwSetMouseButtonCallback(window, on_button);
    glfwSetCursorPosCallback(window, on_cursor);
    glfwSetCharCallback(window, on_char);
    glfwSetKeyCallback(window, on_key);

    int status = 0;
    if (!offscreen.empty()) {
        resize(app, 1280, 720);
        app.renderer.start(app.view, app.forced_limbs, true);
        while (!app.renderer.step(15.0)) present(app);
        present(app);
        if (!screenshot(app, offscreen) || glGetError() != GL_NO_ERROR) status = 1;
        std::printf("%s: %.0f ms\n", offscreen.c_str(), app.renderer.elapsed_ms());
    } else {
        std::puts(help);
        std::fflush(stdout);
        bool shown_done = false;
        while (!glfwWindowShouldClose(window)) {
            int fb_width = 0, fb_height = 0;
            glfwGetFramebufferSize(window, &fb_width, &fb_height);
            if (fb_width != app.width || fb_height != app.height) resize(app, fb_width, fb_height);
            if (fb_width <= 0 || fb_height <= 0) {
                glfwWaitEvents();
                continue;
            }
            if (app.dirty) {
                app.renderer.start(app.view, app.forced_limbs, true);
                app.dirty = false;
                shown_done = false;
            }
            if (!shown_done) {
                shown_done = app.renderer.step(15.0);
                present(app);
                set_title(window, app);
            }
            draw(app, fb_width, fb_height);
            glfwSwapBuffers(window);
            if (shown_done && !app.dirty) glfwWaitEventsTimeout(0.1);
            else glfwPollEvents();
        }
    }

    if (app.resource) cudaGraphicsUnregisterResource(app.resource);
    glDeleteBuffers(1, &app.pbo);
    glDeleteTextures(1, &app.texture);
    glfwDestroyWindow(window);
    glfwTerminate();
    return status;
}
