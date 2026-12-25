// SPDX-License-Identifier: MIT
#pragma once

#include <png.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace fractal {

// pixels are RGBA, row 0 at the top.
inline bool write_png(const std::string& path, const std::vector<std::uint32_t>& pixels, int width,
                      int height) {
    png_image image;
    std::memset(&image, 0, sizeof(image));
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;
    return png_image_write_to_file(&image, path.c_str(), 0, pixels.data(), 0, nullptr) != 0;
}

}  // namespace fractal
