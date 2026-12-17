#pragma once
// PNG / JPEG / BMP / TGA through stb, OpenEXR through tinyexr. Paths may contain
// non-ASCII characters: files are opened by the standard library and decoded from memory.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace luisa_compositing {

// Reads a file as linear, premultiplied float RGBA. 8 and 16 bit images are sRGB
// decoded unless `raw` is set; EXR files are taken as they are. `layer` selects an
// EXR layer by the last component of its name; "RGBA" means the unprefixed channels.
[[nodiscard]] bool load_image(const std::filesystem::path &path, bool raw, const std::string &layer,
                              std::vector<float> &rgba, int &width, int &height, std::string &error);

// Writes premultiplied linear RGBA. `.exr` stores the floats; `.png` unpremultiplies,
// clips to [0, 1] and sRGB encodes at 8 or 16 bits per channel.
[[nodiscard]] bool save_image(const std::filesystem::path &path, const std::vector<float> &rgba,
                              int width, int height, int bits, std::string &error);

// The display transform of save_image for 8 bits: straight alpha, sRGB encoded RGBA8.
[[nodiscard]] std::vector<uint8_t> to_display_rgba8(const std::vector<float> &rgba);

[[nodiscard]] std::filesystem::path path_from_utf8(const std::string &text);
[[nodiscard]] std::string path_to_utf8(const std::filesystem::path &path);

}// namespace luisa_compositing
