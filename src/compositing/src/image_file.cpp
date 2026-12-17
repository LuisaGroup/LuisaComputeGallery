#include <luisa_compositing/image_file.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

#include <stb/stb_image.h>
#include <stb/stb_image_write.h>

// zlib lives in the stb translation unit that LuisaCompute compiles.
extern "C" unsigned char *stbi_zlib_compress(unsigned char *data, int data_len, int *out_len, int quality);

#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#define TINYEXR_IMPLEMENTATION
#include "../thirdparty/tinyexr/tinyexr.h"

namespace luisa_compositing {

namespace fs = std::filesystem;

namespace {

constexpr int max_dimension = 8192;

std::string lower(std::string text) {
    for (auto &c : text) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return text;
}

bool read_bytes(const fs::path &path, std::vector<unsigned char> &bytes, std::string &error) {
    std::ifstream file{path, std::ios::binary};
    if (!file) {
        error = path_to_utf8(path) + ": cannot open the file";
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>{file}, {});
    return true;
}

bool write_bytes(const fs::path &path, const unsigned char *data, size_t size, std::string &error) {
    std::error_code ec;
    if (!path.parent_path().empty()) fs::create_directories(path.parent_path(), ec);
    std::ofstream file{path, std::ios::binary};
    if (file) file.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
    if (!file) {
        error = path_to_utf8(path) + ": cannot write the file";
        return false;
    }
    return true;
}

// Maps the R/G/B/A slots of one layer to channel indices (-1: absent). Layers are
// matched by their last name component, so `RenderLayer.DiffDir.R` is found as `DiffDir`.
bool exr_slots(const EXRHeader &header, std::string layer, int (&slots)[4], std::string &error) {
    std::map<std::string, std::map<std::string, int>> groups;
    for (int i = 0; i < header.num_channels; ++i) {
        std::string name = header.channels[i].name;
        std::string prefix, suffix = name;
        if (const auto dot = name.rfind('.'); dot != std::string::npos) {
            prefix = name.substr(0, dot);
            suffix = name.substr(dot + 1);
        }
        if (const auto dot = prefix.rfind('.'); dot != std::string::npos) prefix = prefix.substr(dot + 1);
        groups[prefix].try_emplace(suffix, i);
    }
    const auto has_rgb = [&] {
        const auto root = groups.find("");
        return root != groups.end() && root->second.count("R") && root->second.count("G") && root->second.count("B");
    };
    if (layer == "RGBA" && !has_rgb() && groups.count("Combined")) layer = "Combined";
    const auto found = groups.find(layer == "RGBA" ? "" : layer);
    if (found == groups.end()) {
        error = "EXR has no '" + layer + "' layer";
        return false;
    }
    const auto &channels = found->second;
    const auto index = [&](const char *name) {
        const auto it = channels.find(name);
        return it == channels.end() ? -1 : it->second;
    };
    if (index("R") >= 0) {
        slots[0] = index("R"), slots[1] = index("G"), slots[2] = index("B");
    } else if (index("X") >= 0) {
        slots[0] = index("X"), slots[1] = index("Y"), slots[2] = index("Z");
    } else if (index("U") >= 0) {
        slots[0] = index("U"), slots[1] = index("V"), slots[2] = -1;
    } else {// one data channel such as Depth.Z
        slots[0] = slots[1] = slots[2] = channels.begin()->second;
    }
    slots[3] = index("A");
    return true;
}

bool load_exr(const fs::path &path, const std::vector<unsigned char> &bytes, const std::string &layer,
              std::vector<float> &rgba, int &width, int &height, std::string &error) {
    const auto name = path_to_utf8(path);
    EXRVersion version;
    if (ParseEXRVersionFromMemory(&version, bytes.data(), bytes.size()) != TINYEXR_SUCCESS) {
        error = name + ": not an OpenEXR file";
        return false;
    }
    if (version.tiled || version.multipart || version.non_image) {
        error = name + ": only single-part scanline OpenEXR files are supported";
        return false;
    }
    EXRHeader header;
    InitEXRHeader(&header);
    const char *message = nullptr;
    const auto fail = [&](const char *fallback) {
        error = name + ": " + (message ? message : fallback);
        if (message) FreeEXRErrorMessage(message);
        FreeEXRHeader(&header);
        return false;
    };
    if (ParseEXRHeaderFromMemory(&header, &version, bytes.data(), bytes.size(), &message) != TINYEXR_SUCCESS) {
        return fail("cannot parse the header");
    }
    int slots[4]{};
    if (std::string slot_error; !exr_slots(header, layer, slots, slot_error)) {
        error = name + ": " + slot_error;
        FreeEXRHeader(&header);
        return false;
    }
    for (int i = 0; i < header.num_channels; ++i) {
        if (header.pixel_types[i] == TINYEXR_PIXELTYPE_UINT) continue;
        header.requested_pixel_types[i] = TINYEXR_PIXELTYPE_FLOAT;
    }
    const auto &data = header.data_window;
    const auto &display = header.display_window;
    width = display.max_x - display.min_x + 1;
    height = display.max_y - display.min_y + 1;
    if (width < 1 || height < 1 || width > max_dimension || height > max_dimension) {
        return fail("image dimensions must be between 1 and 8192");
    }
    EXRImage image;
    InitEXRImage(&image);
    if (LoadEXRImageFromMemory(&image, &header, bytes.data(), bytes.size(), &message) != TINYEXR_SUCCESS) {
        return fail("cannot decode the image");
    }
    rgba.assign(static_cast<size_t>(width) * height * 4, 0.0f);
    // Paste the data window into the display window, clipping what lies outside.
    const int x0 = std::max(data.min_x, display.min_x), x1 = std::min(data.max_x, display.max_x);
    const int y0 = std::max(data.min_y, display.min_y), y1 = std::min(data.max_y, display.max_y);
    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const auto src = static_cast<size_t>(y - data.min_y) * image.width + (x - data.min_x);
            auto *dst = &rgba[(static_cast<size_t>(y - display.min_y) * width + (x - display.min_x)) * 4];
            for (int c = 0; c < 4; ++c) {
                float value = c == 3 ? 1.0f : 0.0f;
                if (slots[c] >= 0) {
                    const auto *channel = image.images[slots[c]];
                    value = header.pixel_types[slots[c]] == TINYEXR_PIXELTYPE_UINT
                                ? static_cast<float>(reinterpret_cast<const unsigned int *>(channel)[src])
                                : reinterpret_cast<const float *>(channel)[src];
                }
                dst[c] = std::isfinite(value) ? value : 0.0f;
            }
        }
    }
    FreeEXRImage(&image);
    FreeEXRHeader(&header);
    return true;
}

bool save_exr(const fs::path &path, const std::vector<float> &rgba, int width, int height, std::string &error) {
    const auto count = static_cast<size_t>(width) * height;
    // OpenEXR stores channels in alphabetical order.
    constexpr int order[4]{3, 2, 1, 0};
    constexpr const char *names[4]{"A", "B", "G", "R"};
    std::vector<float> planes[4];
    unsigned char *pointers[4];
    EXRChannelInfo channels[4]{};
    int types[4], requested[4];
    for (int c = 0; c < 4; ++c) {
        planes[c].resize(count);
        for (size_t i = 0; i < count; ++i) planes[c][i] = rgba[i * 4 + order[c]];
        pointers[c] = reinterpret_cast<unsigned char *>(planes[c].data());
        std::strcpy(channels[c].name, names[c]);
        types[c] = requested[c] = TINYEXR_PIXELTYPE_FLOAT;
    }
    EXRHeader header;
    InitEXRHeader(&header);
    EXRImage image;
    InitEXRImage(&image);
    image.num_channels = 4;
    image.images = pointers;
    image.width = width;
    image.height = height;
    header.num_channels = 4;
    header.channels = channels;
    header.pixel_types = types;
    header.requested_pixel_types = requested;
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;
    unsigned char *memory = nullptr;
    const char *message = nullptr;
    const auto size = SaveEXRImageToMemory(&image, &header, &memory, &message);
    if (size == 0) {
        error = path_to_utf8(path) + ": " + (message ? message : "cannot encode the image");
        if (message) FreeEXRErrorMessage(message);
        return false;
    }
    const bool written = write_bytes(path, memory, size, error);
    std::free(memory);
    return written;
}

float srgb_to_linear(float v) {
    return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

float linear_to_srgb(float v) {
    return v <= 0.0031308f ? 12.92f * v : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
}

template<typename T>
std::vector<T> to_display(const std::vector<float> &rgba) {
    constexpr auto top = static_cast<float>(static_cast<T>(~T{}));
    const auto clip = [](float v) { return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f; };
    std::vector<T> out(rgba.size());
    for (size_t i = 0; i < rgba.size(); i += 4) {
        const float alpha = clip(rgba[i + 3]);
        for (size_t c = 0; c < 3; ++c) {
            const float straight = alpha > 1e-8f ? clip(rgba[i + c] / alpha) : 0.0f;
            out[i + c] = static_cast<T>(std::lrint(linear_to_srgb(straight) * top));
        }
        out[i + 3] = static_cast<T>(std::lrint(alpha * top));
    }
    return out;
}

// stb writes 8 bit PNG only, so the 16 bit container is assembled here.
bool save_png16(const fs::path &path, const std::vector<uint16_t> &pixels, int width, int height, std::string &error) {
    std::vector<unsigned char> raw;
    raw.reserve(static_cast<size_t>(height) * (1 + static_cast<size_t>(width) * 8));
    for (int y = 0; y < height; ++y) {
        raw.push_back(0);// filter: none
        for (size_t i = 0; i < static_cast<size_t>(width) * 4; ++i) {
            const auto v = pixels[static_cast<size_t>(y) * width * 4 + i];
            raw.push_back(static_cast<unsigned char>(v >> 8));
            raw.push_back(static_cast<unsigned char>(v & 0xff));
        }
    }
    int compressed_size = 0;
    auto *compressed = stbi_zlib_compress(raw.data(), static_cast<int>(raw.size()), &compressed_size, 8);
    if (!compressed) {
        error = path_to_utf8(path) + ": cannot compress the image";
        return false;
    }
    std::vector<unsigned char> file{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
    const auto put32 = [&](uint32_t v) {
        for (int shift = 24; shift >= 0; shift -= 8) file.push_back(static_cast<unsigned char>(v >> shift));
    };
    const auto chunk = [&](const char *type, const unsigned char *data, size_t size) {
        put32(static_cast<uint32_t>(size));
        const auto begin = file.size();
        file.insert(file.end(), type, type + 4);
        file.insert(file.end(), data, data + size);
        uint32_t crc = ~0u;
        for (size_t i = begin; i < file.size(); ++i) {
            crc ^= file[i];
            for (int k = 0; k < 8; ++k) crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
        put32(~crc);
    };
    unsigned char ihdr[13]{};
    for (int i = 0; i < 4; ++i) {
        ihdr[i] = static_cast<unsigned char>(width >> (24 - 8 * i));
        ihdr[4 + i] = static_cast<unsigned char>(height >> (24 - 8 * i));
    }
    ihdr[8] = 16;// bit depth
    ihdr[9] = 6; // RGBA
    chunk("IHDR", ihdr, sizeof(ihdr));
    chunk("IDAT", compressed, static_cast<size_t>(compressed_size));
    chunk("IEND", nullptr, 0);
    std::free(compressed);
    return write_bytes(path, file.data(), file.size(), error);
}

}// namespace

fs::path path_from_utf8(const std::string &text) {
    return fs::path{std::u8string{text.begin(), text.end()}};
}

std::string path_to_utf8(const fs::path &path) {
    const auto text = path.generic_u8string();
    return {text.begin(), text.end()};
}

bool load_image(const fs::path &path, bool raw, const std::string &layer,
                std::vector<float> &rgba, int &width, int &height, std::string &error) {
    std::vector<unsigned char> bytes;
    if (!read_bytes(path, bytes, error)) return false;
    if (lower(path_to_utf8(path.extension())) == ".exr") {
        return load_exr(path, bytes, layer, rgba, width, height, error);
    }
    int channels = 0;
    if (!stbi_info_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels)) {
        error = path_to_utf8(path) + ": unsupported image format";
        return false;
    }
    if (width > max_dimension || height > max_dimension) {
        error = path_to_utf8(path) + ": image dimensions exceed 8192 x 8192";
        return false;
    }
    auto *pixels = stbi_load_16_from_memory(bytes.data(), static_cast<int>(bytes.size()), &width, &height, &channels, 4);
    if (!pixels) {
        error = path_to_utf8(path) + ": cannot decode the image";
        return false;
    }
    rgba.resize(static_cast<size_t>(width) * height * 4);
    for (size_t i = 0; i < rgba.size(); i += 4) {
        const float alpha = static_cast<float>(pixels[i + 3]) * (1.0f / 65535.0f);
        for (size_t c = 0; c < 3; ++c) {
            const float v = static_cast<float>(pixels[i + c]) * (1.0f / 65535.0f);
            rgba[i + c] = (raw ? v : srgb_to_linear(v)) * alpha;
        }
        rgba[i + 3] = alpha;
    }
    stbi_image_free(pixels);
    return true;
}

bool save_image(const fs::path &path, const std::vector<float> &rgba, int width, int height, int bits, std::string &error) {
    const auto extension = lower(path_to_utf8(path.extension()));
    if (extension == ".exr") return save_exr(path, rgba, width, height, error);
    if (extension == ".png" && bits == 16) return save_png16(path, to_display<uint16_t>(rgba), width, height, error);
    const auto pixels = to_display_rgba8(rgba);
    std::vector<unsigned char> file;
    const auto append = [](void *context, void *data, int size) {
        auto &out = *static_cast<std::vector<unsigned char> *>(context);
        out.insert(out.end(), static_cast<unsigned char *>(data), static_cast<unsigned char *>(data) + size);
    };
    int ok = 0;
    if (extension == ".png") ok = stbi_write_png_to_func(append, &file, width, height, 4, pixels.data(), width * 4);
    else if (extension == ".jpg" || extension == ".jpeg") ok = stbi_write_jpg_to_func(append, &file, width, height, 4, pixels.data(), 95);
    else if (extension == ".bmp") ok = stbi_write_bmp_to_func(append, &file, width, height, 4, pixels.data());
    else if (extension == ".tga") ok = stbi_write_tga_to_func(append, &file, width, height, 4, pixels.data());
    else {
        error = path_to_utf8(path) + ": use .png, .exr, .jpg, .bmp or .tga";
        return false;
    }
    if (!ok) {
        error = path_to_utf8(path) + ": cannot encode the image";
        return false;
    }
    return write_bytes(path, file.data(), file.size(), error);
}

std::vector<uint8_t> to_display_rgba8(const std::vector<float> &rgba) {
    return to_display<uint8_t>(rgba);
}

}// namespace luisa_compositing
