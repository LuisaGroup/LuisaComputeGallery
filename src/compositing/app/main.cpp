// example_luisa_compositing: a node-based 2D compositor on LuisaCompute.
//
//   example_luisa_compositing <backend> [--graph file.json]                  editor window
//   example_luisa_compositing <backend> --headless --graph file.json --capture out.png
//   example_luisa_compositing <backend> --headless --graph a.json --compare a.png --graph b.json --compare b.png

#include <cmath>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/core/logging.h>
#include <luisa/runtime/context.h>

#include <luisa_compositing/graph.h>
#include <luisa_compositing/image_file.h>

#include "common/headless.h"

#ifdef LUISA_COMPOSITING_QT
#include "editor.h"
#endif

using namespace luisa_compositing;
namespace fs = std::filesystem;

namespace {

struct Job {
    fs::path graph;
    fs::path reference;// empty: no comparison
};

constexpr auto usage =
    "Usage: example_luisa_compositing <backend> [--headless] [--graph <file.json>] "
    "[--capture <out.png|out.exr>] [--compare <reference.png>] [--frame N] [--write]\n"
    "Repeat --graph / --compare to run several graphs; --compare applies to the graph before it.";

// PSNR over the 8 bit RGBA display values. Backends differ in the last bits of
// transcendental functions, so the references are not compared bit for bit.
bool compare(const GpuImage &image, const std::vector<float> &rgba, const fs::path &reference) {
    std::vector<float> expected;
    int width = 0, height = 0;
    std::string error;
    if (!load_image(reference, true, "RGBA", expected, width, height, error)) {
        LUISA_WARNING("{}", error);
        return false;
    }
    if (width != image.width || height != image.height) {
        LUISA_WARNING("{}: reference is {}x{}, result is {}x{}", path_to_utf8(reference), width, height, image.width, image.height);
        return false;
    }
    const auto rendered = to_display_rgba8(rgba);
    double squared = 0.0;
    for (size_t i = 0; i < rendered.size(); i += 4) {
        // `expected` was loaded raw and premultiplied; compare what is visible.
        const float alpha = static_cast<float>(rendered[i + 3]) / 255.0f;
        const double da = rendered[i + 3] - expected[i + 3] * 255.0f;
        squared += da * da;
        for (size_t c = 0; c < 3; ++c) {
            const double d = rendered[i + c] * alpha - expected[i + c] * 255.0f;
            squared += d * d;
        }
    }
    const double mse = squared / static_cast<double>(rendered.size());
    const double psnr = mse > 0.0 ? 10.0 * std::log10(255.0 * 255.0 / mse) : 99.0;
    constexpr double threshold = 40.0;
    LUISA_INFO("{}: PSNR {:.2f} dB (threshold {:.0f} dB) {}", path_to_utf8(reference.filename()),
               psnr, threshold, psnr >= threshold ? "PASS" : "FAIL");
    return psnr >= threshold;
}

}// namespace

int main(int argc, char *argv[]) {
    auto headless = luisa::gallery::headless::parse(argc, argv);
    if (argc < 2) {
        LUISA_INFO("{}", usage);
        return 1;
    }
    const std::string backend = argv[1];
    std::vector<Job> jobs;
    int frame = 1;
    bool write_nodes = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--graph" && has_value) {
            jobs.push_back({fs::path{argv[++i]}, {}});
        } else if ((arg == "--compare" || arg == "-c") && has_value && !jobs.empty()) {
            jobs.back().reference = fs::path{argv[++i]};
            headless.headless = true;
        } else if (arg == "--frame" && has_value) {
            frame = std::atoi(argv[++i]);
        } else if (arg == "--write") {
            write_nodes = true;
        } else {
            LUISA_INFO("{}", usage);
            return 1;
        }
    }

    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream(luisa::compute::StreamTag::GRAPHICS);

    if (!headless.enabled()) {
#ifdef LUISA_COMPOSITING_QT
        return run_editor(argc, argv, device, stream, jobs.empty() ? fs::path{} : jobs.front().graph);
#else
        LUISA_WARNING("This build has no Qt 6, so it has no editor window. Run with --headless.");
        return 1;
#endif
    }

    if (jobs.empty()) {
        LUISA_WARNING("--headless needs at least one --graph <file.json>");
        return 1;
    }
    Evaluator evaluator{device, stream};
    bool ok = true;
    for (size_t n = 0; n < jobs.size(); ++n) {
        const auto &job = jobs[n];
        Graph graph;
        GpuImage image;
        std::string error;
        if (!graph.load(job.graph, error) || !evaluator.evaluate(graph, graph.output, frame, image, error)) {
            LUISA_WARNING("{}: {}", path_to_utf8(job.graph), error);
            ok = false;
            continue;
        }
        LUISA_INFO("{}: {} -> {}x{}", path_to_utf8(job.graph.filename()), graph.output, image.width, image.height);
        std::vector<float> rgba;
        evaluator.download(image, rgba);
        // --capture names the picture of the first graph; the others go to --output-dir.
        if (headless.capture_path || headless.output_dir != ".") {
            const auto target = headless.path(path_to_utf8(job.graph.stem()) + ".png");
            if (!save_image(fs::path{target}, rgba, image.width, image.height, 8, error)) {
                LUISA_WARNING("{}", error);
                ok = false;
            }
        }
        if (!job.reference.empty() && !compare(image, rgba, job.reference)) ok = false;
        if (write_nodes) {
            for (const auto &node : graph.nodes) {
                if (node.type != "Write") continue;
                fs::path written;
                if (evaluator.write(graph, node.id, frame, written, error)) {
                    LUISA_INFO("{}: wrote {}", node.id, path_to_utf8(written));
                } else {
                    LUISA_WARNING("{}", error);
                    ok = false;
                }
            }
        }
    }
    return ok ? 0 : 1;
}
