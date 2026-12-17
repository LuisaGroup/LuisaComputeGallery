#include <luisa_compositing/graph.h>
#include <luisa_compositing/image_file.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iterator>
#include <set>

#include <yyjson.h>

namespace luisa_compositing {

namespace fs = std::filesystem;

namespace {

using Kind = ParamSpec::Kind;

ParamSpec flag(std::string name, bool value) { return {Kind::Bool, std::move(name), value}; }
ParamSpec integer(std::string name, int value, int min, int max) {
    return {Kind::Int, std::move(name), value, double(min), double(max)};
}
ParamSpec number(std::string name, double value, double min, double max, double step = 0.01) {
    return {Kind::Float, std::move(name), value, min, max, step};
}
ParamSpec triple(std::string name, double value, double min, double max) {
    return {Kind::Float3, std::move(name), std::array{value, value, value}, min, max, 0.01};
}
ParamSpec choice(std::string name, std::vector<std::string> options, size_t value = 0) {
    ParamSpec spec{Kind::Enum, std::move(name), options[value]};
    spec.options = std::move(options);
    return spec;
}
ParamSpec file(std::string name) { return {Kind::File, std::move(name), std::string{}}; }

const std::vector<std::string> channel_names{"Red", "Green", "Blue", "Alpha", "Black", "White"};
const std::vector<std::string> target_channel_names{"Red", "Green", "Blue", "Alpha"};
const std::vector<std::string> merge_names{"Over", "Under", "Plus", "Minus", "Multiply", "Screen", "Mask"};
const std::vector<std::string> axes_names{"Both", "Horizontal", "Vertical"};

std::vector<NodeSpec> make_specs() {
    return {
        {"Merge", "Merge", {{"background"}, {"foreground"}},
         {choice("operation", merge_names), number("mix", 1.0, 0.0, 1.0)}},
        {"Grade", "Grade", {{"in"}},
         {triple("gain", 1.0, 0.0, 16.0), number("offset", 0.0, -1.0, 1.0), number("exposure", 0.0, -12.0, 12.0),
          number("gamma", 1.0, 0.05, 5.0), number("saturation", 1.0, 0.0, 4.0)}},
        {"Transform", "Transform", {{"in"}},
         {number("translate_x", 0.0, -8192.0, 8192.0, 1.0), number("translate_y", 0.0, -8192.0, 8192.0, 1.0),
          number("scale_x", 1.0, 0.01, 16.0), number("scale_y", 1.0, 0.01, 16.0), number("rotate", 0.0, -360.0, 360.0, 0.5)}},
        {"STMap", "Transform", {{"in"}, {"map"}}, {}},
        {"NoiseWarp", "Transform", {{"in"}, {"map", true}},
         {number("strength", 20.0, 0.0, 1024.0, 0.5), number("frequency", 4.0, 0.5, 256.0, 0.5),
          integer("octaves", 4, 1, 10), number("persistence", 0.5, 0.0, 1.0),
          choice("basis", {"Perlin", "Simplex"}), integer("seed", 1, 0, 65535)}},
        {"Roto", "Roto", {},
         {integer("width", 960, 1, 8192), integer("height", 540, 1, 8192), choice("shape", {"Ellipse", "Rectangle"}),
          number("center_x", 0.5, -1.0, 2.0), number("center_y", 0.5, -1.0, 2.0),
          number("radius_x", 0.25, 0.001, 2.0), number("radius_y", 0.25, 0.001, 2.0),
          number("feather", 0.05, 0.0, 1.0), flag("invert", false)}},
        {"Blur", "Blur", {{"in"}}, {integer("radius", 4, 0, 64), choice("axes", axes_names)}},
        {"Sharpen", "Blur", {{"in"}, {"blurred", true}},
         {integer("radius", 2, 0, 64), number("amount", 1.0, 0.0, 4.0)}},
        {"Morphology", "Blur", {{"in"}},
         {integer("radius", 2, 0, 64), choice("operation", {"Dilate", "Erode"}), choice("axes", axes_names)}},
        {"Shuffle", "Copy", {{"in"}},
         {choice("red", channel_names, 0), choice("green", channel_names, 1),
          choice("blue", channel_names, 2), choice("alpha", channel_names, 3)}},
        {"Copy", "Copy", {{"in"}, {"source"}},
         {choice("source_channel", channel_names, 3), choice("target_channel", target_channel_names, 3)}},
        {"Constant", "Generate", {},
         {integer("width", 960, 1, 8192), integer("height", 540, 1, 8192),
          triple("color", 0.18, 0.0, 16.0), number("alpha", 1.0, 0.0, 1.0)}},
        {"CellularPattern", "Generate", {},
         {integer("width", 1024, 1, 8192), integer("height", 1024, 1, 8192),
          number("cells", 12.0, 1.0, 128.0, 1.0), integer("seed", 1, 0, 65535),
          number("jitter", 0.8, 0.0, 1.0), number("amplitude", 1.0, 0.0, 1000.0),
          choice("metric", {"Euclidean", "Manhattan", "Chebyshev"}),
          choice("pattern", {"Distance", "Edge Distance", "Crater", "Second Distance"}),
          integer("octaves", 1, 1, 6), number("persistence", 0.5, 0.0, 1.0)}},
        {"FractalNoise", "Generate", {},
         {integer("width", 1024, 1, 8192), integer("height", 1024, 1, 8192),
          number("frequency", 5.0, 1.0, 256.0, 0.5), integer("octaves", 5, 1, 10),
          number("persistence", 0.55, 0.0, 1.0), number("amplitude", 1.0, 0.0, 1000.0),
          integer("seed", 1, 0, 65535), choice("basis", {"Perlin", "Simplex", "Value"}),
          choice("noise", {"Smooth", "Ridged", "Base", "fBm", "Turbulence", "Ridged Squared", "Curl Magnitude", "Domain Warp"}),
          choice("output", {"Scalar", "Vector"})}},
        {"Read", "Read/Write", {},
         {file("path"), choice("encoding", {"sRGB", "Raw data"}),
          choice("layer", {"RGBA", "Combined", "DiffDir", "DiffInd", "DiffCol", "GlossDir", "GlossInd", "GlossCol",
                           "TransDir", "TransInd", "TransCol", "Emit", "Env", "AO", "Shadow", "Normal", "Depth", "Height", "UV"})}},
        {"Write", "Read/Write", {{"in"}}, {file("path"), choice("bit_depth", {"16", "8"})}},
    };
}

int option_index(const Node &node, const char *name) {
    const auto &value = std::get<std::string>(node.params.at(name));
    for (const auto &param : find_node_spec(node.type)->params) {
        if (param.name != name) continue;
        const auto it = std::find(param.options.begin(), param.options.end(), value);
        return static_cast<int>(it - param.options.begin());
    }
    return 0;
}

// `####` in a file name is replaced by the zero-padded frame number.
fs::path frame_path(const Graph &graph, const std::string &text, int frame) {
    auto path = path_from_utf8(text);
    auto name = path_to_utf8(path.filename());
    for (size_t begin = name.find('#'); begin != std::string::npos; begin = name.find('#', begin)) {
        const auto end = std::min(name.find_first_not_of('#', begin), name.size());
        auto digits = std::to_string(frame);
        if (digits.size() < end - begin) digits.insert(0, end - begin - digits.size(), '0');
        name.replace(begin, end - begin, digits);
        begin += digits.size();
    }
    path.replace_filename(path_from_utf8(name));
    return path.is_absolute() || graph.directory.empty() ? path : graph.directory / path;
}

bool parse_param(yyjson_val *json, const ParamSpec &spec, ParamValue &out) {
    switch (spec.kind) {
        case Kind::Bool:
            if (!yyjson_is_bool(json)) return false;
            out = yyjson_get_bool(json);
            return true;
        case Kind::Int: {
            if (!yyjson_is_int(json)) return false;
            const auto value = yyjson_is_uint(json) ? static_cast<double>(yyjson_get_uint(json))
                                                    : static_cast<double>(yyjson_get_sint(json));
            if (value < spec.min || value > spec.max) return false;
            out = static_cast<int>(value);
            return true;
        }
        case Kind::Float: {
            if (!yyjson_is_num(json)) return false;
            const auto value = yyjson_get_num(json);
            if (!(value >= spec.min && value <= spec.max)) return false;
            out = value;
            return true;
        }
        case Kind::Float3: {
            if (!yyjson_is_arr(json) || yyjson_arr_size(json) != 3) return false;
            std::array<double, 3> value{};
            for (size_t i = 0; i < 3; ++i) {
                auto *item = yyjson_arr_get(json, i);
                if (!yyjson_is_num(item)) return false;
                value[i] = yyjson_get_num(item);
                if (!(value[i] >= spec.min && value[i] <= spec.max)) return false;
            }
            out = value;
            return true;
        }
        case Kind::Enum:
        case Kind::File: {
            if (!yyjson_is_str(json)) return false;
            std::string value = yyjson_get_str(json);
            if (spec.kind == Kind::Enum &&
                std::find(spec.options.begin(), spec.options.end(), value) == spec.options.end()) return false;
            out = std::move(value);
            return true;
        }
    }
    return false;
}

// Lowers the part of a graph that one node depends on into Compositor steps.
// Recursion emits every input before its consumer, so the steps are in topological order.
class Plan {
public:
    using Loader = std::function<bool(const fs::path &, bool, const std::string &,
                                      std::shared_ptr<const std::vector<float>> &, int &, int &, std::string &)>;

    Plan(const Graph &graph, int frame, Loader loader) : graph_{graph}, frame_{frame}, loader_{std::move(loader)} {}

    int build(const std::string &id) {
        if (const auto it = built_.find(id); it != built_.end()) return it->second;
        const auto *node = graph_.find(id);
        if (!node) return fail(id, "node does not exist");
        if (!visiting_.insert(id).second) return fail(id, "the graph contains a cycle");
        const auto index = lower(*node);
        visiting_.erase(id);
        if (index >= 0) built_[id] = index;
        return index;
    }

    std::vector<ImageStep> steps;
    std::string error;

private:
    const Graph &graph_;
    int frame_;
    Loader loader_;
    std::map<std::string, int> built_;
    std::set<std::string> visiting_;

    int fail(const std::string &id, const std::string &message) {
        if (error.empty()) error = id + ": " + message;
        return -1;
    }

    int source(const Node &node, const char *port) {
        const auto it = node.inputs.find(port);
        if (it == node.inputs.end()) return fail(node.id, std::string{"connect the '"} + port + "' input");
        return build(it->second);
    }

    int add(ImageOp op, int width, int height, int a = -1, int b = -1,
            std::array<float, 4> p = {}, std::array<float, 4> q = {},
            std::shared_ptr<const std::vector<float>> pixels = {}) {
        steps.push_back({op, width, height, a, b, p, q, std::move(pixels)});
        return static_cast<int>(steps.size()) - 1;
    }

    // Blur and Morphology are separable: one pass per enabled axis.
    int separable(ImageOp op, int input, int radius, int axes, bool erode = false) {
        if (radius == 0) return input;
        const int width = steps[input].width, height = steps[input].height;
        const auto r = static_cast<float>(radius);
        const auto e = erode ? 1.0f : 0.0f;
        int result = input;
        if (axes != 2) result = add(op, width, height, result, -1, {r, 1.0f, 0.0f, e});
        if (axes != 1) result = add(op, width, height, result, -1, {r, 0.0f, 1.0f, e});
        return result;
    }

    int lower(const Node &node) {
        const auto f = [&](const char *name) { return static_cast<float>(std::get<double>(node.params.at(name))); };
        const auto d = [&](const char *name) { return std::get<double>(node.params.at(name)); };
        const auto i = [&](const char *name) { return std::get<int>(node.params.at(name)); };
        const auto e = [&](const char *name) { return static_cast<float>(option_index(node, name)); };
        const auto &type = node.type;

        if (type == "Read") {
            const auto &text = std::get<std::string>(node.params.at("path"));
            if (text.empty()) return fail(node.id, "choose an image file");
            std::shared_ptr<const std::vector<float>> pixels;
            int width = 0, height = 0;
            std::string message;
            if (!loader_(frame_path(graph_, text, frame_), option_index(node, "encoding") == 1,
                         std::get<std::string>(node.params.at("layer")), pixels, width, height, message)) {
                return fail(node.id, message);
            }
            return add(ImageOp::Upload, width, height, -1, -1, {}, {}, std::move(pixels));
        }
        if (type == "Constant") {
            const auto &c = std::get<std::array<double, 3>>(node.params.at("color"));
            return add(ImageOp::Constant, i("width"), i("height"), -1, -1,
                       {float(c[0]), float(c[1]), float(c[2]), f("alpha")});
        }
        if (type == "Roto") {
            return add(ImageOp::Roto, i("width"), i("height"), -1, -1,
                       {f("center_x"), f("center_y"), f("radius_x"), f("radius_y")},
                       {e("shape"), f("feather"), std::get<bool>(node.params.at("invert")) ? 1.0f : 0.0f, 0.0f});
        }
        if (type == "CellularPattern") {
            return add(ImageOp::CellularPattern, i("width"), i("height"), -1, -1,
                       {f("cells"), float(i("seed")), f("jitter"), f("amplitude")},
                       {e("pattern"), float(i("octaves")), f("persistence"), e("metric")});
        }
        if (type == "FractalNoise") {
            return add(ImageOp::FractalNoise, i("width"), i("height"), -1, -1,
                       {f("frequency"), float(i("octaves")), f("persistence"), f("amplitude")},
                       {float(i("seed")), e("noise"), e("output"), e("basis")});
        }
        if (type == "Merge") {
            const int bg = source(node, "background");
            if (bg < 0) return -1;
            const int fg = source(node, "foreground");
            if (fg < 0) return -1;
            return add(ImageOp::Merge, std::max(steps[bg].width, steps[fg].width),
                       std::max(steps[bg].height, steps[fg].height), fg, bg, {e("operation"), f("mix"), 0.0f, 0.0f});
        }

        const int a = source(node, "in");
        if (a < 0) return -1;
        const int width = steps[a].width, height = steps[a].height;
        if (type == "Write") return a;
        if (type == "Grade") {
            const auto &gain = std::get<std::array<double, 3>>(node.params.at("gain"));
            return add(ImageOp::Grade, width, height, a, -1, {float(gain[0]), float(gain[1]), float(gain[2]), f("offset")},
                       {f("exposure"), f("gamma"), f("saturation"), 0.0f});
        }
        if (type == "Transform") {
            const double cx = (width - 1) / 2.0, cy = (height - 1) / 2.0;
            constexpr double degrees = 3.14159265358979323846 / 180.0;
            return add(ImageOp::Transform, width, height, a, -1,
                       {float(1.0 / d("scale_x")), float(1.0 / d("scale_y")), float(cx), float(cy)},
                       {float(cx + d("translate_x")), float(cy + d("translate_y")), float(d("rotate") * degrees), 0.0f});
        }
        if (type == "STMap") {
            const int map = source(node, "map");
            if (map < 0) return -1;
            return add(ImageOp::STMap, steps[map].width, steps[map].height, a, map);
        }
        if (type == "NoiseWarp") {
            // Without a map the kernel builds its own two-channel fractal map; b is a placeholder.
            const bool builtin = !node.inputs.count("map");
            const int map = builtin ? a : source(node, "map");
            if (map < 0) return -1;
            return add(ImageOp::NoiseWarp, width, height, a, map,
                       {f("strength"), f("frequency"), float(i("octaves")), f("persistence")},
                       {float(i("seed")), builtin ? 1.0f : 0.0f, e("basis"), 0.0f});
        }
        if (type == "Blur") return separable(ImageOp::Blur, a, i("radius"), option_index(node, "axes"));
        if (type == "Morphology") {
            return separable(ImageOp::Morphology, a, i("radius"), option_index(node, "axes"),
                             option_index(node, "operation") == 1);
        }
        if (type == "Sharpen") {
            const int blurred = node.inputs.count("blurred") ? source(node, "blurred")
                                                              : separable(ImageOp::Blur, a, i("radius"), 0);
            if (blurred < 0) return -1;
            return add(ImageOp::Sharpen, width, height, a, blurred, {f("amount"), 0.0f, 0.0f, 0.0f});
        }
        if (type == "Shuffle") {
            return add(ImageOp::Shuffle, width, height, a, -1, {e("red"), e("green"), e("blue"), e("alpha")});
        }
        if (type == "Copy") {
            const int b = source(node, "source");
            if (b < 0) return -1;
            return add(ImageOp::Copy, width, height, a, b, {e("source_channel"), e("target_channel"), 0.0f, 0.0f});
        }
        return fail(node.id, "unknown node type '" + type + "'");
    }
};

}// namespace

const std::vector<NodeSpec> &node_specs() {
    static const auto specs = make_specs();
    return specs;
}

const NodeSpec *find_node_spec(const std::string &type) {
    for (const auto &spec : node_specs()) {
        if (spec.type == type) return &spec;
    }
    return nullptr;
}

Node *Graph::find(const std::string &id) {
    for (auto &node : nodes) {
        if (node.id == id) return &node;
    }
    return nullptr;
}

const Node *Graph::find(const std::string &id) const {
    return const_cast<Graph *>(this)->find(id);
}

std::string Graph::add(const std::string &type, double x, double y) {
    const auto *spec = find_node_spec(type);
    if (!spec) return {};
    Node node;
    for (int n = 1;; ++n) {
        node.id = type + std::to_string(n);
        if (!find(node.id)) break;
    }
    node.type = type;
    node.x = x;
    node.y = y;
    for (const auto &param : spec->params) node.params[param.name] = param.value;
    nodes.push_back(std::move(node));
    return nodes.back().id;
}

void Graph::remove(const std::string &id) {
    const auto removed = id;// `id` may alias the node that is erased
    std::erase_if(nodes, [&](const Node &node) { return node.id == removed; });
    for (auto &node : nodes) {
        std::erase_if(node.inputs, [&](const auto &entry) { return entry.second == removed; });
    }
    if (output == removed) output.clear();
}

bool Graph::connect(const std::string &from, const std::string &to, const std::string &port) {
    auto *target = find(to);
    if (!target || !find(from)) return false;
    const auto *spec = find_node_spec(target->type);
    if (std::none_of(spec->inputs.begin(), spec->inputs.end(), [&](const PortSpec &p) { return p.name == port; })) return false;
    // The new edge closes a cycle if `to` is already upstream of `from`.
    std::vector<std::string> pending{from};
    std::set<std::string> seen;
    while (!pending.empty()) {
        auto id = std::move(pending.back());
        pending.pop_back();
        if (id == to) return false;
        if (!seen.insert(id).second) continue;
        if (const auto *node = find(id)) {
            for (const auto &[name, upstream] : node->inputs) pending.push_back(upstream);
        }
    }
    target->inputs[port] = from;
    return true;
}

bool Graph::load(const fs::path &path, std::string &error) {
    const auto name = path_to_utf8(path);
    std::ifstream stream{path, std::ios::binary};
    if (!stream) {
        error = name + ": cannot open the file";
        return false;
    }
    std::string text{std::istreambuf_iterator<char>{stream}, {}};
    yyjson_read_err parse_error{};
    std::unique_ptr<yyjson_doc, void (*)(yyjson_doc *)> doc{
        yyjson_read_opts(text.data(), text.size(), 0, nullptr, &parse_error),
        [](yyjson_doc *d) { yyjson_doc_free(d); }};
    if (!doc) {
        error = name + ": " + parse_error.msg;
        return false;
    }
    auto *root = yyjson_doc_get_root(doc.get());
    auto *version = yyjson_obj_get(root, "version");
    auto *list = yyjson_obj_get(root, "nodes");
    if (!yyjson_is_int(version) || yyjson_get_int(version) != 1 || !yyjson_is_arr(list)) {
        error = name + ": expected {\"version\": 1, \"nodes\": [...]}";
        return false;
    }
    Graph loaded;
    loaded.directory = fs::absolute(path).parent_path();
    size_t index, count;
    yyjson_val *entry;
    yyjson_arr_foreach(list, index, count, entry) {
        auto *id = yyjson_obj_get(entry, "id");
        auto *type = yyjson_obj_get(entry, "type");
        if (!yyjson_is_str(id) || !yyjson_is_str(type)) {
            error = name + ": every node needs a string 'id' and 'type'";
            return false;
        }
        Node node;
        node.id = yyjson_get_str(id);
        node.type = yyjson_get_str(type);
        const auto *spec = find_node_spec(node.type);
        if (!spec) {
            error = name + ": " + node.id + ": unknown node type '" + node.type + "'";
            return false;
        }
        if (node.id.empty() || loaded.find(node.id)) {
            error = name + ": node ids must be unique and not empty";
            return false;
        }
        if (auto *position = yyjson_obj_get(entry, "position"); yyjson_is_arr(position) && yyjson_arr_size(position) == 2) {
            node.x = yyjson_get_num(yyjson_arr_get(position, 0));
            node.y = yyjson_get_num(yyjson_arr_get(position, 1));
        }
        for (const auto &param : spec->params) node.params[param.name] = param.value;
        if (auto *params = yyjson_obj_get(entry, "params")) {
            size_t k, n;
            yyjson_val *key, *value;
            yyjson_obj_foreach(params, k, n, key, value) {
                const std::string param_name = yyjson_get_str(key);
                const auto it = std::find_if(spec->params.begin(), spec->params.end(),
                                             [&](const ParamSpec &p) { return p.name == param_name; });
                if (it == spec->params.end() || !parse_param(value, *it, node.params[param_name])) {
                    error = name + ": " + node.id + ": invalid parameter '" + param_name + "'";
                    return false;
                }
            }
        }
        loaded.nodes.push_back(std::move(node));
    }
    // Connections are resolved after every node exists, so file order is free.
    yyjson_arr_foreach(list, index, count, entry) {
        const std::string to = yyjson_get_str(yyjson_obj_get(entry, "id"));
        if (auto *inputs = yyjson_obj_get(entry, "inputs")) {
            size_t k, n;
            yyjson_val *key, *value;
            yyjson_obj_foreach(inputs, k, n, key, value) {
                if (!yyjson_is_str(value) || !loaded.connect(yyjson_get_str(value), to, yyjson_get_str(key))) {
                    error = name + ": " + to + ": invalid connection on input '" + yyjson_get_str(key) +
                            "' (unknown node, unknown port or a cycle)";
                    return false;
                }
            }
        }
    }
    if (auto *out = yyjson_obj_get(root, "output"); yyjson_is_str(out)) loaded.output = yyjson_get_str(out);
    if (!loaded.output.empty() && !loaded.find(loaded.output)) {
        error = name + ": output node '" + loaded.output + "' does not exist";
        return false;
    }
    *this = std::move(loaded);
    return true;
}

bool Graph::save(const fs::path &path, std::string &error) const {
    std::unique_ptr<yyjson_mut_doc, void (*)(yyjson_mut_doc *)> owner{
        yyjson_mut_doc_new(nullptr), [](yyjson_mut_doc *d) { yyjson_mut_doc_free(d); }};
    auto *doc = owner.get();
    auto *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_int(doc, root, "version", 1);
    yyjson_mut_obj_add_strcpy(doc, root, "output", output.c_str());
    auto *list = yyjson_mut_obj_add_arr(doc, root, "nodes");
    // File parameters are stored relative to the saved file when possible.
    const auto target = fs::absolute(path).parent_path();
    for (const auto &node : nodes) {
        auto *entry = yyjson_mut_arr_add_obj(doc, list);
        yyjson_mut_obj_add_strcpy(doc, entry, "id", node.id.c_str());
        yyjson_mut_obj_add_strcpy(doc, entry, "type", node.type.c_str());
        auto *position = yyjson_mut_obj_add_arr(doc, entry, "position");
        yyjson_mut_arr_add_int(doc, position, std::llround(node.x));
        yyjson_mut_arr_add_int(doc, position, std::llround(node.y));
        auto *params = yyjson_mut_obj_add_obj(doc, entry, "params");
        for (const auto &spec : find_node_spec(node.type)->params) {
            const auto &value = node.params.at(spec.name);
            auto *key = yyjson_mut_strcpy(doc, spec.name.c_str());
            yyjson_mut_val *json = nullptr;
            if (const auto *v = std::get_if<bool>(&value)) json = yyjson_mut_bool(doc, *v);
            else if (const auto *v = std::get_if<int>(&value)) json = yyjson_mut_int(doc, *v);
            else if (const auto *v = std::get_if<double>(&value)) json = yyjson_mut_real(doc, *v);
            else if (const auto *v = std::get_if<std::array<double, 3>>(&value)) json = yyjson_mut_arr_with_real(doc, v->data(), 3);
            else {
                auto text = std::get<std::string>(value);
                if (spec.kind == Kind::File && !text.empty()) {
                    auto resolved = path_from_utf8(text);
                    if (resolved.is_relative() && !directory.empty()) resolved = directory / resolved;
                    if (resolved.is_absolute()) {
                        const auto relative = resolved.lexically_normal().lexically_relative(target);
                        text = path_to_utf8(relative.empty() ? resolved : relative);
                    }
                }
                json = yyjson_mut_strcpy(doc, text.c_str());
            }
            yyjson_mut_obj_add(params, key, json);
        }
        if (!node.inputs.empty()) {
            auto *inputs = yyjson_mut_obj_add_obj(doc, entry, "inputs");
            for (const auto &[port, from] : node.inputs) {
                yyjson_mut_obj_add(inputs, yyjson_mut_strcpy(doc, port.c_str()), yyjson_mut_strcpy(doc, from.c_str()));
            }
        }
    }
    size_t size = 0;
    std::unique_ptr<char, void (*)(void *)> text{yyjson_mut_write(doc, YYJSON_WRITE_PRETTY_TWO_SPACES, &size), std::free};
    std::ofstream stream{path, std::ios::binary};
    if (text && stream) {
        stream.write(text.get(), static_cast<std::streamsize>(size));
        stream << '\n';
    }
    if (!text || !stream) {
        error = path_to_utf8(path) + ": cannot write the file";
        return false;
    }
    return true;
}

struct Evaluator::Impl {
    Compositor compositor;
    struct Cached {
        fs::file_time_type time;
        std::shared_ptr<const std::vector<float>> pixels;
        int width, height;
    };
    std::map<std::string, Cached> files;

    Impl(luisa::compute::Device &device, luisa::compute::Stream &stream) : compositor{device, stream} {}

    bool load(const fs::path &path, bool raw, const std::string &layer,
              std::shared_ptr<const std::vector<float>> &pixels, int &width, int &height, std::string &error) {
        std::error_code ec;
        const auto time = fs::last_write_time(path, ec);
        const auto key = path_to_utf8(path) + '\n' + (raw ? "raw\n" : "srgb\n") + layer;
        if (const auto it = files.find(key); !ec && it != files.end() && it->second.time == time) {
            pixels = it->second.pixels, width = it->second.width, height = it->second.height;
            return true;
        }
        auto decoded = std::make_shared<std::vector<float>>();
        if (!load_image(path, raw, layer, *decoded, width, height, error)) return false;
        pixels = std::move(decoded);
        files[key] = {time, pixels, width, height};
        return true;
    }
};

Evaluator::Evaluator(luisa::compute::Device &device, luisa::compute::Stream &stream)
    : impl_{std::make_unique<Impl>(device, stream)} {}

Evaluator::~Evaluator() = default;

bool Evaluator::evaluate(const Graph &graph, const std::string &id, int frame, GpuImage &output, std::string &error) {
    Plan plan{graph, frame, [this](auto &&...args) { return impl_->load(std::forward<decltype(args)>(args)...); }};
    const int target = plan.build(id);
    if (target < 0) {
        error = plan.error;
        return false;
    }
    return impl_->compositor.run(std::move(plan.steps), target, output, error);
}

bool Evaluator::write(const Graph &graph, const std::string &id, int frame, fs::path &path, std::string &error) {
    const auto *node = graph.find(id);
    if (!node || node->type != "Write") {
        error = id + ": not a Write node";
        return false;
    }
    const auto &text = std::get<std::string>(node->params.at("path"));
    if (text.empty()) {
        error = id + ": choose an output file";
        return false;
    }
    path = frame_path(graph, text, frame);
    for (const auto &other : graph.nodes) {
        if (other.type != "Read") continue;
        const auto &read = std::get<std::string>(other.params.at("path"));
        std::error_code ec;
        if (!read.empty() && fs::equivalent(frame_path(graph, read, frame), path, ec)) {
            error = id + ": refusing to overwrite the input of " + other.id;
            return false;
        }
    }
    GpuImage image;
    if (!evaluate(graph, id, frame, image, error)) return false;
    std::vector<float> rgba;
    impl_->compositor.download(image, rgba);
    return save_image(path, rgba, image.width, image.height,
                      std::get<std::string>(node->params.at("bit_depth")) == "16" ? 16 : 8, error);
}

void Evaluator::download(const GpuImage &image, std::vector<float> &rgba) {
    impl_->compositor.download(image, rgba);
}

}// namespace luisa_compositing
