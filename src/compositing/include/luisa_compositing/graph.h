#pragma once
// Node graph: a JSON document of nodes, parameters and connections, and an
// evaluator that lowers the graph to Compositor steps in topological order.

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <luisa_compositing/compositor.h>

namespace luisa_compositing {

using ParamValue = std::variant<bool, int, double, std::array<double, 3>, std::string>;

struct ParamSpec {
    enum class Kind { Bool, Int, Float, Float3, Enum, File };
    Kind kind;
    std::string name;
    ParamValue value;// default
    double min{};
    double max{};
    double step{1.0};
    std::vector<std::string> options;// Enum
};

struct PortSpec {
    std::string name;
    bool optional{};
};

struct NodeSpec {
    std::string type;
    std::string category;
    std::vector<PortSpec> inputs;
    std::vector<ParamSpec> params;
};

const std::vector<NodeSpec> &node_specs();
const NodeSpec *find_node_spec(const std::string &type);

struct Node {
    std::string id;
    std::string type;
    double x{};// position in the node editor
    double y{};
    std::map<std::string, ParamValue> params; // every parameter of the type
    std::map<std::string, std::string> inputs;// port -> id of the upstream node
};

struct Graph {
    std::vector<Node> nodes;
    std::string output;             // id of the node whose image is the result
    std::filesystem::path directory;// relative file parameters resolve against this

    Node *find(const std::string &id);
    const Node *find(const std::string &id) const;
    // Appends a node with default parameters and a fresh id. Returns its id.
    std::string add(const std::string &type, double x, double y);
    void remove(const std::string &id);
    // Connects `from` to `port` of `to`. Refuses unknown ports and cycles.
    bool connect(const std::string &from, const std::string &to, const std::string &port);

    [[nodiscard]] bool load(const std::filesystem::path &path, std::string &error);
    [[nodiscard]] bool save(const std::filesystem::path &path, std::string &error) const;
};

class Evaluator {
public:
    Evaluator(luisa::compute::Device &device, luisa::compute::Stream &stream);
    ~Evaluator();

    // Leaves the output of node `id` in device memory.
    [[nodiscard]] bool evaluate(const Graph &graph, const std::string &id, int frame,
                                GpuImage &output, std::string &error);
    // Evaluates a Write node and saves its file. `path` receives the file that was written.
    [[nodiscard]] bool write(const Graph &graph, const std::string &id, int frame,
                             std::filesystem::path &path, std::string &error);
    void download(const GpuImage &image, std::vector<float> &rgba);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}// namespace luisa_compositing
