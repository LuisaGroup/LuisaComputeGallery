// No Q_OBJECT in this file: signals are connected to lambdas and events are handled
// by overrides, so neither build system needs moc.

#include "editor.h"

#include <cmath>
#include <functional>
#include <map>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QFileDialog>
#include <QFormLayout>
#include <QGraphicsItem>
#include <QGraphicsScene>
#include <QGraphicsSceneMouseEvent>
#include <QGraphicsView>
#include <QHBoxLayout>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMenu>
#include <QMenuBar>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QScreen>
#include <QScrollArea>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QStyleFactory>
#include <QTimer>
#include <QWheelEvent>
#include <QWindow>

#include <luisa/dsl/sugar.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/swapchain.h>

#include <luisa_compositing/graph.h>
#include <luisa_compositing/image_file.h>

using namespace luisa_compositing;
namespace lcc = luisa::compute;
namespace fs = std::filesystem;

namespace {

QString to_qt(const std::string &text) { return QString::fromUtf8(text.data(), static_cast<qsizetype>(text.size())); }
std::string from_qt(const QString &text) { return text.toUtf8().toStdString(); }

// ---------------------------------------------------------------- viewport

class Viewport : public QWindow {
public:
    Viewport(lcc::Device &device, lcc::Stream &stream) : device_{device}, stream_{stream} {
        lcc::Kernel2D kernel = [](lcc::BufferFloat4 source, lcc::Int2 size, lcc::ImageFloat target,
                                 lcc::Float2 origin, lcc::Float zoom) {
            auto xy = lcc::dispatch_id().xy();
            auto screen = lcc::make_float2(xy) + 0.5f;
            auto p = (screen - origin) / zoom;
            auto extent = lcc::make_float2(size);
            lcc::Float3 color = lcc::make_float3(0.012f);
            $if(lcc::all(p >= 0.0f) & lcc::all(p < extent)) {
                auto load = [&](lcc::Int2 at) {
                    auto c = lcc::clamp(at, lcc::make_int2(0), size - 1);
                    return source.read(lcc::cast<uint32_t>(c.y * size.x + c.x));
                };
                lcc::Float4 texel = lcc::make_float4(0.0f);
                $if(zoom > 1.0f) {
                    texel = load(lcc::make_int2(lcc::floor(p)));
                }
                $else {
                    auto q = p - 0.5f;
                    auto base = lcc::make_int2(lcc::floor(q));
                    auto t = q - lcc::floor(q);
                    texel = lcc::lerp(lcc::lerp(load(base), load(base + lcc::make_int2(1, 0)), t.x),
                                     lcc::lerp(load(base + lcc::make_int2(0, 1)), load(base + lcc::make_int2(1, 1)), t.x), t.y);
                };
                auto cell = lcc::make_int2(xy) / 12;
                auto board = lcc::select(0.055f, 0.10f, ((cell.x + cell.y) & 1) == 0);
                auto alpha = lcc::clamp(texel.w, 0.0f, 1.0f);
                // Premultiplied over the checkerboard, in linear light.
                color = lcc::clamp(texel.xyz() + board * (1.0f - alpha), 0.0f, 1.0f);
            };
            auto encoded = lcc::select(1.055f * lcc::pow(color, 1.0f / 2.4f) - 0.055f, 12.92f * color, color <= 0.0031308f);
            target.write(xy, lcc::make_float4(encoded, 1.0f));
        };
        shader_ = device_.compile(kernel);
    }

    ~Viewport() override { stream_ << lcc::synchronize(); }

    void show_image(GpuImage image) {
        stream_ << lcc::synchronize();
        const bool refit = image.width != image_.width || image.height != image_.height;
        image_ = std::move(image);
        fit_pending_ |= refit;
        dirty_ = true;
    }

    void clear_image() {
        stream_ << lcc::synchronize();
        image_ = {};
        dirty_ = true;
    }

    // Called from a timer: (re)creates the swapchain for the current size and presents when needed.
    void render() {
        if (!isExposed()) return;
        const auto scale = devicePixelRatio();
        const auto width = static_cast<uint32_t>(std::lround(QWindow::width() * scale));
        const auto height = static_cast<uint32_t>(std::lround(QWindow::height() * scale));
        if (width == 0 || height == 0) return;
        if (!swapchain_ || width != size_.x || height != size_.y) {
            stream_ << lcc::synchronize();
            swapchain_ = {};
            size_ = luisa::make_uint2(width, height);
            swapchain_ = device_.create_swapchain(
                stream_, lcc::SwapchainOption{.display = 0,
                                             .window = static_cast<uint64_t>(winId()),
                                             .size = size_,
                                             .wants_hdr = false,
                                             .wants_vsync = false,
                                             .back_buffer_count = 2});
            frame_ = device_.create_image<float>(lcc::PixelStorage::BYTE4, size_);
            dirty_ = true;
        }
        if (fit_pending_ && image_.width > 0) {
            fit();
            fit_pending_ = false;
        }
        if (!dirty_) return;
        dirty_ = false;
        if (!placeholder_) placeholder_ = device_.create_buffer<lcc::float4>(1);
        const bool has_image = image_.width > 0;
        const auto &source = has_image ? image_.pixels : placeholder_;
        stream_ << shader_(source, lcc::make_int2(image_.width, image_.height), frame_,
                           luisa::make_float2(origin_x_, origin_y_), zoom_)
                       .dispatch(size_)
                << swapchain_.present(frame_);
        stream_ << lcc::synchronize();
    }

protected:
    void exposeEvent(QExposeEvent *) override { dirty_ = true; }

    void mousePressEvent(QMouseEvent *event) override {
        drag_ = event->position();
        dragging_ = true;
    }

    void mouseReleaseEvent(QMouseEvent *) override { dragging_ = false; }

    void mouseMoveEvent(QMouseEvent *event) override {
        if (!dragging_) return;
        const auto delta = (event->position() - drag_) * devicePixelRatio();
        drag_ = event->position();
        origin_x_ += static_cast<float>(delta.x());
        origin_y_ += static_cast<float>(delta.y());
        dirty_ = true;
    }

    void mouseDoubleClickEvent(QMouseEvent *) override {
        fit();
        dirty_ = true;
    }

    void wheelEvent(QWheelEvent *event) override {
        const auto cursor = event->position() * devicePixelRatio();
        const auto factor = std::pow(1.2f, static_cast<float>(event->angleDelta().y()) / 120.0f);
        const auto zoom = std::clamp(zoom_ * factor, 0.02f, 128.0f);
        // Keep the pixel under the cursor where it is.
        origin_x_ = static_cast<float>(cursor.x()) - (static_cast<float>(cursor.x()) - origin_x_) * zoom / zoom_;
        origin_y_ = static_cast<float>(cursor.y()) - (static_cast<float>(cursor.y()) - origin_y_) * zoom / zoom_;
        zoom_ = zoom;
        dirty_ = true;
    }

private:
    lcc::Device &device_;
    lcc::Stream &stream_;
    lcc::Shader2D<lcc::Buffer<lcc::float4>, lcc::int2, lcc::Image<float>, lcc::float2, float> shader_;
    lcc::Swapchain swapchain_;
    lcc::Image<float> frame_;
    lcc::Buffer<lcc::float4> placeholder_;
    GpuImage image_;
    luisa::uint2 size_{};
    float origin_x_{}, origin_y_{}, zoom_{1.0f};
    bool dirty_{true}, dragging_{false}, fit_pending_{true};
    QPointF drag_;

    void fit() {
        if (image_.width == 0 || size_.x == 0) return;
        zoom_ = std::min(1.0f, 0.95f * std::min(float(size_.x) / image_.width, float(size_.y) / image_.height));
        origin_x_ = (size_.x - image_.width * zoom_) * 0.5f;
        origin_y_ = (size_.y - image_.height * zoom_) * 0.5f;
    }
};

// ---------------------------------------------------------------- node editor

constexpr qreal node_width = 156.0;
constexpr qreal node_height = 46.0;

QColor category_color(const std::string &category) {
    static const std::map<std::string, QColor> colors{
        {"Merge", {74, 110, 168}}, {"Grade", {156, 112, 62}}, {"Transform", {122, 92, 160}},
        {"Roto", {74, 138, 96}}, {"Blur", {172, 96, 88}}, {"Copy", {146, 138, 70}},
        {"Generate", {66, 134, 142}}, {"Read/Write", {108, 116, 128}}};
    const auto it = colors.find(category);
    return it == colors.end() ? QColor{100, 100, 100} : it->second;
}

QPointF input_port(const Node &node, size_t index, size_t count) {
    return {node.x + node_width * (index + 1.0) / (count + 1.0), node.y};
}

QPointF output_port(const Node &node) { return {node.x + node_width * 0.5, node.y + node_height}; }

QPainterPath wire_path(QPointF from, QPointF to) {
    QPainterPath path{from};
    const auto bend = std::max<qreal>(28.0, std::abs(to.y() - from.y()) * 0.4);
    path.cubicTo(from + QPointF{0, bend}, to - QPointF{0, bend}, to);
    return path;
}

// Draws the whole graph from the Graph model and edits it in place.
class GraphScene : public QGraphicsScene {
public:
    Graph graph;
    std::string selected;
    std::function<void()> selection_changed;
    std::function<void()> graph_changed;

    GraphScene() { setSceneRect(-4000, -4000, 8000, 8000); }

    void select(const std::string &id) {
        selected = id;
        update();
        if (selection_changed) selection_changed();
    }

    void delete_selected() {
        if (selected.empty()) return;
        graph.remove(selected);
        select({});
        if (graph_changed) graph_changed();
    }

protected:
    void drawBackground(QPainter *painter, const QRectF &rect) override {
        painter->fillRect(rect, QColor{34, 35, 38});
    }

    void drawForeground(QPainter *painter, const QRectF &) override {
        painter->setRenderHint(QPainter::Antialiasing);
        for (const auto &node : graph.nodes) {
            const auto *spec = find_node_spec(node.type);
            for (size_t i = 0; i < spec->inputs.size(); ++i) {
                const auto it = node.inputs.find(spec->inputs[i].name);
                if (it == node.inputs.end()) continue;
                if (const auto *from = graph.find(it->second)) {
                    painter->setPen(QPen{QColor{150, 155, 165}, 1.6});
                    painter->setBrush(Qt::NoBrush);
                    painter->drawPath(wire_path(output_port(*from), input_port(node, i, spec->inputs.size())));
                }
            }
        }
        if (!wire_from_.empty()) {
            if (const auto *from = graph.find(wire_from_)) {
                painter->setPen(QPen{QColor{240, 190, 90}, 1.6, Qt::DashLine});
                painter->setBrush(Qt::NoBrush);
                painter->drawPath(wire_path(output_port(*from), wire_end_));
            }
        }
        for (const auto &node : graph.nodes) {
            const auto *spec = find_node_spec(node.type);
            const QRectF body{node.x, node.y, node_width, node_height};
            const bool is_selected = node.id == selected;
            painter->setPen(QPen{is_selected ? QColor{240, 190, 90} : QColor{15, 15, 15}, is_selected ? 2.2 : 1.0});
            painter->setBrush(category_color(spec->category));
            painter->drawRoundedRect(body, 7, 7);
            QFont font = painter->font();
            font.setPixelSize(12);
            font.setBold(true);
            painter->setFont(font);
            painter->setPen(Qt::white);
            painter->drawText(body.adjusted(6, 7, -6, -20), Qt::AlignCenter, to_qt(node.type));
            font.setPixelSize(10);
            font.setBold(false);
            painter->setFont(font);
            painter->setPen(QColor{255, 255, 255, 170});
            painter->drawText(body.adjusted(6, 23, -6, -5), Qt::AlignCenter,
                              to_qt(node.id + (node.id == graph.output ? "  (output)" : "")));
            for (size_t i = 0; i < spec->inputs.size(); ++i) {
                const auto port = input_port(node, i, spec->inputs.size());
                painter->setPen(QPen{QColor{15, 15, 15}, 1.0});
                painter->setBrush(spec->inputs[i].optional ? QColor{150, 150, 150} : QColor{225, 225, 225});
                painter->drawEllipse(port, 5, 5);
                if (spec->inputs.size() > 1) {
                    font.setPixelSize(9);
                    painter->setFont(font);
                    painter->setPen(QColor{175, 178, 185});
                    painter->drawText(QRectF{port.x() - 45, port.y() - 19, 90, 12}, Qt::AlignCenter, to_qt(spec->inputs[i].name));
                }
            }
            painter->setPen(QPen{QColor{15, 15, 15}, 1.0});
            painter->setBrush(QColor{240, 190, 90});
            painter->drawEllipse(output_port(node), 5, 5);
        }
    }

    void mousePressEvent(QGraphicsSceneMouseEvent *event) override {
        if (event->button() != Qt::LeftButton) return;
        const auto at = event->scenePos();
        for (auto it = graph.nodes.rbegin(); it != graph.nodes.rend(); ++it) {
            auto &node = *it;
            if (QLineF{at, output_port(node)}.length() < 10) {
                wire_from_ = node.id;
                wire_end_ = at;
                return;
            }
            const auto *spec = find_node_spec(node.type);
            for (size_t i = 0; i < spec->inputs.size(); ++i) {
                if (QLineF{at, input_port(node, i, spec->inputs.size())}.length() >= 10) continue;
                // Dragging from a connected input picks the wire up again.
                const auto wire = node.inputs.find(spec->inputs[i].name);
                if (wire == node.inputs.end()) return;
                wire_from_ = wire->second;
                wire_end_ = at;
                node.inputs.erase(wire);
                if (graph_changed) graph_changed();
                update();
                return;
            }
            if (QRectF{node.x, node.y, node_width, node_height}.contains(at)) {
                dragging_ = node.id;
                drag_offset_ = at - QPointF{node.x, node.y};
                select(node.id);
                return;
            }
        }
        select({});
    }

    void mouseMoveEvent(QGraphicsSceneMouseEvent *event) override {
        if (!wire_from_.empty()) {
            wire_end_ = event->scenePos();
            update();
        } else if (auto *node = graph.find(dragging_)) {
            node->x = event->scenePos().x() - drag_offset_.x();
            node->y = event->scenePos().y() - drag_offset_.y();
            update();
        }
    }

    void mouseReleaseEvent(QGraphicsSceneMouseEvent *event) override {
        dragging_.clear();
        if (wire_from_.empty()) return;
        const auto at = event->scenePos();
        const auto from = std::move(wire_from_);
        wire_from_.clear();
        for (const auto &node : graph.nodes) {
            const auto *spec = find_node_spec(node.type);
            for (size_t i = 0; i < spec->inputs.size(); ++i) {
                if (QLineF{at, input_port(node, i, spec->inputs.size())}.length() < 14) {
                    if (graph.connect(from, node.id, spec->inputs[i].name) && graph_changed) graph_changed();
                    update();
                    return;
                }
            }
        }
        update();
    }

private:
    std::string wire_from_, dragging_;
    QPointF wire_end_, drag_offset_;
};

class GraphView : public QGraphicsView {
public:
    explicit GraphView(GraphScene *scene) : QGraphicsView{scene}, scene_{scene} {
        setRenderHint(QPainter::Antialiasing);
        setViewportUpdateMode(QGraphicsView::FullViewportUpdate);
        setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
        setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
        setVerticalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    }

    void frame_all() {
        if (scene_->graph.nodes.empty()) return;
        QRectF bounds;
        for (const auto &node : scene_->graph.nodes) bounds |= QRectF{node.x, node.y, node_width, node_height};
        resetTransform();
        bounds.adjust(-50, -40, 50, 40);
        const auto fit = std::min(viewport()->width() / bounds.width(), viewport()->height() / bounds.height());
        const auto zoom = std::min<qreal>(1.0, fit);
        scale(zoom, zoom);
        centerOn(bounds.center());
    }

protected:
    void wheelEvent(QWheelEvent *event) override {
        const auto factor = std::pow(1.15, event->angleDelta().y() / 120.0);
        scale(factor, factor);
    }

    void mousePressEvent(QMouseEvent *event) override {
        if (event->button() == Qt::MiddleButton) {
            panning_ = true;
            pan_from_ = event->position();
            return;
        }
        QGraphicsView::mousePressEvent(event);
    }

    void mouseMoveEvent(QMouseEvent *event) override {
        if (panning_) {
            const auto delta = (event->position() - pan_from_) / transform().m11();
            pan_from_ = event->position();
            const auto center = mapToScene(viewport()->rect().center());
            setTransformationAnchor(QGraphicsView::NoAnchor);
            centerOn(center - delta);
            setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
            return;
        }
        QGraphicsView::mouseMoveEvent(event);
    }

    void mouseReleaseEvent(QMouseEvent *event) override {
        if (event->button() == Qt::MiddleButton) {
            panning_ = false;
            return;
        }
        QGraphicsView::mouseReleaseEvent(event);
    }

    void keyPressEvent(QKeyEvent *event) override {
        if (event->key() == Qt::Key_Delete || event->key() == Qt::Key_Backspace) scene_->delete_selected();
        else if (event->key() == Qt::Key_F) frame_all();
        else QGraphicsView::keyPressEvent(event);
    }

    void contextMenuEvent(QContextMenuEvent *event) override {
        const auto at = mapToScene(event->pos());
        QMenu menu{this};
        std::map<std::string, QMenu *> categories;
        for (const auto &spec : node_specs()) {
            auto &submenu = categories[spec.category];
            if (!submenu) submenu = menu.addMenu(to_qt(spec.category));
            submenu->addAction(to_qt(spec.type), [this, type = spec.type, at] {
                const auto id = scene_->graph.add(type, at.x(), at.y());
                if (scene_->graph.output.empty()) scene_->graph.output = id;
                scene_->select(id);
                if (scene_->graph_changed) scene_->graph_changed();
            });
        }
        if (!scene_->selected.empty()) {
            menu.addSeparator();
            menu.addAction("Set as output", [this] {
                scene_->graph.output = scene_->selected;
                scene_->update();
            });
            menu.addAction("Delete", [this] { scene_->delete_selected(); });
        }
        menu.exec(event->globalPos());
    }

private:
    GraphScene *scene_;
    bool panning_{};
    QPointF pan_from_;
};

// ---------------------------------------------------------------- main window

class Editor : public QMainWindow {
public:
    Editor(lcc::Device &device, lcc::Stream &stream) : evaluator_{device, stream} {
        resize(1380, 900);
        viewport_ = new Viewport{device, stream};
        auto *container = QWidget::createWindowContainer(viewport_);
        container->setMinimumSize(200, 160);
        view_ = new GraphView{&scene_};

        auto *left = new QSplitter{Qt::Vertical};
        left->addWidget(container);
        left->addWidget(view_);
        left->setSizes({520, 380});
        panel_ = new QScrollArea;
        panel_->setWidgetResizable(true);
        panel_->setMinimumWidth(280);
        auto *root = new QSplitter{Qt::Horizontal};
        root->addWidget(left);
        root->addWidget(panel_);
        root->setSizes({1070, 310});
        root->setStretchFactor(0, 1);
        setCentralWidget(root);

        auto *file = menuBar()->addMenu("&File");
        file->addAction("&New", QKeySequence::New, [this] {
            scene_.graph = {};
            path_.clear();
            scene_.select({});
            changed();
        });
        file->addAction("&Open...", QKeySequence::Open, [this] {
            const auto name = QFileDialog::getOpenFileName(this, "Open graph", {}, "Graphs (*.json)");
            if (!name.isEmpty()) open(path_from_utf8(from_qt(name)));
        });
        file->addAction("&Save", QKeySequence::Save, [this] { save(false); });
        file->addAction("Save &As...", QKeySequence::SaveAs, [this] { save(true); });
        file->addSeparator();
        file->addAction("&Quit", QKeySequence::Quit, [this] { close(); });
        auto *add = menuBar()->addMenu("&Add");
        std::map<std::string, QMenu *> categories;
        for (const auto &spec : node_specs()) {
            auto &submenu = categories[spec.category];
            if (!submenu) submenu = add->addMenu(to_qt(spec.category));
            submenu->addAction(to_qt(spec.type), [this, type = spec.type] {
                const auto at = view_->mapToScene(view_->viewport()->rect().center());
                const auto id = scene_.graph.add(type, at.x() - node_width / 2, at.y() - node_height / 2);
                if (scene_.graph.output.empty()) scene_.graph.output = id;
                scene_.select(id);
                changed();
            });
        }

        scene_.selection_changed = [this] {
            rebuild_panel();
            schedule();
        };
        scene_.graph_changed = [this] { changed(); };

        debounce_.setSingleShot(true);
        debounce_.setInterval(30);
        QObject::connect(&debounce_, &QTimer::timeout, [this] { evaluate(); });
        ticker_.setInterval(15);
        QObject::connect(&ticker_, &QTimer::timeout, [this] {
            if (isVisible() && !isMinimized()) viewport_->render();
        });
        ticker_.start();
        rebuild_panel();
        update_title();
    }

    void open(const fs::path &path) {
        std::string error;
        if (!scene_.graph.load(path, error)) {
            statusBar()->showMessage(to_qt(error));
            return;
        }
        path_ = path;
        scene_.select(scene_.graph.output);
        update_title();
        QTimer::singleShot(0, [this] { view_->frame_all(); });
    }

private:
    GraphScene scene_;
    Evaluator evaluator_;
    Viewport *viewport_{};
    GraphView *view_{};
    QScrollArea *panel_{};
    QTimer debounce_, ticker_;
    fs::path path_;

    void update_title() {
        const auto name = path_.empty() ? std::string{"untitled"} : path_to_utf8(path_.filename());
        setWindowTitle(to_qt("Luisa Compositing - " + name));
    }

    void schedule() { debounce_.start(); }

    void changed() {
        scene_.update();
        update_title();
        schedule();
    }

    void save(bool choose) {
        auto path = path_;
        if (choose || path.empty()) {
            const auto name = QFileDialog::getSaveFileName(this, "Save graph", {}, "Graphs (*.json)");
            if (name.isEmpty()) return;
            path = path_from_utf8(from_qt(name));
        }
        std::string error;
        if (!scene_.graph.save(path, error)) {
            statusBar()->showMessage(to_qt(error));
            return;
        }
        // Reload so that relative file parameters refer to the new location.
        path_ = path;
        const auto selected = scene_.selected;
        if (scene_.graph.load(path, error)) scene_.select(selected);
        update_title();
        statusBar()->showMessage(to_qt("Saved " + path_to_utf8(path)));
    }

    void evaluate() {
        const auto id = scene_.selected.empty() ? scene_.graph.output : scene_.selected;
        if (id.empty()) {
            viewport_->clear_image();
            statusBar()->clearMessage();
            return;
        }
        GpuImage image;
        std::string error;
        const auto start = std::chrono::steady_clock::now();
        if (!evaluator_.evaluate(scene_.graph, id, 1, image, error)) {
            viewport_->clear_image();
            statusBar()->showMessage(to_qt(error));
            return;
        }
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        statusBar()->showMessage(QString{"%1   %2 x %3   %4 ms"}
                                     .arg(to_qt(id)).arg(image.width).arg(image.height).arg(ms, 0, 'f', 1));
        viewport_->show_image(std::move(image));
    }

    void set_param(const std::string &id, const std::string &name, ParamValue value) {
        if (auto *node = scene_.graph.find(id)) {
            node->params[name] = std::move(value);
            schedule();
        }
    }

    void rebuild_panel() {
        auto *content = new QWidget;
        auto *form = new QFormLayout{content};
        const auto *node = scene_.graph.find(scene_.selected);
        if (!node) {
            form->addRow(new QLabel{"Right-click the graph to add a node.\nDrag from an orange port to an input to connect.\nSelect a node to view and edit it."});
            panel_->setWidget(content);
            return;
        }
        const auto id = node->id;
        form->addRow(new QLabel{to_qt("<b>" + node->type + "</b>  " + id)});
        for (const auto &spec : find_node_spec(node->type)->params) {
            const auto &value = node->params.at(spec.name);
            const auto name = spec.name;
            auto label = to_qt(name);
            label.replace('_', ' ');
            switch (spec.kind) {
                case ParamSpec::Kind::Bool: {
                    auto *box = new QCheckBox;
                    box->setChecked(std::get<bool>(value));
                    QObject::connect(box, &QCheckBox::toggled, [this, id, name](bool v) { set_param(id, name, v); });
                    form->addRow(label, box);
                    break;
                }
                case ParamSpec::Kind::Int: {
                    auto *box = new QSpinBox;
                    box->setRange(static_cast<int>(spec.min), static_cast<int>(spec.max));
                    box->setValue(std::get<int>(value));
                    QObject::connect(box, &QSpinBox::valueChanged, [this, id, name](int v) { set_param(id, name, v); });
                    form->addRow(label, box);
                    break;
                }
                case ParamSpec::Kind::Float: {
                    auto *box = new QDoubleSpinBox;
                    box->setDecimals(3);
                    box->setRange(spec.min, spec.max);
                    box->setSingleStep(spec.step);
                    box->setValue(std::get<double>(value));
                    QObject::connect(box, &QDoubleSpinBox::valueChanged, [this, id, name](double v) { set_param(id, name, v); });
                    form->addRow(label, box);
                    break;
                }
                case ParamSpec::Kind::Float3: {
                    auto *row = new QWidget;
                    auto *layout = new QHBoxLayout{row};
                    layout->setContentsMargins(0, 0, 0, 0);
                    const auto current = std::get<std::array<double, 3>>(value);
                    for (size_t c = 0; c < 3; ++c) {
                        auto *box = new QDoubleSpinBox;
                        box->setDecimals(3);
                        box->setRange(spec.min, spec.max);
                        box->setSingleStep(spec.step);
                        box->setValue(current[c]);
                        QObject::connect(box, &QDoubleSpinBox::valueChanged, [this, id, name, c](double v) {
                            if (auto *target = scene_.graph.find(id)) {
                                std::get<std::array<double, 3>>(target->params[name])[c] = v;
                                schedule();
                            }
                        });
                        layout->addWidget(box);
                    }
                    form->addRow(label, row);
                    break;
                }
                case ParamSpec::Kind::Enum: {
                    auto *box = new QComboBox;
                    for (const auto &option : spec.options) box->addItem(to_qt(option));
                    box->setCurrentText(to_qt(std::get<std::string>(value)));
                    QObject::connect(box, &QComboBox::currentTextChanged, [this, id, name](const QString &v) { set_param(id, name, from_qt(v)); });
                    form->addRow(label, box);
                    break;
                }
                case ParamSpec::Kind::File: {
                    auto *row = new QWidget;
                    auto *layout = new QHBoxLayout{row};
                    layout->setContentsMargins(0, 0, 0, 0);
                    auto *edit = new QLineEdit{to_qt(std::get<std::string>(value))};
                    auto *browse = new QPushButton{"..."};
                    browse->setFixedWidth(30);
                    QObject::connect(edit, &QLineEdit::editingFinished, [this, id, name, edit] { set_param(id, name, from_qt(edit->text())); });
                    const bool saving = node->type == "Write";
                    QObject::connect(browse, &QPushButton::clicked, [this, id, name, edit, saving] {
                        const auto file = saving
                                              ? QFileDialog::getSaveFileName(this, "Output image", {}, "Images (*.png *.exr)")
                                              : QFileDialog::getOpenFileName(this, "Input image", {}, "Images (*.exr *.png *.jpg *.jpeg *.tga *.bmp)");
                        if (file.isEmpty()) return;
                        edit->setText(file);
                        set_param(id, name, from_qt(file));
                    });
                    layout->addWidget(edit);
                    layout->addWidget(browse);
                    form->addRow(label, row);
                    break;
                }
            }
        }
        if (node->type == "Write") {
            auto *render = new QPushButton{"Render"};
            QObject::connect(render, &QPushButton::clicked, [this, id] {
                fs::path written;
                std::string error;
                statusBar()->showMessage(evaluator_.write(scene_.graph, id, 1, written, error)
                                             ? to_qt("Wrote " + path_to_utf8(written))
                                             : to_qt(error));
            });
            form->addRow(render);
        }
        auto *output = new QPushButton{"Set as output"};
        QObject::connect(output, &QPushButton::clicked, [this, id] {
            scene_.graph.output = id;
            scene_.update();
        });
        form->addRow(output);
        panel_->setWidget(content);
    }
};

}// namespace

int run_editor(int argc, char *argv[], lcc::Device &device, lcc::Stream &stream, const fs::path &graph) {
    QApplication app{argc, argv};
    app.setStyle(QStyleFactory::create("Fusion"));
    QPalette palette{QColor{52, 54, 58}};
    palette.setColor(QPalette::Text, QColor{222, 222, 222});
    palette.setColor(QPalette::WindowText, QColor{222, 222, 222});
    palette.setColor(QPalette::ButtonText, QColor{222, 222, 222});
    palette.setColor(QPalette::Base, QColor{38, 39, 42});
    app.setPalette(palette);
    Editor editor{device, stream};
    if (!graph.empty()) editor.open(graph);
    editor.show();
    // Documentation helper: LUISA_COMPOSITING_SCREENSHOT=<file.png> saves the window and quits.
    if (const auto target = qEnvironmentVariable("LUISA_COMPOSITING_SCREENSHOT"); !target.isEmpty()) {
        editor.setWindowFlag(Qt::WindowStaysOnTopHint);
        editor.show();
        editor.raise();
        QTimer::singleShot(4000, [&editor, target] {
            const auto area = editor.geometry();
            auto *screen = editor.screen();
            const auto origin = screen->geometry().topLeft();
            screen->grabWindow(0, area.x() - origin.x(), area.y() - origin.y(), area.width(), area.height()).save(target);
            editor.close();
        });
    }
    return app.exec();
}
