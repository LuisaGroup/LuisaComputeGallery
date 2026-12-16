#pragma once
// Qt Widgets editor for compositing graphs: node editor, property panel and a
// viewport that presents the selected node through a LuisaCompute swapchain.

#include <filesystem>

#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

int run_editor(int argc, char *argv[], luisa::compute::Device &device, luisa::compute::Stream &stream,
               const std::filesystem::path &graph);
