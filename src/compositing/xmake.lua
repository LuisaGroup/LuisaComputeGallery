-- GENERATED FILE - do not edit.
-- Source of truth: scripts/gallery_targets.json
-- Regenerate with: python scripts/gen_build.py

gallery_example("lc-compositing", {kind = "static", sources = {"src/compositor.cpp", "src/graph.cpp", "src/image_file.cpp"}, deps = {"lc-yyjson"}, public_includes = {"$GROUP/include"}})
-- cmake: Qt 6 through find_package (CMAKE_PREFIX_PATH). The editor is wired up for cmake only.
gallery_example("example_luisa_compositing", {sources = {"app/main.cpp"}, deps = {"lc-compositing", "lc-yyjson"}, qt_sources = {"app/editor.cpp"}})
