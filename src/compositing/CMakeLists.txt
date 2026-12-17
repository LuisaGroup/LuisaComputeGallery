# GENERATED FILE - do not edit.
# Source of truth: scripts/gallery_targets.json
# Regenerate with: python scripts/gen_build.py

gallery_target(lc-compositing
    KIND static
    SOURCES "src/compositor.cpp" "src/graph.cpp" "src/image_file.cpp"
    DEPS lc-yyjson
    PUBLIC_INCLUDES "$GROUP/include"
    NO_HEADLESS_TEST
)
# cmake: Qt 6 through find_package (CMAKE_PREFIX_PATH). The editor is wired up for cmake only.
gallery_target(example_luisa_compositing
    SOURCES "app/main.cpp"
    QT_SOURCES "app/editor.cpp"
    DEPS lc-compositing lc-yyjson
    HEADLESS
    HEADLESS_ARGS --graph $ROOT/src/compositing/demos/merge_over.json --compare $ROOT/src/compositing/demos/reference/merge_over.png --graph $ROOT/src/compositing/demos/procedural_stone.json --compare $ROOT/src/compositing/demos/reference/procedural_stone.png --graph $ROOT/src/compositing/demos/stmap_lens.json --compare $ROOT/src/compositing/demos/reference/stmap_lens.png --graph $ROOT/src/compositing/demos/soft_matte.json --compare $ROOT/src/compositing/demos/reference/soft_matte.png --graph $ROOT/src/compositing/demos/channel_shuffle.json --compare $ROOT/src/compositing/demos/reference/channel_shuffle.png
    SKIP_BACKENDS hip metal vk
)
