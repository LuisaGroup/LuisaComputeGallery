-- Shared xmake helpers for the gallery targets.
--
-- The examples were moved here from LuisaCompute/examples; their build logic is
-- expressed once, in this file, and driven by the generated per-directory
-- xmake.lua files (see scripts/gen_build.py). The CMake mirror of these helpers
-- is cmake/gallery_examples.cmake - keep the two in sync.
--
-- Tokens accepted in `includes` / `sources` / `objcopy` paths:
--   $SRC    this repository's src/ directory (the examples root)
--   $LC     the LuisaCompute source tree (global LC_DIR)
--   $TESTS  this repository's tests/ directory
--   $GROUP  the directory of the generated script (default for relative paths)

if not GALLERY_ROOT then
    raise("gallery_build.lua must be included after GALLERY_ROOT is set by the root xmake.lua")
end
GALLERY_SRC_DIR = path.unix(path.join(GALLERY_ROOT, "src"))
GALLERY_TESTS_DIR = path.unix(path.join(GALLERY_ROOT, "tests"))

-- Resolve a path token to an absolute, forward-slash path.
function gallery_path(p, group_dir)
    local s = tostring(p)
    s = s:gsub("^%$SRC", GALLERY_SRC_DIR):gsub("^%$LC", LCPATH):gsub("^%$TESTS", GALLERY_TESTS_DIR)
    if s:find("%$GROUP") then
        s = s:gsub("%$GROUP", path.unix(group_dir or os.scriptdir()))
    end
    if not path.is_absolute(s) then
        s = path.join(group_dir or os.scriptdir(), s)
    end
    return path.unix(path.absolute(s))
end

-- Condition keys -> LuisaCompute xmake config options.
local gallery_condition_config = {
    gui = "lc_enable_gui",
    xir = "lc_enable_xir",
    dx = "lc_dx_backend",
    vk = "lc_vk_backend",
    cuda = "lc_cuda_backend",
    metal = "lc_metal_backend",
    clangcxx = "lc_enable_clangcxx",
    cuda_ext_lcub = "lc_cuda_ext_lcub",
    dx_cuda_interop = "lc_dx_cuda_interop",
    vk_cuda_interop = "lc_vk_cuda_interop",
    yyjson_xrepo = "lc_yyjson_use_xrepo",
    qwen_train = "gallery_enable_qwen_train",
    qwen_train_profile = "gallery_enable_qwen_train_profile",
    qwen4_benchmark = "gallery_enable_qwen4_benchmark",
 inkling2_benchmark = "gallery_enable_inkling2_benchmark",
}

function gallery_condition_holds(key)
    local config = gallery_condition_config[key]
    if not config then
        raise(string.format("unknown gallery target condition '%s'", key))
    end
    if key == "clangcxx" then
        -- the clang-cxx module is not usable in debug builds (LuisaCompute's
        -- examples/xmake.lua gates it the same way)
        return has_config(config) and not is_mode("debug")
    end
    return has_config(config)
end

-- At least one of the keys must hold (used by examples that run on any GPU
-- backend, e.g. example_dstorage).
function gallery_requirements_any_hold(requires)
    if not requires or #requires == 0 then
        return true
    end
    for _, key in ipairs(requires) do
        if gallery_condition_holds(key) then
            return true
        end
    end
    return false
end

function gallery_requirements_hold(requires)
    for _, key in ipairs(requires or {}) do
        if not gallery_condition_holds(key) then
            return false
        end
    end
    return true
end

local gallery_cmake_module_for_xmake = {
    ["lc-core"] = "luisa-compute-core",
    ["lc-runtime"] = "luisa-compute-runtime",
    ["lc-dsl"] = "luisa-compute-dsl",
    ["lc-vstl"] = "luisa-compute-vstl",
    ["lc-tile"] = "luisa-compute-tile",
    ["lc-gui"] = "luisa-compute-gui",
    ["lc-coro"] = "luisa-compute-coro",
    ["lc-osl"] = "luisa-compute-osl",
    ["lc-clangcxx"] = "luisa-compute-clangcxx",
    ["lc-yyjson"] = "luisa-compute-yyjson",
    ["stb-image"] = "luisa-compute-ext-stb-interface",
    ["lc-compute-cuda-ext-lcub"] = "luisa-compute-cuda-ext-lcub",
}

-- gallery_module(name) -> the CMake name of a LuisaCompute module (mirror of the
-- generator's mapping, kept here for hand written targets).
function gallery_module(name)
    return gallery_cmake_module_for_xmake[name] or name
end

-- ---------------------------------------------------------------------------
-- gallery_target(name, options)
--
-- options:
--   kind             "binary" (default) | "static" | "shared" | "interface"
--   group            IDE / `xmake build -g <group>` solution group (optional)
--   sources          list of source files (required)
--   exclude_sources  list of sources to drop again (glob collisions, e.g. the
--                    example_*.cpp entry points inside a library glob)
--   headers          list of header files (installed/listed, optional)
--   deps             extra LuisaCompute/gallery target dependencies
--   public_deps      deps that consumers inherit (static libraries export them)
--   includes         extra include directories (tokens above), private
--   public_includes  include directories every consumer inherits
--   defines          list of strings, or {value = "X", when = "<condition key>"}
--   public_defines   same shape, exported to every consumer (ABI-critical
--                    defines have to be identical in the library and in the
--                    binaries/tests that link it, otherwise class layouts drift)
--   syslibs          system libraries; a string or {lib = "ws2_32", plat = "windows"}
--   requires         condition keys, all of which must hold for the target to exist
--   gui_dep          true -> link lc-gui and define LUISA_ENABLE_GUI
--   objcopy          list of {file = "<path>", ext = ".dat", define = "LUISA_BIN_2_OBJ"}
--   batch_size       unity-build batch size forwarded to _config_project()
--   cxx_standard/compute_control/etc: forwarded to _config_project()
-- ---------------------------------------------------------------------------
function gallery_target(name, options)
    options = options or {}
    if not gallery_requirements_hold(options.requires) then
        return
    end
    if not gallery_requirements_any_hold(options.requires_any) then
        return
    end
    local group_dir = options.group_dir or os.scriptdir()
    local kind = options.kind or "binary"
    -- Archives are never linked: only real link steps need the backend shims and
    -- the runtime helper executables (luisa_nvrtc / luisa_cuda_tile_compiler).
    -- Attaching them to a static library with {links = false} used to poison
    -- xmake's link-order graph for every consumer of the archive.
    local links = kind ~= "static" and kind ~= "interface"
    target(name)
    if options.group then
        set_group(options.group)
    end
    if links then
        add_deps("lc-backends-dummy", {inherit = false})
    end
    local project_config = {
        project_kind = (kind == "binary") and "binary" or kind,
        batch_size = options.batch_size,
    }
    if options.exception then project_config.enable_exception = true end
    if options.cxx_standard then project_config.cxx_standard = options.cxx_standard end
    _config_project(project_config)

    local sources = {}
    for _, src in ipairs(options.sources or {}) do
        table.insert(sources, gallery_path(src, group_dir))
    end
    add_files(sources)
    if options.exclude_sources and #options.exclude_sources > 0 then
        local excluded = {}
        for _, src in ipairs(options.exclude_sources) do
            table.insert(excluded, gallery_path(src, group_dir))
        end
        remove_files(excluded)
    end
    if options.headers and #options.headers > 0 then
        local headers = {}
        for _, h in ipairs(options.headers) do
            table.insert(headers, gallery_path(h, group_dir))
        end
        add_headerfiles(headers)
    end

    -- include paths every example expects: "common/xxx.h" from src/, plus the
    -- test support headers and image writers that stayed in LuisaCompute.
    add_includedirs(GALLERY_SRC_DIR, {public = true})
    add_includedirs(path.join(LCPATH, "src/tests"), path.join(LCPATH, "src/tests/common"))
    for _, inc in ipairs(options.includes or {}) do
        -- lc_yyjson_use_xrepo=y means yyjson comes from the xrepo package and
        -- the bundled header tree does not exist; the package's own include dir
        -- is already on the search path.
        local bundled_yyjson = tostring(inc):find("src/ext/yyjson/src", 1, true) ~= nil
        if not (bundled_yyjson and has_config("lc_yyjson_use_xrepo")) then
            add_includedirs(gallery_path(inc, group_dir))
        end
    end
    -- Exported include roots: a static library that owns a header tree (e.g.
    -- lc-inference-common -> src/inference/**) publishes it once here instead of
    -- making every consumer copy the same three paths.
    for _, inc in ipairs(options.public_includes or {}) do
        add_includedirs(gallery_path(inc, group_dir), {public = true})
    end

    add_deps("lc-runtime", "lc-dsl", "lc-vstl", "stb-image")
    if has_config("lc_enable_gui") and links then
        -- LuisaCompute's example_proj links the GUI module for every example
        -- when it is available; only the gui_dep ones get LUISA_ENABLE_GUI.
        -- Headless static libraries stay GUI-free so the archive does not drag
        -- ImGui/GLFW into every consumer.
        add_deps("lc-gui")
    end
    if options.gui_dep and has_config("lc_enable_gui") then
        add_defines("LUISA_ENABLE_GUI")
    end
    local function add_gallery_dep(dep, is_public)
        local opt = is_public and {public = true} or nil
        if dep == "lc-yyjson" and has_config("lc_yyjson_use_xrepo") then
            -- the xrepo build replaces the bundled lc-yyjson module entirely
            if opt then
                add_packages("yyjson", opt)
            else
                add_packages("yyjson")
            end
        else
            if opt then
                add_deps(dep, opt)
            else
                add_deps(dep)
            end
        end
    end
    for _, dep in ipairs(options.deps or {}) do
        add_gallery_dep(dep, false)
    end
    -- Exported dependencies (lc-inference-common, lc-inference-qwen3_5, ...):
    -- xmake adds them to the link line of every consumer of the archive, and the
    -- consumers inherit the targets' public include dirs and defines.
    for _, dep in ipairs(options.public_deps or {}) do
        add_gallery_dep(dep, true)
    end
    -- Runtime helper executables that LuisaCompute loads from the binary
    -- directory (luisa_nvrtc.exe JIT-compiles CUDA shaders). Building them as a
    -- build-time-only dependency keeps `xmake build <example>` self-contained.
    -- Static archives never link, so they do not own these helpers.
    if links and has_config("lc_cuda_backend") then
        add_deps("lc-nvrtc", {inherit = false, links = false})
        -- Native CUDA Tile IR (CUDA 13.4+): luisa-backend-cuda runs
        -- luisa_cuda_tile_compiler from its own directory, so it has to sit next
        -- to the backend binary - same wiring as luisa_nvrtc above. On toolkits
        -- without the Tile toolchain the LuisaCompute target degrades to a phony
        -- no-op target (src/backends/cuda/xmake.lua), so the dependency is safe
        -- to declare unconditionally.
        add_deps("lc-cuda-tile-compiler", {inherit = false, links = false})
    end

    local function gallery_define_value(define)
        return define:gsub("%$LC", LCPATH):gsub("%$SRC", GALLERY_SRC_DIR):gsub("%$TESTS", GALLERY_TESTS_DIR)
    end

    for _, define in ipairs(options.defines or {}) do
        if type(define) == "table" then
            if not define.when or gallery_condition_holds(define.when) then
                add_defines(gallery_define_value(define.value))
            end
        else
            add_defines(gallery_define_value(define))
        end
    end
    -- ABI-affecting defines (QWEN4_ENABLE_BENCHMARK, QWEN_TRAIN_ENABLE_PROFILE)
    -- change the layout of a class the library exports, so they must reach every
    -- consumer unchanged; exporting them here removes the manual copy-paste from
    -- tests/xmake.lua and its CMake mirror.
    for _, define in ipairs(options.public_defines or {}) do
        if type(define) == "table" then
            if not define.when or gallery_condition_holds(define.when) then
                add_defines(gallery_define_value(define.value), {public = true})
            end
        else
            add_defines(gallery_define_value(define), {public = true})
        end
    end

    for _, lib in ipairs(options.syslibs or {}) do
        -- Platform guard: {lib = "ws2_32", plat = "windows"} is added only on
        -- that platform, so a Windows-only socket library never breaks a
        -- Linux/macOS link.
        if type(lib) == "table" then
            if not lib.plat or is_plat(lib.plat) then
                add_syslinks(lib.lib)
            end
        else
            add_syslinks(lib)
        end
    end

    for _, obj in ipairs(options.objcopy or {}) do
        add_rules("utils.bin2obj", {extensions = {obj.ext or ".dat"}})
        add_files(gallery_path(obj.file, group_dir))
        if obj.define then add_defines(obj.define) end
    end

    -- Dependency targets publish LuisaCompute's default C++20 language flag.
    -- Re-append an explicitly requested newer standard after those dependencies
    -- so MSVC does not silently compile a cxx23 gallery target as C++20.
    if options.cxx_standard == "cxx23" then
        if is_plat("windows") then
            add_cxflags("-std:c++23preview", {tools = {"cl", "clang_cl"}})
        else
            add_cxflags("-std=c++23", {tools = {"clang", "gcc"}})
        end
    end

    target_end()
end

-- gallery_example(name, options) -- alias used by the generated scripts.
function gallery_example(name, options)
    gallery_target(name, options)
end

-- gallery_test(name, options) -- the test counterpart (tests/ directory).
-- Identical target shape; xmake has no ctest-style registration here, the
-- binaries are run by scripts/headless_smoke.py or by hand.
function gallery_test(name, options)
    options = options or {}
    options.requires = options.requires
    gallery_target(name, options)
end
