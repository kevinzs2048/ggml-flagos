# Standalone Zhouyi X2 plugin (libflagos-provider-zhouyi.so) loaded via dlopen.
# Links zhouyi_sdk sources directly; zero vendor SDK symbols leak into libggml-flagos.so.

set(FLAGOS_ZHOUYI_SDK_DIR "/home/kevin/zhouyi-sdk" CACHE PATH "Path to zhouyi-sdk source directory")
option(FLAGOS_ZHOUYI_HOST_TEST_DEVICE "FlagOS Zhouyi: expose a host-test simulated Zhouyi X2 device when /dev/aipu is absent" OFF)

if (NOT EXISTS "${FLAGOS_ZHOUYI_SDK_DIR}/include/zhouyi_sdk.h")
    message(FATAL_ERROR "FlagOS Zhouyi: zhouyi_sdk.h not found at ${FLAGOS_ZHOUYI_SDK_DIR}; set -DFLAGOS_ZHOUYI_SDK_DIR=<path>")
endif()

add_library(flagos-provider-zhouyi SHARED
    "${FLAGOS_ZHOUYI_DIR}/plugin/flagos-zhouyi-plugin.cpp"
    "${FLAGOS_ZHOUYI_SDK_DIR}/src/zhouyi_dev.c"
    "${FLAGOS_ZHOUYI_SDK_DIR}/src/zhouyi_compiler.c"
    "${FLAGOS_ZHOUYI_SDK_DIR}/src/zhouyi_pack.c"
    "${FLAGOS_ZHOUYI_SDK_DIR}/src/zhouyi_ops.c")

target_include_directories(flagos-provider-zhouyi PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${FLAGOS_ZHOUYI_SDK_DIR}/include")

if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    target_compile_options(flagos-provider-zhouyi PRIVATE -march=armv8.6-a+dotprod+i8mm+fp16)
endif()

if (EXISTS "/usr/src/cix-drivers-dkms-0.2.1-3/npu/driver/armchina-npu/include/armchina_aipu.h")
    target_include_directories(flagos-provider-zhouyi PRIVATE
        "/usr/src/cix-drivers-dkms-0.2.1-3/npu/driver/armchina-npu/include")
endif()

target_compile_definitions(flagos-provider-zhouyi PRIVATE
    FLAGOS_ZHOUYI_DEFAULT_KERNEL_DIR="${FLAGOS_ZHOUYI_SDK_DIR}/kernels")

if (FLAGOS_ZHOUYI_HOST_TEST_DEVICE)
    target_compile_definitions(flagos-provider-zhouyi PRIVATE FLAGOS_ZHOUYI_HOST_SIM=1)
    message(STATUS "FlagOS: enabling Zhouyi X2 provider plugin with host-test simulator enabled")
else()
    target_compile_definitions(flagos-provider-zhouyi PRIVATE FLAGOS_ZHOUYI_HOST_SIM=0)
    message(STATUS "FlagOS: enabling Zhouyi X2 provider plugin (hardware /dev/aipu only)")
endif()

find_package(OpenMP QUIET)
target_link_libraries(flagos-provider-zhouyi PRIVATE ${CMAKE_DL_LIBS} m)
if (OpenMP_CXX_FOUND)
    target_link_libraries(flagos-provider-zhouyi PRIVATE OpenMP::OpenMP_CXX)
endif()

if (APPLE)
    set(FLAGOS_ZHOUYI_PLUGIN_INSTALL_RPATH "@loader_path")
else()
    set(FLAGOS_ZHOUYI_PLUGIN_INSTALL_RPATH "$ORIGIN")
endif()

set_target_properties(flagos-provider-zhouyi PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}
    INSTALL_RPATH "${FLAGOS_ZHOUYI_PLUGIN_INSTALL_RPATH}"
    INSTALL_RPATH_USE_LINK_PATH ON
    C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)

add_dependencies(ggml-flagos flagos-provider-zhouyi)

if (GGML_BACKEND_DL)
    if (GGML_BACKEND_DIR)
        install(TARGETS flagos-provider-zhouyi LIBRARY DESTINATION ${GGML_BACKEND_DIR})
    else()
        install(TARGETS flagos-provider-zhouyi LIBRARY DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
else()
    install(TARGETS flagos-provider-zhouyi LIBRARY)
endif()
