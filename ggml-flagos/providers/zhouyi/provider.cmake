# Arm China Zhouyi X2 (CIX P1 / CD8180) provider, the core's side:
# Thin adapter over core/flagos-core-backend + C11 dlopen plugin loader.
# Links ZERO vendor SDKs into libggml-flagos.so.

set(FLAGOS_ZHOUYI_DIR "${CMAKE_CURRENT_LIST_DIR}")

if (NOT BUILD_SHARED_LIBS)
    message(FATAL_ERROR "FlagOS Zhouyi: needs BUILD_SHARED_LIBS=ON (the core loads libflagos-provider-zhouyi via dlopen)")
endif()

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_ZHOUYI_DIR}/core/flagos-zhouyi-plugin.h"
    "${FLAGOS_ZHOUYI_DIR}/core/flagos-zhouyi-loader.h"
    "${FLAGOS_ZHOUYI_DIR}/core/flagos-zhouyi-loader.cpp"
    "${FLAGOS_ZHOUYI_DIR}/core/flagos-zhouyi.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_ZHOUYI)
