# Hexagon provider, the core's side: ggml devices over FlagMega's cDSP sessions. No Hexagon SDK here: the FastRPC
# transport is FlagMega's host library (libflagmega_hexagon_host.so), loaded with dlopen at probe time.

set(FLAGOS_HEXAGON_DIR "${CMAKE_CURRENT_LIST_DIR}")

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_HEXAGON_DIR}/core/flagos-hexagon.h"
    "${FLAGOS_HEXAGON_DIR}/core/flagos-hexagon.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_HEXAGON)
list(APPEND FLAGOS_PRIVATE_LIBRARIES ${CMAKE_DL_LIBS})
