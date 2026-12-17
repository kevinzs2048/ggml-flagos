# Hexagon provider, the core's side: ggml devices over FlagMega's cDSP sessions. No Hexagon SDK here: the FastRPC
# transport is FlagMega's host library (libflagmega_hexagon_host.so), loaded with dlopen at probe time.

set(FLAGOS_HEXAGON_DIR "${CMAKE_CURRENT_LIST_DIR}")

list(APPEND FLAGOS_SOURCES
    "${FLAGOS_HEXAGON_DIR}/core/flagos-hexagon.h"
    "${FLAGOS_HEXAGON_DIR}/core/flagos-hexagon.cpp")
list(APPEND FLAGOS_PRIVATE_DEFINITIONS GGML_FLAGOS_HAVE_HEXAGON)
list(APPEND FLAGOS_PRIVATE_LIBRARIES ${CMAKE_DL_LIBS})

# FlagMega runtime C API header (FlagMega/src/flagmega/runtime/native, flagmega_rt.h). Set, the provider uses its types
# and the compiler checks every entry point it binds against the header; unset, the provider keeps a copy of them.
set(FLAGMEGA_RT_INCLUDE_DIR "" CACHE PATH "Directory holding FlagMega's flagmega_rt.h")
if (FLAGMEGA_RT_INCLUDE_DIR)
    if (NOT EXISTS "${FLAGMEGA_RT_INCLUDE_DIR}/flagmega_rt.h")
        message(FATAL_ERROR "FLAGMEGA_RT_INCLUDE_DIR=${FLAGMEGA_RT_INCLUDE_DIR} holds no flagmega_rt.h")
    endif()
    list(APPEND FLAGOS_PRIVATE_INCLUDE_DIRS "${FLAGMEGA_RT_INCLUDE_DIR}")
endif()
