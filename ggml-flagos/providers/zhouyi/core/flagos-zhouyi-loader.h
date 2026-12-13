#pragma once

#include "flagos-zhouyi-plugin.h"

#include <string>

struct zhouyi_plugin {
    void *                    handle = nullptr;
    const zhouyi_plugin_v1 *  table  = nullptr;
    std::string               path;
};

bool flagos_zhouyi_load_plugin(zhouyi_plugin * out, std::string * detail);
void flagos_zhouyi_unload_plugin(zhouyi_plugin * plugin);
