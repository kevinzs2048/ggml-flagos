#include "flagos-zhouyi-loader.h"
#include "core/flagos-core-loader.h"

bool flagos_zhouyi_load_plugin(zhouyi_plugin * out, std::string * detail) {
    if (out == nullptr) {
        return false;
    }
    *out = {};

    const std::string path =
        flagos_core_default_plugin_path("flagos-provider-zhouyi", "GGML_FLAGOS_ZHOUYI_PROVIDER_PATH");
    if (path.empty()) {
        if (detail != nullptr) {
            *detail = "could not determine path for libflagos-provider-zhouyi";
        }
        return false;
    }

    void * handle = nullptr;
    void * sym    = nullptr;
    if (flagos_core_dl_open(path.c_str(), FLAGOS_ZHOUYI_PLUGIN_ENTRY, &handle, &sym, detail) !=
        flagos_core_dl_status::ok) {
        return false;
    }

    auto entry = reinterpret_cast<flagos_zhouyi_plugin_entry_fn>(sym);
    const zhouyi_plugin_v1 * table = entry != nullptr ? entry() : nullptr;
    if (table == nullptr || table->api_version != FLAGOS_ZHOUYI_PLUGIN_API_VERSION ||
        table->struct_size < sizeof(zhouyi_plugin_v1)) {
        flagos_core_dl_close(handle);
        if (detail != nullptr) {
            *detail = "invalid zhouyi_plugin_v1 table or ABI version mismatch";
        }
        return false;
    }

    const flagos_core_table_member required[] = {
        { "device_count",        table->device_count        != nullptr },
        { "device_open",         table->device_open         != nullptr },
        { "device_close",        table->device_close        != nullptr },
        { "device_info",         table->device_info         != nullptr },
        { "device_memory",       table->device_memory       != nullptr },
        { "buffer_alloc",        table->buffer_alloc        != nullptr },
        { "buffer_alloc_weight", table->buffer_alloc_weight != nullptr },
        { "buffer_free",         table->buffer_free         != nullptr },
        { "buffer_base",         table->buffer_base         != nullptr },
        { "buffer_clear",        table->buffer_clear        != nullptr },
        { "mem_write",           table->mem_write           != nullptr },
        { "mem_read",            table->mem_read            != nullptr },
        { "mem_fill",            table->mem_fill            != nullptr },
        { "mem_copy_d2d",        table->mem_copy_d2d        != nullptr },
        { "packed_q8_0_bytes",   table->packed_q8_0_bytes   != nullptr },
        { "packed_q4_0_bytes",   table->packed_q4_0_bytes   != nullptr },
        { "packed_q4_k_bytes",   table->packed_q4_k_bytes   != nullptr },
        { "packed_q6_k_bytes",   table->packed_q6_k_bytes   != nullptr },
        { "pack_q8_0_from_ggml", table->pack_q8_0_from_ggml != nullptr },
        { "unpack_q8_0_to_ggml", table->unpack_q8_0_to_ggml != nullptr },
        { "pack_q4_0_from_ggml", table->pack_q4_0_from_ggml != nullptr },
        { "unpack_q4_0_to_ggml", table->unpack_q4_0_to_ggml != nullptr },
        { "pack_q4_k_from_ggml", table->pack_q4_k_from_ggml != nullptr },
        { "unpack_q4_k_to_ggml", table->unpack_q4_k_to_ggml != nullptr },
        { "pack_q6_k_from_ggml", table->pack_q6_k_from_ggml != nullptr },
        { "unpack_q6_k_to_ggml", table->unpack_q6_k_to_ggml != nullptr },
        { "stream_create",       table->stream_create       != nullptr },
        { "stream_destroy",      table->stream_destroy      != nullptr },
        { "stream_synchronize",  table->stream_synchronize  != nullptr },
        { "execute_op",          table->execute_op          != nullptr },
    };
    const char * missing = flagos_core_find_null_member(required, sizeof(required) / sizeof(required[0]));
    if (missing != nullptr) {
        flagos_core_dl_close(handle);
        if (detail != nullptr) {
            *detail = std::string("zhouyi plugin missing required function: ") + missing;
        }
        return false;
    }

    out->handle = handle;
    out->table  = table;
    out->path   = path;
    return true;
}

void flagos_zhouyi_unload_plugin(zhouyi_plugin * plugin) {
    if (plugin == nullptr) {
        return;
    }
    if (plugin->handle != nullptr) {
        flagos_core_dl_close(plugin->handle);
    }
    *plugin = {};
}
