#include "ggml-xdna.h"

#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#if defined(GGML_XDNA_RUNTIME_TRACE)
#include "ggml-impl.h"
#endif
#include "ggml-xdna-sha256.h"
#include "b1_gate.h"      // the B1 route's gate, shared with its self-test
#include "b1_dispatch.h"
#include "b1_repack.h"   // undo ggmls Q4_K repack, when the weights buffer is the repack one  // and its XRT dispatch; nothing opens until GGML_XDNA_B1 is set

#ifdef _WIN32
#include <windows.h>
#endif
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <set>
#include <string>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <thread>

#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <chrono>
#include <unordered_map>
#include <atomic>
#include <map>
#include <mutex>
#include <stdlib.h>   // _set_invalid_parameter_handler

#if !defined(_WIN32)
#include <unistd.h>
#endif
#include "ggml-xdna-internal.h"
#include "ggml-xdna-init-params.h"
#include "ggml-xdna-ffn-dispatch.h"
#include <cmath>
#include "ggml-xdna-q8-0.h"
#include "ggml-xdna-q8-g64.h"
#include "ggml-xdna-device-open.h"
#include "ggml-xdna-submission-budget.h"

#define GGML_XDNA_DIAG_ONLY(...) ((void) 0);

// Bound submitted ERT waits; a non-COMPLETED state propagates as failure, never fallback.
static constexpr std::chrono::milliseconds GGML_XDNA_ERT_WAIT_LIMIT{5000};

// XRT leaves timed-out runs submitted; abort synchronously before releasing them.
static ert_cmd_state ggml_backend_xdna_wait_run(
        xrt::run & run, const std::chrono::milliseconds & timeout) {
    ert_cmd_state state;
    try {
        state = run.wait(timeout);
    } catch (...) {
        (void) run.abort();
        throw;
    }
    if (state == ERT_CMD_STATE_TIMEOUT) {
        (void) run.abort();
    }
    return state;
}


#if defined(GGML_XDNA_RUNTIME_TRACE)
struct ggml_backend_xdna_runtime_trace_node {
    uint64_t graph_id;
    int node_index;
    uint64_t scheduler_graph_id;
    uint64_t scheduler_split_id;
    uint64_t scheduler_dispatch_id;
    int global_node_index;
    int local_split_node_index;
    int split_global_node_start;
    int split_global_node_end_exclusive;
    const char * node_name;
    const char * ggml_op;
    int64_t m;
    int64_t k;
    int64_t rhs;
};

static std::atomic<uint64_t> ggml_backend_xdna_runtime_trace_graph_id{1};
static std::atomic<uint64_t> ggml_backend_xdna_runtime_trace_submission_id{1};
static std::mutex ggml_backend_xdna_runtime_trace_mutex;

static bool ggml_backend_xdna_runtime_trace_enabled() noexcept {
    const char * value = std::getenv("GGML_XDNA_RUNTIME_TRACE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

static uint64_t ggml_backend_xdna_runtime_trace_allocate_id(std::atomic<uint64_t> & counter) noexcept {
    uint64_t current = counter.load(std::memory_order_relaxed);
    while (current != 0 && current != UINT64_MAX) {
        if (counter.compare_exchange_weak(current, current + 1, std::memory_order_relaxed)) {
            return current;
        }
    }
    return 0;
}

static uint64_t ggml_backend_xdna_runtime_trace_next_graph_id() noexcept {
    return ggml_backend_xdna_runtime_trace_allocate_id(ggml_backend_xdna_runtime_trace_graph_id);
}

static uint64_t ggml_backend_xdna_runtime_trace_next_submission_id() noexcept {
    return ggml_backend_xdna_runtime_trace_allocate_id(ggml_backend_xdna_runtime_trace_submission_id);
}

static void ggml_backend_xdna_runtime_trace_json_string(std::string & out, const char * value) {
    if (value == nullptr) {
        out += "null";
        return;
    }
    static constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(value); *p != 0; ++p) {
        switch (*p) {
            case '"':
            case '\\':
                out.push_back('\\');
                out.push_back(static_cast<char>(*p));
                break;
            case '\b': out.push_back('\\'); out.push_back('b'); break;
            case '\f': out.push_back('\\'); out.push_back('f'); break;
            case '\n': out.push_back('\\'); out.push_back('n'); break;
            case '\r': out.push_back('\\'); out.push_back('r'); break;
            case '\t': out.push_back('\\'); out.push_back('t'); break;
            default:
                if (*p < 0x20) {
                    out.push_back('\\'); out.push_back('u'); out.push_back('0'); out.push_back('0');
                    out.push_back(hex[*p >> 4]); out.push_back(hex[*p & 0x0f]);
                } else {
                    out.push_back(static_cast<char>(*p));
                }
        }
    }
    out.push_back('"');
}

static void ggml_backend_xdna_runtime_trace_field(
        std::string & out, const char * name, const char * value) {
    ggml_backend_xdna_runtime_trace_json_string(out, name);
    out.push_back(':');
    ggml_backend_xdna_runtime_trace_json_string(out, value);
}

static void ggml_backend_xdna_runtime_trace_number(
        std::string & out, const char * name, uint64_t value) {
    ggml_backend_xdna_runtime_trace_json_string(out, name);
    out.push_back(':');
    out += std::to_string(value);
}
static void ggml_backend_xdna_runtime_trace_nullable_number(
        std::string & out, const char * name, uint64_t value, bool present) {
    ggml_backend_xdna_runtime_trace_json_string(out, name);
    out.push_back(':');
    out += present ? std::to_string(value) : "null";
}

static void ggml_backend_xdna_scheduler_trace_node_event(
        const ggml_backend_sched_trace_context * context, uint64_t trace_graph_id,
        int trace_node_index, const ggml_tensor * node) noexcept {
    try {
        std::string line = "{\"schema\":\"ggml-xdna-scheduler-trace-v1\",\"event\":\"XDNA_NODE_EXECUTE\"";
        line.push_back(',');
        const bool joined = context != nullptr;
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_graph_id", joined ? context->scheduler_graph_id : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_split_id", joined ? context->scheduler_split_id : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_dispatch_id", joined ? context->scheduler_dispatch_id : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "global_node_index", joined ? static_cast<uint64_t>(context->global_node_index_base + trace_node_index) : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "local_split_node_index", joined ? static_cast<uint64_t>(context->local_split_node_index_base + trace_node_index) : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "split_global_node_start", joined ? static_cast<uint64_t>(context->split_global_node_start) : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "split_global_node_end_exclusive", joined ? static_cast<uint64_t>(context->split_global_node_end_exclusive) : 0, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "trace_graph_id", trace_graph_id); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "trace_node_index", static_cast<uint64_t>(trace_node_index)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "node_name", ggml_get_name(node)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "ggml_op", ggml_op_name(node->op)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "backend", "XDNA");
        line.push_back('}');
        ggml_backend_sched_trace_emit_json(line.c_str());
    } catch (...) {
        // Trace allocation or I/O failure must not change XDNA execution semantics.
    }
}

static void ggml_backend_xdna_scheduler_trace_submission_event(
        const ggml_backend_xdna_runtime_trace_node & node, uint64_t submission_id,
        const char * kernel_name, const char * path, int64_t row_index) noexcept {
    try {
        std::string line = "{\"schema\":\"ggml-xdna-scheduler-trace-v1\",\"event\":\"XDNA_SUBMISSION_LINK\"";
        line.push_back(',');
        const bool joined = node.scheduler_graph_id != 0 && node.scheduler_split_id != 0 && node.scheduler_dispatch_id != 0;
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_graph_id", node.scheduler_graph_id, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_split_id", node.scheduler_split_id, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "scheduler_dispatch_id", node.scheduler_dispatch_id, joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "global_node_index", static_cast<uint64_t>(node.global_node_index), joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "local_split_node_index", static_cast<uint64_t>(node.local_split_node_index), joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "split_global_node_start", static_cast<uint64_t>(node.split_global_node_start), joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "split_global_node_end_exclusive", static_cast<uint64_t>(node.split_global_node_end_exclusive), joined); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "trace_graph_id", node.graph_id); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "trace_node_index", static_cast<uint64_t>(node.node_index)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "submission_id", submission_id); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "node_name", node.node_name); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "ggml_op", node.ggml_op); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "backend", "XDNA"); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "M", static_cast<uint64_t>(node.m)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "K", static_cast<uint64_t>(node.k)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "RHS", static_cast<uint64_t>(node.rhs)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "kernel_name", kernel_name); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "path", path); line.push_back(',');
        ggml_backend_xdna_runtime_trace_nullable_number(line, "row_index", row_index < 0 ? 0 : static_cast<uint64_t>(row_index), row_index >= 0);
        line.push_back('}');
        ggml_backend_sched_trace_emit_json(line.c_str());
    } catch (...) {
        // Trace allocation or I/O failure must not change XRT execution semantics.
    }
}


static void ggml_backend_xdna_runtime_trace_event(
        const ggml_backend_xdna_runtime_trace_node & node, uint64_t submission_id,
        const char * kernel_name, const char * path, int64_t row_index,
        const char * event, const char * xrt_state = nullptr, const char * error = nullptr) noexcept {
    if (node.graph_id == 0 || submission_id == 0) {
        return;
    }
    if (std::strcmp(event, "KERNEL_CALL_ENTER") == 0) {
        ggml_backend_xdna_scheduler_trace_submission_event(node, submission_id, kernel_name, path, row_index);
    }
    try {
        std::lock_guard<std::mutex> lock(ggml_backend_xdna_runtime_trace_mutex);
        const uint64_t timestamp = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        std::string line;
        line.reserve(640);
        line.push_back('{');
        ggml_backend_xdna_runtime_trace_field(line, "schema", "ggml-xdna-runtime-trace-v1"); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "graph_id", node.graph_id); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "node_index", static_cast<uint64_t>(node.node_index)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "node_name", node.node_name); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "ggml_op", node.ggml_op); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "backend", "XDNA"); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "M", static_cast<uint64_t>(node.m)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "K", static_cast<uint64_t>(node.k)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "RHS", static_cast<uint64_t>(node.rhs)); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "submission_id", submission_id); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "kernel_name", kernel_name); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "path", path); line.push_back(',');
        ggml_backend_xdna_runtime_trace_json_string(line, "row_index"); line.push_back(':');
        line += row_index < 0 ? "null" : std::to_string(row_index); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "event", event); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "xrt_state", xrt_state); line.push_back(',');
        ggml_backend_xdna_runtime_trace_field(line, "error", error); line.push_back(',');
        ggml_backend_xdna_runtime_trace_number(line, "monotonic_timestamp_ns", timestamp);
        line.push_back('}');
        ggml_backend_sched_trace_emit_json(line.c_str());
    } catch (...) {
        // Trace allocation or I/O failure must not change XRT execution semantics.
    }
}

static const char * ggml_backend_xdna_runtime_trace_state_name(ert_cmd_state state) noexcept {
    switch (state) {
        case ERT_CMD_STATE_NEW: return "ERT_CMD_STATE_NEW";
        case ERT_CMD_STATE_QUEUED: return "ERT_CMD_STATE_QUEUED";
        case ERT_CMD_STATE_RUNNING: return "ERT_CMD_STATE_RUNNING";
        case ERT_CMD_STATE_COMPLETED: return "ERT_CMD_STATE_COMPLETED";
        case ERT_CMD_STATE_ERROR: return "ERT_CMD_STATE_ERROR";
        case ERT_CMD_STATE_ABORT: return "ERT_CMD_STATE_ABORT";
        case ERT_CMD_STATE_SUBMITTED: return "ERT_CMD_STATE_SUBMITTED";
        case ERT_CMD_STATE_TIMEOUT: return "ERT_CMD_STATE_TIMEOUT";
        case ERT_CMD_STATE_NORESPONSE: return "ERT_CMD_STATE_NORESPONSE";
        case ERT_CMD_STATE_SKERROR: return "ERT_CMD_STATE_SKERROR";
        case ERT_CMD_STATE_SKCRASHED: return "ERT_CMD_STATE_SKCRASHED";
        case ERT_CMD_STATE_MAX: return "ERT_CMD_STATE_MAX";
        default: return "UNKNOWN";
    }
}

static ert_cmd_state ggml_backend_xdna_runtime_trace_wait(
        const ggml_backend_xdna_runtime_trace_node * node, uint64_t submission_id,
        const char * kernel_name, const char * path, int64_t row_index,
        xrt::run & run, const std::chrono::milliseconds & timeout) {
    if (node != nullptr) ggml_backend_xdna_runtime_trace_event(*node, submission_id, kernel_name, path, row_index, "WAIT_BEGIN");
    ert_cmd_state state;
    try {
        state = ggml_backend_xdna_wait_run(run, timeout);
    } catch (const std::exception & e) {
        if (node != nullptr) ggml_backend_xdna_runtime_trace_event(*node, submission_id, kernel_name, path, row_index, "WAIT_EXCEPTION", nullptr, e.what());
        throw;
    } catch (...) {
        if (node != nullptr) ggml_backend_xdna_runtime_trace_event(*node, submission_id, kernel_name, path, row_index, "WAIT_EXCEPTION", nullptr, "unknown exception");
        throw;
    }
    if (node != nullptr) ggml_backend_xdna_runtime_trace_event(*node, submission_id, kernel_name, path, row_index,
        "WAIT_RETURN_STATE", ggml_backend_xdna_runtime_trace_state_name(state),
        state == ERT_CMD_STATE_COMPLETED ? nullptr : "non_completed_xrt_state");
    return state;
}
#endif



const char * ggml_backend_xdna_kernel_profile_name(
        ggml_backend_xdna_kernel_profile profile) {
    switch (profile) {
        case ggml_backend_xdna_kernel_profile::none:
            return "none";
        case ggml_backend_xdna_kernel_profile::i16_256:
            return "i16_256";
        case ggml_backend_xdna_kernel_profile::q4k_q8k_k2560:
            return "q4k_q8k_k2560";

        case ggml_backend_xdna_kernel_profile::q4k_q8k_w2in_256:
            return "q4k_q8k_w2in_256";
    }

    return "unknown";
}




// Persistent host-side Q4_K -> 152-byte transport cache.
//
// This cache exists to test ONE variable: eliminating repeated CPU-side
// native Q4_K -> transport conversion for immutable model weight tensors
// across tokens. It intentionally does NOT change Q4 BO sync/XRT/output
// behavior: a cache hit still ends up producing the exact same bytes in
// the existing mapped Q4 execution BO, followed by the same sync/run/
// wait/output path as a cache miss.
//
// Keyed by the q4 source tensor data pointer (stable for the lifetime of
// an immutable weight tensor within one model/context), validated against
// M, native byte size and transport byte size to reject stale/incorrect
// reuse if a pointer were ever recycled for a different tensor.






// Minimal accumulated per-token-run timers (milliseconds), summed across
// all accepted Q4 nodes for the process lifetime. Diagnostic only.




static bool ggml_backend_xdna_env_flag_enabled(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    return std::strcmp(v, "0") != 0;
}

struct ggml_backend_xdna_atomic_ffn_config {
    std::string xclbin;
    std::string q4_instructions;
    std::string q6_instructions;
    // Optional: the mixed (gate/up Q4_K, down Q6_K) stream. Left empty it makes a
    // mixed dispatch fail closed instead of borrowing another mode's stream.
    std::string mix_instructions;
};

static constexpr bool GGML_XDNA_FFN_PHYSICAL_AUTHORIZED = true;   // operator-authorization gate removed by owner decision

static bool ggml_backend_xdna_atomic_ffn_authorized(const ggml_backend_xdna_context * ctx) {
    if (ctx != nullptr && ctx->task369_offline_scheduler_preflight) return true;
#if defined(GGML_XDNA_FFN_HOST_TEST)
    if (ctx != nullptr && ctx->atomic_ffn_test_authorized) return true;
#endif
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    return ctx != nullptr && ctx->task352_authorized;
#elif defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
    return ctx != nullptr && ctx->task370_authorized;
#else
    (void) ctx;
    return GGML_XDNA_FFN_PHYSICAL_AUTHORIZED;
#endif
}

static bool ggml_backend_xdna_atomic_ffn_preflight(
        ggml_backend_xdna_context * ctx, ggml_backend_xdna_atomic_ffn_config * config) {
    const char * opt_in = std::getenv("GGML_XDNA_FFN_ATOMIC_OPT_IN");
    if (ctx == nullptr || config == nullptr || opt_in == nullptr || std::strcmp(opt_in, "1") != 0) return false;
    std::lock_guard<std::mutex> lock(*ctx->atomic_ffn_preflight_mutex);
#if defined(GGML_XDNA_FFN_HOST_TEST)
    if (ctx->atomic_ffn_test_preflight_valid) {
        const char * xclbin = std::getenv("GGML_XDNA_FFN_ATOMIC_XCLBIN");
        const char * q4 = std::getenv("GGML_XDNA_FFN_Q4_INSTS");
        const char * q6 = std::getenv("GGML_XDNA_FFN_Q6_INSTS");
        const char * mix = std::getenv("GGML_XDNA_FFN_MIX_INSTS");
        if (!xclbin || !*xclbin || !q4 || !*q4 || !q6 || !*q6) return false;
        config->xclbin = xclbin; config->q4_instructions = q4; config->q6_instructions = q6;
        if (mix && *mix) config->mix_instructions = mix;
        return true;
    }
#endif
    if (!ctx->atomic_ffn_preflight_checked) {
        ctx->atomic_ffn_preflight_checked = true;
        const char * xclbin = std::getenv("GGML_XDNA_FFN_ATOMIC_XCLBIN");
        const char * q4 = std::getenv("GGML_XDNA_FFN_Q4_INSTS");
        const char * q6 = std::getenv("GGML_XDNA_FFN_Q6_INSTS");
        if (xclbin && *xclbin && q4 && *q4 && q6 && *q6) {
            unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
            char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
            std::error_code ec;
            const auto xclbin_size = std::filesystem::file_size(xclbin, ec);
            bool valid = !ec && xclbin_size > 0 &&
                ggml_backend_xdna_hash_file_sha256(xclbin, digest);
            if (valid) {
                ggml_backend_xdna_format_sha256(digest, actual);
                valid = std::strcmp(actual, ggml_xdna_ffn::task335_xclbin_sha256()) == 0;
            }
            if (valid) valid = ggml_xdna_ffn::verify_instruction_file(ggml_xdna_ffn::mode::q4, q4) &&
                               ggml_xdna_ffn::verify_instruction_file(ggml_xdna_ffn::mode::q6, q6);
            if (valid) {
                ctx->atomic_ffn_xclbin_path = xclbin;
                ctx->atomic_ffn_q4_instructions_path = q4;
                ctx->atomic_ffn_q6_instructions_path = q6;
                ctx->atomic_ffn_preflight_valid = true;
            }
        }
    }
    if (!ctx->atomic_ffn_preflight_valid) return false;
    config->xclbin = ctx->atomic_ffn_xclbin_path;
    config->q4_instructions = ctx->atomic_ffn_q4_instructions_path;
    config->q6_instructions = ctx->atomic_ffn_q6_instructions_path;
    const char * mix = std::getenv("GGML_XDNA_FFN_MIX_INSTS");
    if (mix && *mix) config->mix_instructions = mix;
    return true;
}



ggml_backend_xdna_backend_context::~ggml_backend_xdna_backend_context() {
    if (atomic_ffn_q4_cache) {
        const auto c = atomic_ffn_q4_cache->snapshot();
        if (c.enabled) std::fprintf(stderr,
            "TASK403_Q4_CACHE hits=%llu misses=%llu invalidations=%llu evictions=%llu fallbacks=%llu native_bytes_packed=%llu static_bytes_reused=%llu bytes=%zu peak_bytes=%zu limit_bytes=%zu h2d_requested_unchanged=%llu h2d_avoided=0\n",
            static_cast<unsigned long long>(c.hits), static_cast<unsigned long long>(c.misses),
            static_cast<unsigned long long>(c.invalidations), static_cast<unsigned long long>(c.evictions),
            static_cast<unsigned long long>(c.fallbacks), static_cast<unsigned long long>(c.native_bytes_packed),
            static_cast<unsigned long long>(c.static_bytes_reused), c.bytes, c.peak_bytes, c.limit_bytes,
            static_cast<unsigned long long>(c.h2d_requested));
    }
}




static ggml_backend_xdna_context ggml_backend_xdna_create_context() {
    ggml_backend_xdna_context ctx;



    return ctx;
}

static ggml_backend_xdna_context * ggml_backend_xdna_get_context(
        ggml_backend_dev_t dev) {
    if (dev == nullptr) {
        return nullptr;
    }

    return static_cast<ggml_backend_xdna_context *>(dev->context);
}

static const char * ggml_backend_xdna_device_get_name(ggml_backend_dev_t dev) {
    (void) dev;
    return "XDNA0";
}

static const char * ggml_backend_xdna_device_get_description(ggml_backend_dev_t dev) {
    const auto * ctx = ggml_backend_xdna_get_context(dev);

    if (ctx == nullptr) {
        return "AMD XDNA NPU";
    }

    return ctx->description.c_str();
}

static void ggml_backend_xdna_device_get_memory(
        ggml_backend_dev_t dev,
        size_t * free,
        size_t * total) {
    (void) dev;

    // The NPU has no dedicated VRAM: every buffer this backend moves is a host-only
    // BO, i.e. system RAM. Reporting 0 here made llama.cpp believe the device could
    // hold nothing, so nothing was ever placed on it and supports_op was never even
    // consulted for a MUL_MAT. Report a host-resident budget instead, which is what the
    // transport actually uses.
    constexpr size_t k_host_budget = size_t(4) << 30;
    if (free)  *free  = k_host_budget;
    if (total) *total = k_host_budget;
}

static enum ggml_backend_dev_type ggml_backend_xdna_device_get_type(ggml_backend_dev_t dev) {
    (void) dev;
    // ACCEL, as shipped. GPU is what makes llama.cpp exercise the BO buffer type, but the
    // allocation fails: xrt::bo(device, size, flags) without a memory group is rejected with
    // "unsupported buffer type: invalid argument". The BO needs the hw_context (or a group
    // id from a kernel), which exists only after init_kernel -- and llama.cpp allocates
    // buffers before that. Ordering, not a flag.
    // GPU is what makes llama.cpp honour -ngl and place the model weights in the
    // buffer type below. Without the BO buffer type this is the configuration that
    // historically cost throughput without a single dispatch, so it stays opt-in.
    if (std::getenv("GGML_XDNA_BO_BUFT") != nullptr) return GGML_BACKEND_DEVICE_TYPE_GPU;
    return GGML_BACKEND_DEVICE_TYPE_ACCEL;
}

static void ggml_backend_xdna_device_get_props(
        ggml_backend_dev_t dev,
        struct ggml_backend_dev_props * props) {
    const auto * ctx = ggml_backend_xdna_get_context(dev);

    props->name         = ggml_backend_xdna_device_get_name(dev);
    props->description  = ggml_backend_xdna_device_get_description(dev);
    // Host-resident budget, see device_get_memory. Only truthful when the BO buffer type can
    // actually hold the weights; otherwise 4 GiB, which is what this backend has always declared.
    const bool bo_buft = std::getenv("GGML_XDNA_BO_BUFT") != nullptr;
    props->memory_free  = bo_buft ? size_t(32) << 30 : size_t(4) << 30;
    props->memory_total = props->memory_free;
    props->type         = bo_buft ? GGML_BACKEND_DEVICE_TYPE_GPU
                                  : GGML_BACKEND_DEVICE_TYPE_ACCEL;
    props->device_id    =
        ctx != nullptr && !ctx->device_id.empty()
            ? ctx->device_id.c_str()
            : nullptr;
    props->caps         = {};
}

// NPU1 integration forward declarations for the env-gated
// controlled W2IN block invocation (the definition follows the SHA-256
// helpers, so the compile order stays unchanged for everything else).
void ggml_backend_xdna_format_sha256(
        const unsigned char digest[
            GGML_XDNA_SHA256_DIGEST_SIZE],
        char output[
            GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1]);






#define GGML_XDNA_XRT_TRACE(...) ((void) 0)

static bool ggml_backend_xdna_acquire_q4_shared_kernel(
        ggml_backend_xdna_backend_context * ctx,
        const char * shape,
        const std::string & xclbin_path,
        const char * kernel_prefix,
        bool create_if_missing,
        std::shared_ptr<xrt::xclbin> & xclbin,
        std::shared_ptr<xrt::hw_context> & hw_context,
        std::unique_ptr<xrt::kernel> & kernel,
        std::string & resolved_kernel_name) {
    if (ctx == nullptr || ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr ||
        ctx->device_context->q4_shared == nullptr) {
        return false;
    }

    const auto * artifact_profile = ggml_xdna::q4_artifacts(ctx->q4_artifact_profile);
    if (artifact_profile == nullptr) return false;
    auto resources = ctx->device_context->q4_shared;
    std::lock_guard<std::mutex> lock(resources->resource_mutex);
    const char * stage = "SHARED_RESOURCE_VALIDATE";
    const char * operation = "ACQUIRE";
    auto fail = [&](const char * error_code, const char * message) {
        resources->failure_latched = true;
        resources->failure_message = message != nullptr ? message : "unknown shared XRT resource failure";
        GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "FAIL", resources.get(), nullptr,
            error_code, resources->failure_message.c_str());
        std::fprintf(stderr, "ggml_xdna: Q4 shared XRT resource failure at %s: %s\n",
            stage, resources->failure_message.c_str());
        return false;
    };

    if (resources->failure_latched) {
        return fail("FAIL_CLOSED", resources->failure_message.c_str());
    }

    try {
        if (resources->hw_context != nullptr) {
            const bool identity_ok = resources->xclbin != nullptr &&
                resources->xclbin_path == xclbin_path &&
                resources->xclbin_sha256 == artifact_profile->xclbin_sha256 &&
                resources->xclbin->get_uuid().to_string() == resources->xclbin_uuid &&
                resources->registered_uuid == resources->xclbin_uuid &&
                resources->xclbin_registration_count == 1 &&
                resources->hw_context->get_xclbin_uuid().to_string() == resources->xclbin_uuid;
            if (!identity_ok) {
                return fail("IDENTITY_MISMATCH", "cached Q4 XCLBIN/registration/context identity mismatch");
            }
            stage = "SHARED_CONTEXT_REUSE";
            operation = "REUSE_REGISTERED_CONTEXT";
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), nullptr,
                "NONE", "one device-scoped context reused");
        } else {
            if (!create_if_missing) {
                return fail("CONTEXT_NOT_INITIALIZED", "shape requested the Q4 context before primary initialization");
            }
            if (resources->xclbin_registration_count != 0 || !resources->registered_uuid.empty()) {
                return fail("REGISTRATION_STATE_INVALID", "registration already attempted without a live shared context");
            }

            stage = "XCLBIN_SHA256_VERIFY";
            operation = "VERIFY_FROZEN_ASSET";
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "BEGIN", resources.get(), nullptr,
                "NONE", "verify canonical XCLBIN before XRT load");
            unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE] = {};
            char actual_sha256[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1] = {};
            if (!ggml_backend_xdna_hash_file_sha256(xclbin_path, digest)) {
                return fail("SHA256_READ_FAILED", "unable to hash canonical XCLBIN");
            }
            ggml_backend_xdna_format_sha256(digest, actual_sha256);
            if (std::strcmp(actual_sha256, artifact_profile->xclbin_sha256) != 0) {
                return fail("SHA256_MISMATCH", "canonical XCLBIN SHA-256 changed before shared registration");
            }

            resources->xclbin_path = xclbin_path;
            resources->xclbin_sha256 = actual_sha256;
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), nullptr,
                "NONE", "canonical XCLBIN SHA-256 matches pinned identity");
            stage = "XCLBIN_LOAD";
            operation = "LOAD_XCLBIN";
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "BEGIN", resources.get(), nullptr,
                "NONE", "construct shared XCLBIN object");
            resources->xclbin = std::make_shared<xrt::xclbin>(xclbin_path);
            resources->xclbin_uuid = resources->xclbin->get_uuid().to_string();
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), nullptr,
                "NONE", "XCLBIN object loaded");

            auto kernels = resources->xclbin->get_kernels();
            const auto it = std::find_if(kernels.begin(), kernels.end(), [&](xrt::xclbin::kernel candidate) {
                return candidate.get_name().rfind(kernel_prefix, 0) == 0;
            });
            if (it == kernels.end()) {
                stage = "XCLBIN_KERNEL_LOOKUP";
                operation = "FIND_KERNEL";
                return fail("KERNEL_NOT_FOUND", "requested Q4 kernel prefix is absent from canonical XCLBIN");
            }

            stage = "XCLBIN_REGISTER";
            operation = "REGISTER_XCLBIN";
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "BEGIN", resources.get(), nullptr,
                "NONE", "register one canonical XCLBIN on XDNA0");
            const xrt::uuid registered_uuid =
                ctx->device_context->xrt_device->register_xclbin(*resources->xclbin);
            resources->registered_uuid = registered_uuid.to_string();
            ++resources->xclbin_registration_count;
            if (resources->registered_uuid != resources->xclbin_uuid) {
                stage = "XCLBIN_REGISTER_VERIFY";
                operation = "COMPARE_REGISTERED_UUID";
                return fail("UUID_MISMATCH", "register_xclbin returned a UUID different from the loaded XCLBIN");
            }
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), nullptr,
                "NONE", "registered UUID matches loaded XCLBIN UUID");

            stage = "HW_CONTEXT_CREATE";
            operation = "CREATE_SHARED_CONTEXT";
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "BEGIN", resources.get(), nullptr,
                "NONE", "create one shared-mode hardware context from registered UUID");
            resources->hw_context = std::make_shared<xrt::hw_context>(
                *ctx->device_context->xrt_device, registered_uuid);
            if (resources->hw_context->get_xclbin_uuid().to_string() != resources->xclbin_uuid) {
                return fail("CONTEXT_UUID_MISMATCH", "created hardware context is bound to a different XCLBIN UUID");
            }
            GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), nullptr,
                "NONE", "one hardware context created and UUID verified");
        }

        stage = "KERNEL_CREATE";
        operation = "CREATE_BACKEND_KERNEL";
        GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "BEGIN", resources.get(), nullptr,
            "NONE", "create backend-owned kernel on shared context");
        auto kernels = resources->xclbin->get_kernels();
        const auto it = std::find_if(kernels.begin(), kernels.end(), [&](xrt::xclbin::kernel candidate) {
            return candidate.get_name().rfind(kernel_prefix, 0) == 0;
        });
        if (it == kernels.end()) {
            return fail("KERNEL_NOT_FOUND", "requested Q4 kernel prefix is absent from shared XCLBIN");
        }
        resolved_kernel_name = it->get_name();
        auto new_kernel = std::make_unique<xrt::kernel>(*resources->hw_context, resolved_kernel_name);
        xclbin = resources->xclbin;
        hw_context = resources->hw_context;
        kernel = std::move(new_kernel);
        GGML_XDNA_XRT_TRACE(ctx, shape, stage, operation, "PASS", resources.get(), kernel.get(),
            "NONE", "backend-owned kernel created");
        return true;
    } catch (const std::exception & e) {
        return fail("UNAVAILABLE", e.what());
    } catch (...) {
        return fail("UNKNOWN", "unknown exception while acquiring Q4 shared XRT resources");
    }
}
// Load one Q8_0 x Q8_G64 role: validate both fingerprints, register the image, build
// the execution context and read the four BO group ids. The BOs themselves are created
// per dispatch, because their sizes depend on the tensor's row count.
static bool ggml_backend_xdna_load_q8_role(
        ggml_backend_xdna_backend_context * ctx,
        ggml_backend_xdna_backend_context::q8_role & role,
        const char * role_name,
        const char * xclbin_path,
        const char * instructions_path,
        const char * expected_xclbin_sha,
        const char * expected_instructions_sha) {
    if (ctx == nullptr || ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr ||
        xclbin_path == nullptr || *xclbin_path == '\0' ||
        instructions_path == nullptr || *instructions_path == '\0') {
        return false;
    }

    auto hex_of = [](const uint8_t * digest, char * out) {
        static const char * d = "0123456789abcdef";
        for (int i = 0; i < GGML_XDNA_SHA256_DIGEST_SIZE; ++i) {
            out[2 * i]     = d[(digest[i] >> 4) & 0x0f];
            out[2 * i + 1] = d[digest[i] & 0x0f];
        }
        out[2 * GGML_XDNA_SHA256_DIGEST_SIZE] = '\0';
    };

    try {
        std::ifstream file(instructions_path, std::ios::binary | std::ios::ate);
        if (!file) return false;
        const auto size = static_cast<size_t>(file.tellg());
        if (size == 0 || size % sizeof(uint32_t) != 0) return false;
        std::vector<char> raw(size);
        file.seekg(0);
        if (!file.read(raw.data(), static_cast<std::streamsize>(size))) return false;

        uint8_t digest[GGML_XDNA_SHA256_DIGEST_SIZE];
        char hex[2 * GGML_XDNA_SHA256_DIGEST_SIZE + 1];
        ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(raw.data()), size);
        hex_of(digest, hex);
        if (std::strcmp(hex, expected_instructions_sha) != 0) {
            std::fprintf(stderr, "ggml_xdna: q8 role %s instruction fingerprint mismatch: %s\n",
                         role_name, hex);
            return false;
        }
        role.instructions.resize(size / sizeof(uint32_t));
        std::memcpy(role.instructions.data(), raw.data(), size);

        std::ifstream bin(xclbin_path, std::ios::binary | std::ios::ate);
        if (!bin) return false;
        const auto bsize = static_cast<size_t>(bin.tellg());
        std::vector<char> braw(bsize);
        bin.seekg(0);
        if (!bin.read(braw.data(), static_cast<std::streamsize>(bsize))) return false;
        ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(braw.data()), bsize);
        hex_of(digest, hex);
        if (std::strcmp(hex, expected_xclbin_sha) != 0) {
            std::fprintf(stderr, "ggml_xdna: q8 role %s xclbin fingerprint mismatch: %s\n",
                         role_name, hex);
            return false;
        }

        role.xclbin = std::make_shared<xrt::xclbin>(std::string(xclbin_path));
        ctx->device_context->xrt_device->register_xclbin(*role.xclbin);
        role.hw_context = std::make_shared<xrt::hw_context>(
            *ctx->device_context->xrt_device, role.xclbin->get_uuid());
        role.kernel = std::make_unique<xrt::kernel>(*role.hw_context, "MLIR_AIE");
        role.group_instr      = role.kernel->group_id(1);
        role.group_weights    = role.kernel->group_id(3);
        role.group_activation = role.kernel->group_id(4);
        role.group_out        = role.kernel->group_id(5);
        role.xclbin_path = xclbin_path;
        role.instructions_path = instructions_path;
        role.available = true;
        std::fprintf(stderr,
            "ggml_xdna: q8 role %s ready: xclbin=%s inst=%s words=%zu groups=%u,%u,%u,%u\n",
            role_name, expected_xclbin_sha, expected_instructions_sha,
            role.instructions.size(), role.group_instr, role.group_weights,
            role.group_activation, role.group_out);
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: q8 role %s failed: %s\n", role_name, e.what());
        return false;
    }
}

// Execute one loaded role: allocate the four BOs for this dispatch, upload the already
// packed transport and the activation, launch, and read the output back. The weights are
// passed packed because the packing depends on the weight format, which is the caller's
// business; this function only moves bytes and launches.
static bool ggml_backend_xdna_run_q8_role(
        ggml_backend_xdna_backend_context * ctx,
        ggml_backend_xdna_backend_context::q8_role & role,
        const void * weights, size_t weight_bytes,
        const void * activation, size_t activation_bytes,
        float * out, size_t out_floats) {
    if (ctx == nullptr || !role.available || role.kernel == nullptr ||
        weights == nullptr || activation == nullptr || out == nullptr ||
        out_floats == 0 || role.instructions.empty()) {
        return false;
    }
    const size_t instr_bytes = role.instructions.size() * sizeof(uint32_t);
    const size_t out_bytes = out_floats * sizeof(float);
    try {
        xrt::bo bo_instr(*role.hw_context, instr_bytes, xrt::bo::flags::cacheable, role.group_instr);
        std::memcpy(bo_instr.map<void *>(), role.instructions.data(), instr_bytes);
        bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        xrt::bo bo_w(*role.hw_context, weight_bytes, xrt::bo::flags::host_only, role.group_weights);
        std::memcpy(bo_w.map<void *>(), weights, weight_bytes);
        bo_w.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        xrt::bo bo_a(*role.hw_context, activation_bytes, xrt::bo::flags::host_only, role.group_activation);
        std::memcpy(bo_a.map<void *>(), activation, activation_bytes);
        bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        xrt::bo bo_o(*role.hw_context, out_bytes, xrt::bo::flags::host_only, role.group_out);

        // opcode 3, instruction words, then the three data BOs in group order:
        // the call the standalone runner used to validate every one of these designs.
        auto run = (*role.kernel)(3, bo_instr, static_cast<uint32_t>(role.instructions.size()),
                                  bo_w, bo_a, bo_o);
        run.wait();

        bo_o.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        std::memcpy(out, bo_o.map<const void *>(), out_bytes);
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: q8 role dispatch failed: %s\n", e.what());
        return false;
    }
}

// Resolve the CPU backend at runtime. In the modular build the registry lives in ggml.dll, not
// in ggml-base.dll, so linking it closes an inter-target cycle (xdna -> ggml -> backends -> xdna)
// and referencing the symbol directly leaves __imp_ggml_backend_reg_by_name unresolved.
static ggml_backend_t ggml_backend_xdna_make_cpu_delegate(int n_threads) {
#ifdef _WIN32
    HMODULE h = GetModuleHandleA("ggml.dll");
    if (h == nullptr) return nullptr;
    using reg_by_name_fn = ggml_backend_reg_t (*)(const char *);
    using reg_dev_get_fn = ggml_backend_dev_t (*)(ggml_backend_reg_t, size_t);
    using dev_init_fn    = ggml_backend_t (*)(ggml_backend_dev_t, const char *);
    using reg_proc_fn    = void * (*)(ggml_backend_reg_t, const char *);
    auto p_reg_by_name = reinterpret_cast<reg_by_name_fn>(GetProcAddress(h, "ggml_backend_reg_by_name"));
    if (p_reg_by_name == nullptr) {
        std::fprintf(stderr, "ggml_xdna: no ggml_backend_reg_by_name in ggml.dll\n");
        return nullptr;
    }
    ggml_backend_reg_t cpu_reg = p_reg_by_name("CPU");
    if (cpu_reg == nullptr) { std::fprintf(stderr, "ggml_xdna: no CPU registry\n"); return nullptr; }
    // ggml.dll exports reg_by_name but not ggml_backend_reg_dev_get / ggml_backend_dev_init,
    // which live in the non-exported ggml-base. The function pointers are inside the structs,
    // so they are reached through the vtables without naming any symbol.
    ggml_backend_dev_t cpu_dev = cpu_reg->iface.get_device(cpu_reg, 0);
    if (cpu_dev == nullptr) { std::fprintf(stderr, "ggml_xdna: CPU registry has no device 0\n"); return nullptr; }
    ggml_backend_t cpu = cpu_dev->iface.init_backend(cpu_dev, nullptr);
    if (cpu != nullptr) {
        using set_threads_fn = void (*)(ggml_backend_t, int);
        auto p_set_threads = reinterpret_cast<set_threads_fn>(
            cpu_reg->iface.get_proc_address(cpu_reg, "ggml_backend_cpu_set_n_threads"));
        if (p_set_threads != nullptr) p_set_threads(cpu, n_threads);
    }
    return cpu;
#else
    (void) n_threads;
    return nullptr;
#endif
}

static bool ggml_backend_xdna_init_kernel(
        ggml_backend_xdna_backend_context * ctx,
        const char * params) {
    if (params == nullptr || params[0] == '\0') {
        // Kernel initialization is optional for now. This preserves the
        // registration/backend-instance milestones when no XCLBIN is supplied.
        return true;
    }

    ctx->xclbin_path = params;

    try {
        std::string resolved_kernel_name;
        if (ctx->kernel_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560) {
            if (!ggml_backend_xdna_acquire_q4_shared_kernel(
                    ctx, "PRIMARY", ctx->xclbin_path, ctx->kernel_name.c_str(), true,
                    ctx->xclbin, ctx->hw_context, ctx->kernel, resolved_kernel_name)) {
                return false;
            }
        } else {
            ctx->xclbin = std::make_shared<xrt::xclbin>(ctx->xclbin_path);
            auto xkernels = ctx->xclbin->get_kernels();
            auto it = std::find_if(
                xkernels.begin(), xkernels.end(),
                [&](xrt::xclbin::kernel k) {
                    return k.get_name().rfind(ctx->kernel_name, 0) == 0;
                });
            if (it == xkernels.end()) {
                std::fprintf(stderr,
                    "ggml_xdna: kernel '%s' not found in XCLBIN: %s\n",
                    ctx->kernel_name.c_str(), ctx->xclbin_path.c_str());
                return false;
            }
            resolved_kernel_name = it->get_name();
            ctx->device_context->xrt_device->register_xclbin(*ctx->xclbin);
            ctx->hw_context = std::make_shared<xrt::hw_context>(
                *ctx->device_context->xrt_device, ctx->xclbin->get_uuid());
            ctx->kernel = std::make_unique<xrt::kernel>(
                *ctx->hw_context, resolved_kernel_name);
        }

        ctx->kernel_name = resolved_kernel_name;
        std::fprintf(stderr,
            "ggml_xdna: XRT kernel ready: %s\n",
            ctx->kernel_name.c_str());

        if (ctx->device_context != nullptr && ctx->hw_context != nullptr && ctx->kernel != nullptr) {
            ctx->device_context->shared_ctx   = ctx->hw_context;
            ctx->device_context->shared_group = ctx->kernel->group_id(3);
            if (!ctx->device_context->cpu_internal) {
                unsigned hw = std::thread::hardware_concurrency();
                ggml_backend_t raw = ggml_backend_xdna_make_cpu_delegate(
                    static_cast<int>(hw > 2 ? hw / 2 : 1));
                ctx->device_context->cpu_internal = std::shared_ptr<ggml_backend>(
                    raw, [](ggml_backend_t b) { if (b != nullptr) b->iface.free(b); });
                std::fprintf(stderr, "ggml_xdna: cpu delegate %s (group %u)\n",
                             ctx->device_context->cpu_internal ? "ready" : "unavailable",
                             ctx->device_context->shared_group);
            }
        }

        // Our kernel, loaded beside the canonical one. Four independent environment
        // variables, two roles, two images: see docs/xdna/q8_0-backend-integration.md.
        {
            const char * gu_xclbin = std::getenv("GGML_XDNA_Q8_GATEUP_XCLBIN");
            const char * gu_insts  = std::getenv("GGML_XDNA_Q8_GATEUP_INSTS");
            const char * dn_xclbin = std::getenv("GGML_XDNA_Q8_DOWN_XCLBIN");
            const char * dn_insts  = std::getenv("GGML_XDNA_Q8_DOWN_INSTS");
            // Pinned artefact fingerprints. A mismatch refuses the role instead of
            // registering an image that was never validated.
            const char * gu_xclbin_sha = "65d9b9f00e7cfb1bfb12df6ff5929eedfa4efbb9a6fb3050740a5e84bc015136";
            const char * gu_insts_sha  = "b43c7c1ad0dfa1f9f647c417d62e0c49d58139a68a89a6c6903175725b0fc26b";
            const char * dn_xclbin_sha = "da8235fa3a44e3978cb89950d522fc9e1f0b155877e8e2e9ee9f13ef4a434df6";
            const char * dn_insts_sha  = "5e04810aaaffae58d4dda2a502e25a2f71de9e820cd2f4486b748c3f3a596e7a";
            if (gu_xclbin != nullptr && gu_insts != nullptr) {
                ggml_backend_xdna_load_q8_role(ctx, ctx->q8_gate_up, "gate_up",
                    gu_xclbin, gu_insts, gu_xclbin_sha, gu_insts_sha);
            }
            if (dn_xclbin != nullptr && dn_insts != nullptr) {
                ggml_backend_xdna_load_q8_role(ctx, ctx->q8_down, "down",
                    dn_xclbin, dn_insts, dn_xclbin_sha, dn_insts_sha);
            }

            // Self-test for the down role: same method, its own fixtures. The two roles use
            // different row sizes (10,368 vs 2,880) and activation records (10,944 vs 3,040),
            // so one passing does not imply the other.
            if (ctx->q8_down.available && std::getenv("GGML_XDNA_Q8_SELFTEST_DOWN") != nullptr) {
                auto slurp_d = [](const char * path, size_t expect, std::vector<uint8_t> & out) {
                    std::ifstream f(path, std::ios::binary | std::ios::ate);
                    if (!f) { std::fprintf(stderr, "XDNA_Q8_SELFTEST_DOWN cannot open %s\n", path); return false; }
                    const auto n = static_cast<size_t>(f.tellg());
                    if (expect != 0 && n != expect) {
                        std::fprintf(stderr, "XDNA_Q8_SELFTEST_DOWN %s size %zu != %zu\n", path, n, expect);
                        return false;
                    }
                    out.resize(n);
                    f.seekg(0);
                    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n)));
                };
                std::vector<uint8_t> w, a, ref;
                const char * dir = std::getenv("GGML_XDNA_Q8_SELFTEST_DIR");
                if (dir == nullptr) dir = ".";
                std::string base(dir);
                if (slurp_d((base + "/down_weights_transport.bin").c_str(), 26542080, w) &&
                    slurp_d((base + "/activation.q8g64").c_str(), 10944, a) &&
                    slurp_d((base + "/out_real_down.f32").c_str(), 10240, ref)) {
                    std::vector<float> got(2560, 0.0f);
                    const bool ran = ggml_backend_xdna_run_q8_role(ctx, ctx->q8_down,
                        w.data(), w.size(), a.data(), a.size(), got.data(), got.size());
                    if (!ran) {
                        std::fprintf(stderr, "XDNA_Q8_SELFTEST_DOWN dispatch FAILED\n");
                    } else {
                        const float * expect = reinterpret_cast<const float *>(ref.data());
                        double num = 0.0, den = 0.0, maxabs = 0.0;
                        int finite = 0;
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (std::isfinite(got[i])) ++finite;
                            const double d = static_cast<double>(got[i]) - static_cast<double>(expect[i]);
                            num += d * d; den += static_cast<double>(expect[i]) * static_cast<double>(expect[i]);
                            if (std::fabs(d) > maxabs) maxabs = std::fabs(d);
                        }
                        const double nrmse = den > 0.0 ? std::sqrt(num / den) : 0.0;
                        std::fprintf(stderr,
                            "XDNA_Q8_SELFTEST_DOWN dispatch OK finite=%d/2560 nrmse=%.3e max_abs=%.6g\n",
                            finite, nrmse, maxabs);
                    }
                }
            }

            // Self-test: exercise the dispatch on real blk.32 weights and compare with the
            // float64 oracle produced by experiments/xdna-ffn-attribution-a0. Nothing in
            // llama.cpp reaches this code path today, so this is the only way to know
            // whether the backend's loading, packing and dispatch compute correctly.
            if (ctx->q8_gate_up.available && std::getenv("GGML_XDNA_Q8_SELFTEST") != nullptr) {
                auto slurp = [](const char * path, size_t expect, std::vector<uint8_t> & out) {
                    std::ifstream f(path, std::ios::binary | std::ios::ate);
                    if (!f) { std::fprintf(stderr, "XDNA_Q8_SELFTEST cannot open %s\n", path); return false; }
                    const auto n = static_cast<size_t>(f.tellg());
                    if (expect != 0 && n != expect) {
                        std::fprintf(stderr, "XDNA_Q8_SELFTEST %s size %zu != %zu\n", path, n, expect);
                        return false;
                    }
                    out.resize(n);
                    f.seekg(0);
                    return static_cast<bool>(f.read(reinterpret_cast<char *>(out.data()), static_cast<std::streamsize>(n)));
                };
                std::vector<uint8_t> w, a, ref;
                const char * dir = std::getenv("GGML_XDNA_Q8_SELFTEST_DIR");
                if (dir == nullptr) dir = ".";
                std::string base(dir);
                if (slurp((base + "/gate_weights_transport.bin").c_str(), 26542080, w) &&
                    slurp((base + "/activation.q8g64").c_str(), 3040, a) &&
                    slurp((base + "/out_real_gate.f32").c_str(), 36864, ref)) {
                    std::vector<float> got(9216, 0.0f);
                    const bool ran = ggml_backend_xdna_run_q8_role(ctx, ctx->q8_gate_up,
                        w.data(), w.size(), a.data(), a.size(), got.data(), got.size());
                    if (!ran) {
                        std::fprintf(stderr, "XDNA_Q8_SELFTEST dispatch FAILED\n");
                    } else {
                        const float * expect = reinterpret_cast<const float *>(ref.data());
                        double num = 0.0, den = 0.0, maxabs = 0.0;
                        int finite = 0;
                        for (size_t i = 0; i < got.size(); ++i) {
                            if (std::isfinite(got[i])) ++finite;
                            const double d = static_cast<double>(got[i]) - static_cast<double>(expect[i]);
                            num += d * d; den += static_cast<double>(expect[i]) * static_cast<double>(expect[i]);
                            if (std::fabs(d) > maxabs) maxabs = std::fabs(d);
                        }
                        const double nrmse = den > 0.0 ? std::sqrt(num / den) : 0.0;
                        std::fprintf(stderr,
                            "XDNA_Q8_SELFTEST dispatch OK finite=%d/9216 nrmse=%.3e max_abs=%.6g\n",
                            finite, nrmse, maxabs);
                    }
                }
            }

            // Q4_K x Q8_G64 at M=9216, from the A8-16 v2 design. Same ABI as the two
            // roles above (groups 1/3/4/5), different weight format: 1,520-byte rows.
            const char * q4_xclbin = std::getenv("GGML_XDNA_Q4G64_M9216_XCLBIN");
            const char * q4_insts  = std::getenv("GGML_XDNA_Q4G64_M9216_INSTS");
            if (q4_xclbin != nullptr && q4_insts != nullptr) {
                ggml_backend_xdna_load_q8_role(ctx, ctx->q4_g64_m9216, "q4_g64_m9216",
                    q4_xclbin, q4_insts,
                    "f7af9fc745abe38062823bcc65f60994bc3fc71387b64ebd2cb018946b1918af",
                    "beee62a01032b96145b7c1629cb69984a22744872935eb8ca2eb46303b0e1bbb");
            }
        }

        // NPU1 integration: controlled one-shot W2IN block
        // Diagnostic-only one-shot W2IN block invocation; it remains off the
        // scheduler path and cannot affect ordinary backend initialization.

        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr,
            "ggml_xdna: failed to initialize XCLBIN '%s': %s\n",
            ctx->xclbin_path.c_str(), e.what());
        return false;
    } catch (...) {
        std::fprintf(stderr,
            "ggml_xdna: failed to initialize XCLBIN '%s': unknown error\n",
            ctx->xclbin_path.c_str());
        return false;
    }
}
// NPU1 integration - controlled single-block W2IN invocation.
//
// The scheduler-advertised Q4 profile of this backend expresses only the
// [2560,M] Q4_K K=2560 geometry and builds its payloads as 10 x 152-byte
// Q4_K transport blocks + 10 x 292-byte Q8_K blocks -> one f32 row. The
// proven real npu1/AIE2 W2IN package has a different, smaller ABI: one
// 256-element block, q8 (292 B) + compact (32 B) -> 32 x i32.
//
// This entry point runs exactly ONE submission of that block through this
// backend's own XCLBIN / hw_context / kernel objects and its own BO policy:
//   opcode 3, instruction BO CACHEABLE at group_id(1),
//   data BOs HOST_ONLY at group_id(3)=q8, group_id(4)=compact,
//   group_id(5)=out, every group id read live from the backend kernel.
// Input-gated W2IN one-shot diagnostic; compile-time isolated below.
// is set, so supports_op(), the scheduler, graph partitioning, tensor shapes
// and every other payload path in this backend stay untouched.

// MANDATORY pre-launch ordering rule for every HOST_ONLY BO the host wrote.
//
// Established by output-completion validation on this host:
//   * Without the pre-launch output flush: host prefill was visible instead of the
//     device result at +1 us .. +265 ms -> control invalid.
//   * With the same recipe and this flush: the golden block was visible at the FIRST
//     read after run.wait(), +7 us, while sync(FROM_DEVICE) measured 0 us
//     (a cache operation, never a barrier).
// The flush is therefore required, not optional, and it includes output BOs
// that the host prefilled (e.g. with a 0xCC sentinel).
void ggml_backend_xdna_sync_host_written_bo(
        xrt::bo & bo,
        const char * what) {
    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);

    std::fprintf(
        stderr,
        "ggml_xdna: pre-launch sync(TO_DEVICE) %s\n",
        what);
}



static bool ggml_backend_xdna_load_instructions(
        ggml_backend_xdna_backend_context * ctx) {
    if (ctx == nullptr) {
        return false;
    }

    if (!ctx->instructions.empty()) {
        return true;
    }

    if (ctx->xclbin_path.empty()) {
        std::fprintf(
            stderr,
            "ggml_xdna: cannot load instructions without an XCLBIN path\n");
        return false;
    }

    try {
        const std::filesystem::path xclbin_path(ctx->xclbin_path);
        const char * q4_insts =
            ctx->kernel_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560
                ? std::getenv("GGML_XDNA_Q4K_M1024_INSTS")
                : nullptr;
        const std::filesystem::path instructions_path =
            q4_insts != nullptr && q4_insts[0] != '\0'
                ? std::filesystem::path(q4_insts)
                : xclbin_path.parent_path() / "insts.bin";
        ctx->instructions_path = instructions_path.string();

        std::ifstream file(
            instructions_path,
            std::ios::binary | std::ios::ate);

        if (!file) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed to open instruction file: %s\n",
                ctx->instructions_path.c_str());
            return false;
        }

        const std::streamsize size = file.tellg();

        if (size <= 0 ||
            size % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) {
            std::fprintf(
                stderr,
                "ggml_xdna: invalid instruction file size: %s\n",
                ctx->instructions_path.c_str());
            return false;
        }

        ctx->instructions.resize(
            static_cast<size_t>(size) / sizeof(uint32_t));

        file.seekg(0, std::ios::beg);

        if (!file.read(
                reinterpret_cast<char *>(ctx->instructions.data()),
                size)) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed to read instruction file: %s\n",
                ctx->instructions_path.c_str());

            ctx->instructions.clear();
            return false;
        }

        std::fprintf(
            stderr,
            "ggml_xdna: loaded %zu instruction words from %s\n",
            ctx->instructions.size(),
            ctx->instructions_path.c_str());

        return true;
    } catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to load instructions: %s\n",
            e.what());
        ctx->instructions.clear();
        return false;
    } catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to load instructions: unknown error\n");
        ctx->instructions.clear();
        return false;
    }
}

static const unsigned char *
ggml_backend_xdna_kernel_profile_instruction_sha256(
        ggml_backend_xdna_kernel_profile profile) {
    static constexpr unsigned char i16_256_sha256[
        GGML_XDNA_SHA256_DIGEST_SIZE] = {
        0xac, 0xa7, 0xc1, 0xab, 0x8a, 0xe9, 0x0f, 0x83,
        0xc8, 0x24, 0xeb, 0xb5, 0x6e, 0x0e, 0x8d, 0x55,
        0x9b, 0x1b, 0x2f, 0x21, 0x7e, 0xd6, 0x6e, 0x08,
        0x51, 0xdf, 0x37, 0xd3, 0x15, 0xce, 0x1d, 0x14,
    };

    // canonical unified multisequence M=1024 instruction stream.
    // SHA256 b9504aa178b3412d7adbdb4cdc641892acae90940095a5a6b1357021209a65b8.
    static constexpr unsigned char q4k_q8k_k2560_sha256[
        GGML_XDNA_SHA256_DIGEST_SIZE] = {
        0xb9, 0x50, 0x4a, 0xa1, 0x78, 0xb3, 0x41, 0x2d,
        0x7a, 0xdb, 0xdb, 0x4c, 0xdc, 0x64, 0x18, 0x92,
        0xac, 0xae, 0x90, 0x94, 0x00, 0x95, 0xa5, 0xa6,
        0xb1, 0x35, 0x70, 0x21, 0x20, 0x9a, 0x65, 0xb8
    };

    // Proven real npu1/AIE2 W2IN block package: instructions
    // 0b2a720da5d9b90b2baa2eb81c6df6bcf7da281d06e2b54fa750d1b207a38ab4
    // (420 B / 105 words, target byte 0x03 = AIE2/npu1).
    static constexpr unsigned char q4k_q8k_w2in_256_sha256[
        GGML_XDNA_SHA256_DIGEST_SIZE] = {
        0x0b, 0x2a, 0x72, 0x0d, 0xa5, 0xd9, 0xb9, 0x0b,
        0x2b, 0xaa, 0x2e, 0xb8, 0x1c, 0x6d, 0xf6, 0xbc,
        0xf7, 0xda, 0x28, 0x1d, 0x06, 0xe2, 0xb5, 0x4f,
        0xa7, 0x50, 0xd1, 0xb2, 0x07, 0xa3, 0x8a, 0xb4,
    };

    switch (profile) {
        case ggml_backend_xdna_kernel_profile::none:
            return nullptr;

        case ggml_backend_xdna_kernel_profile::i16_256:
            return i16_256_sha256;

        case ggml_backend_xdna_kernel_profile::q4k_q8k_k2560:
            return q4k_q8k_k2560_sha256;

        case ggml_backend_xdna_kernel_profile::q4k_q8k_w2in_256:
            return q4k_q8k_w2in_256_sha256;
    }

    return nullptr;
}

void ggml_backend_xdna_format_sha256(
        const unsigned char digest[
            GGML_XDNA_SHA256_DIGEST_SIZE],
        char output[
            GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1]) {
    static constexpr char hex[] =
        "0123456789abcdef";

    for (size_t i = 0;
         i < GGML_XDNA_SHA256_DIGEST_SIZE;
         ++i) {
        output[2 * i] =
            hex[(digest[i] >> 4) & 0x0f];

        output[2 * i + 1] =
            hex[digest[i] & 0x0f];
    }

    output[
        GGML_XDNA_SHA256_DIGEST_SIZE * 2] = '\0';
}

bool ggml_backend_xdna_hash_file_sha256(
        const std::string & path,
        unsigned char digest[
            GGML_XDNA_SHA256_DIGEST_SIZE]) {
    try {
        std::ifstream file(
            path,
            std::ios::binary);

        if (!file) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed to open file for SHA256: %s\n",
                path.c_str());

            return false;
        }

        ggml_xdna_sha256_t hash;
        ggml_xdna_sha256_init(&hash);

        char buffer[64 * 1024];

        while (file) {
            file.read(
                buffer,
                sizeof(buffer));

            const std::streamsize count =
                file.gcount();

            if (count > 0) {
                ggml_xdna_sha256_update(
                    &hash,
                    reinterpret_cast<
                        const unsigned char *>(buffer),
                    static_cast<size_t>(count));
            }
        }

        if (file.bad()) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed while hashing file: %s\n",
                path.c_str());

            return false;
        }

        ggml_xdna_sha256_final(
            &hash,
            digest);

        return true;
    } catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to hash file '%s': %s\n",
            path.c_str(),
            e.what());

        return false;
    } catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to hash file '%s': "
            "unknown error\n",
            path.c_str());

        return false;
    }
}


static bool
ggml_backend_xdna_kernel_profile_xclbin_sha256_matches(
        ggml_backend_xdna_kernel_profile profile,
        ggml_xdna::q4_artifact_profile q4_artifact_profile,
        const unsigned char digest[
            GGML_XDNA_SHA256_DIGEST_SIZE]) {
    static constexpr unsigned char
        i16_256_sha256[
            GGML_XDNA_SHA256_DIGEST_SIZE] = {
        0xd4, 0x24, 0x66, 0xe1, 0x54, 0xed, 0xe8, 0xc2,
        0x02, 0x05, 0x67, 0x8d, 0x9f, 0x29, 0x2a, 0xfc,
        0x8a, 0x05, 0xf2, 0x24, 0x09, 0xd5, 0x8d, 0x29,
        0x89, 0x5a, 0x9f, 0xe0, 0x64, 0x9e, 0x79, 0x33,
    };


    // Proven real npu1/AIE2 W2IN block package XCLBIN:
    // 1e06d3f236f5a12bee58d9a7c008431c0f3bd38172d3cab99548ea2174ccaa83
    // (8918 B, uuid a304d3f5-…; core ELF 2196 B e_flags=0x2 = AIE2/npu1).
    static constexpr unsigned char
        q4k_q8k_w2in_256_sha256[
            GGML_XDNA_SHA256_DIGEST_SIZE] = {
        0x1e, 0x06, 0xd3, 0xf2, 0x36, 0xf5, 0xa1, 0x2b,
        0xee, 0x58, 0xd9, 0xa7, 0xc0, 0x08, 0x43, 0x1c,
        0x0f, 0x3b, 0xd3, 0x81, 0x72, 0xd3, 0xca, 0xb9,
        0x95, 0x48, 0xea, 0x21, 0x74, 0xcc, 0xaa, 0x83,
    };

    switch (profile) {
        case ggml_backend_xdna_kernel_profile::none:
            return false;

        case ggml_backend_xdna_kernel_profile::i16_256:
            return std::memcmp(
                digest,
                i16_256_sha256,
                GGML_XDNA_SHA256_DIGEST_SIZE) == 0;

        case ggml_backend_xdna_kernel_profile::q4k_q8k_k2560: {
            const auto * artifacts = ggml_xdna::q4_artifacts(q4_artifact_profile);
            if (artifacts == nullptr) return false;
            char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
            ggml_backend_xdna_format_sha256(digest, actual);
            return std::strcmp(actual, artifacts->xclbin_sha256) == 0;
        }
        case ggml_backend_xdna_kernel_profile::q4k_q8k_w2in_256:
            return std::memcmp(
                digest,
                q4k_q8k_w2in_256_sha256,
                GGML_XDNA_SHA256_DIGEST_SIZE) == 0;
    }

    return false;
}

static bool ggml_backend_xdna_validate_kernel_profile(
        ggml_backend_xdna_backend_context * ctx) {
    if (ctx == nullptr) {
        return false;
    }

    if (ctx->kernel_profile ==
        ggml_backend_xdna_kernel_profile::none) {
        return true;
    }

    const unsigned char * expected_instructions =
        ggml_backend_xdna_kernel_profile_instruction_sha256(
            ctx->kernel_profile);

    if (expected_instructions == nullptr) {
        std::fprintf(
            stderr,
            "ggml_xdna: no instruction fingerprint "
            "registered for profile '%s'\n",
            ggml_backend_xdna_kernel_profile_name(
                ctx->kernel_profile));

        return false;
    }

    if (!ggml_backend_xdna_load_instructions(ctx)) {
        return false;
    }

    unsigned char actual_instructions[
        GGML_XDNA_SHA256_DIGEST_SIZE];

    ggml_xdna_sha256_hash(
        actual_instructions,
        reinterpret_cast<const unsigned char *>(
            ctx->instructions.data()),
        ctx->instructions.size() *
            sizeof(uint32_t));

    char actual_hex[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
    ggml_backend_xdna_format_sha256(actual_instructions, actual_hex);
    const auto * q4_artifacts = ggml_xdna::q4_artifacts(ctx->q4_artifact_profile);
    const char * expected_q4_instructions = q4_artifacts != nullptr ? q4_artifacts->instruction_sha256[0] : nullptr;
    const bool instruction_match = ctx->kernel_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560
        ? expected_q4_instructions != nullptr && std::strcmp(actual_hex, expected_q4_instructions) == 0
        : std::memcmp(actual_instructions, expected_instructions, GGML_XDNA_SHA256_DIGEST_SIZE) == 0;
    if (!instruction_match) {
        char expected_hex[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
        if (expected_q4_instructions != nullptr) {
            std::snprintf(expected_hex, sizeof(expected_hex), "%s", expected_q4_instructions);
        } else {
            ggml_backend_xdna_format_sha256(expected_instructions, expected_hex);
        }
        std::fprintf(stderr,
            "ggml_xdna: instruction fingerprint mismatch for profile '%s' (%s)\n"
            "ggml_xdna: expected SHA256: %s\n"
            "ggml_xdna: actual   SHA256: %s\n"
            "ggml_xdna: instruction file: %s\n",
            ggml_backend_xdna_kernel_profile_name(ctx->kernel_profile),
            q4_artifacts != nullptr ? q4_artifacts->name : "n/a",
            expected_hex, actual_hex, ctx->instructions_path.c_str());
        return false;
    }

    std::fprintf(
        stderr,
        "ggml_xdna: instruction fingerprint "
        "validated for profile '%s'\n",
        ggml_backend_xdna_kernel_profile_name(
            ctx->kernel_profile));

    unsigned char actual_xclbin[
        GGML_XDNA_SHA256_DIGEST_SIZE];

    if (!ggml_backend_xdna_hash_file_sha256(
            ctx->xclbin_path,
            actual_xclbin)) {
        return false;
    }

    if (!ggml_backend_xdna_kernel_profile_xclbin_sha256_matches(
            ctx->kernel_profile,
            ctx->q4_artifact_profile,
            actual_xclbin)) {
        char actual_hex[
            GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];

        ggml_backend_xdna_format_sha256(
            actual_xclbin,
            actual_hex);

        std::fprintf(
            stderr,
            "ggml_xdna: XCLBIN fingerprint mismatch "
            "for profile '%s'\n"
            "ggml_xdna: actual SHA256: %s\n"
            "ggml_xdna: XCLBIN file: %s\n",
            ggml_backend_xdna_kernel_profile_name(
                ctx->kernel_profile),
            actual_hex,
            ctx->xclbin_path.c_str());

        return false;
    }

    std::fprintf(
        stderr,
        "ggml_xdna: XCLBIN fingerprint "
        "validated for profile '%s'\n",
        ggml_backend_xdna_kernel_profile_name(
            ctx->kernel_profile));

    return true;
}

// backend interface

static const char * ggml_backend_xdna_get_name(ggml_backend_t backend) {
    (void) backend;
    return GGML_XDNA_NAME;
}

#if defined(GGML_XDNA_FFN_HOST_TEST)
struct ggml_backend_xdna_ffn_test_owner {
    ggml_backend_xdna_context device_context;
    ggml_backend_device device{};
    ggml_backend_reg reg{};
};
#endif

// Time spent inside the CPU delegate. Refused matmuls run there, inside a
// split assigned to this backend, so the scheduler bills it to split_XDNA_ms.
static double g_xdna_cpu_delegate_ms = 0.0;
static unsigned long long g_xdna_cpu_delegate_calls = 0;
// Time inside graph_compute_single_node, i.e. everything the NPU path does for
// one node: kernel lookup, buffer sync, run.wait, output copy. Its sibling is
// g_xdna_cpu_delegate_ms; together with the loop's own time they must add up to
// the time the scheduler bills to this split.
static double g_xdna_single_node_ms = 0.0;
static unsigned long long g_xdna_single_node_calls = 0;
static double g_xdna_q8_branch_ms = 0.0;
static unsigned long long g_xdna_q8_branch_n = 0;
static double g_xdna_kernel_region_ms = 0.0;
static unsigned long long g_xdna_kernel_region_n = 0;
static unsigned long long g_m9216_calls = 0;
static unsigned long long g_m9216_ran = 0;
static unsigned long long g_gate_up_fused = 0;

// RAII so every early return in graph_compute_single_node still closes the
// region: mark() is called once, the destructor measures to the exit.
struct ggml_xdna_kernel_region {
    std::chrono::steady_clock::time_point armed{};
    bool on = false;
    void mark() { armed = std::chrono::steady_clock::now(); on = true; }
    ~ggml_xdna_kernel_region() {
        if (on) {
            g_xdna_kernel_region_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - armed).count();
            g_xdna_kernel_region_n += 1;
        }
    }
};

// Real (not GGML_XDNA_DIAG_ONLY) whole-function timers: the macro expands to
// ((void) 0), which is how three levels of submit instrumentation compiled to nothing.
static double g_xdna_m9216_total_ms = 0.0;
static double g_xdna_batched_total_ms = 0.0;
struct ggml_xdna_fn_timer {
    double * target;
    std::chrono::steady_clock::time_point t0;
    explicit ggml_xdna_fn_timer(double * t) : target(t), t0(std::chrono::steady_clock::now()) {}
    ~ggml_xdna_fn_timer() {
        *target += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
};

static void ggml_backend_xdna_free(ggml_backend_t backend) {
    auto * ctx =
        static_cast<ggml_backend_xdna_backend_context *>(backend->context);
    if (ctx != nullptr && (ctx->b1_completed != 0 || !ctx->b1_weight_bos.empty())) {
        std::fprintf(stderr, "XDNA_B1 completed=%llu weight_bos=%zu weight_bo_bytes=%zu\n",
                     static_cast<unsigned long long>(ctx->b1_completed),
                     ctx->b1_weight_bos.size(), ctx->b1_weight_bytes);
        std::fprintf(stderr, "XDNA_B1_PHASES weight_prepare_ms=%.2f activation_convert_ms=%.2f "
                             "input_setup_ms=%.2f submit_wait_ms=%.2f output_copy_ms=%.2f\n",
                     ctx->b1_weight_ms, ctx->b1_activation_ms, ctx->b1_input_ms,
                     ctx->b1_submit_wait_ms, ctx->b1_output_ms);
    }
#if defined(GGML_XDNA_FFN_HOST_TEST)
    auto * test_owner = ctx == nullptr ? nullptr :
        static_cast<ggml_backend_xdna_ffn_test_owner *>(ctx->atomic_ffn_test_owner);
#endif
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
    if (ctx != nullptr) {
        std::fprintf(stderr,
            "XDNA_HOT_PERF q4_sync_ms=%.1f q8_sync_ms=%.1f submit_wait_ms=%.1f "
            "q4_cache_ms=%.1f q8_quant_ms=%.1f runs=%llu q4_to_device=%llu "
            "submit_construct_ms=%.1f out_sync_ms=%.1f\n",
            ctx->hot_q4_sync_ms, ctx->hot_q8_sync_ms, ctx->hot_submit_wait_ms,
            ctx->hot_q4_cache_ms, ctx->hot_q8_quant_ms,
            (unsigned long long) ctx->hot_run_count,
            (unsigned long long) ctx->hot_q4_to_device,
              ctx->hot_submit_construct_ms, ctx->hot_out_sync_ms);
          std::fprintf(stderr, "XDNA_FN_TOTAL m9216_ms=%.1f batched_ms=%.1f\n",
              g_xdna_m9216_total_ms, g_xdna_batched_total_ms);
          std::fprintf(stderr, "XDNA_CPU_DELEGATE ms=%.1f calls=%llu\n",
              g_xdna_cpu_delegate_ms, g_xdna_cpu_delegate_calls);
          std::fprintf(stderr, "XDNA_SINGLE_NODE ms=%.1f calls=%llu\n",
              g_xdna_single_node_ms, g_xdna_single_node_calls);
          std::fprintf(stderr, "XDNA_Q8_BRANCH ms=%.1f calls=%llu\n",
              g_xdna_q8_branch_ms, g_xdna_q8_branch_n);
          std::fprintf(stderr, "XDNA_KERNEL_REGION ms=%.1f calls=%llu\n",
              g_xdna_kernel_region_ms, g_xdna_kernel_region_n);
          std::fprintf(stderr, "XDNA_M9216 calls=%llu ran=%llu gate_up_fused=%llu\n",
              g_m9216_calls, g_m9216_ran, g_gate_up_fused);
    }
#endif


    std::unique_lock<std::mutex> device_state_lock;
    if (ctx != nullptr && ctx->device_context != nullptr &&
        ctx->device_context->q4_shared != nullptr) {
        device_state_lock = std::unique_lock<std::mutex>(
            ctx->device_context->q4_shared->state_mutex);
    }
    if (ctx != nullptr &&
        ctx->device_context != nullptr &&
        ctx->device_profile_registered) {
        auto * device_ctx =
            ctx->device_context;

        if (device_ctx->active_profile !=
            ctx->kernel_profile) {
            std::fprintf(
                stderr,
                "ggml_xdna: backend/device profile mismatch during free\n");
        }

        if (device_ctx->active_backend_count == 0) {
            std::fprintf(
                stderr,
                "ggml_xdna: active backend count already zero during free\n");
        }
        else {
            --device_ctx->active_backend_count;
        }

        if (device_ctx->active_backend_count == 0) {
            device_ctx->active_profile =
                ggml_backend_xdna_kernel_profile::none;
            // The profile records what the user selected, not what is mounted: the
            // loader registers and drops a probe backend before the real one, and a
            // hardcoded reset here silently turned a8_16_batch into a8_16 for every
            // later supports_op and shape guard. Only the availability flags below
            // describe mounted artefacts and are correctly cleared.
            {
                ggml_xdna::q4_artifact_profile selected = ggml_xdna::q4_artifact_profile::a8_16;
                ggml_xdna::parse_q4_artifact_profile(std::getenv("GGML_XDNA_Q4_PROFILE"), &selected);
                device_ctx->active_q4_artifact_profile = selected;
            }
            device_ctx->q4_m9216_available = false;
            device_ctx->q4_m1024_available = false;
            device_ctx->q4_m4096_available = false;
            device_ctx->q4_m8192_available = false;
            device_ctx->task369_offline_scheduler_preflight = false;
        }

        ctx->device_profile_registered = false;
    }

    // Q4 XCLBIN/context references are device-scoped; kernels and BOs remain local.
    // Other profiles retain their backend-owned XRT resources.
    delete ctx;
    delete backend;
#if defined(GGML_XDNA_FFN_HOST_TEST)
    delete test_owner;
#endif
}

static bool ggml_backend_xdna_run_i16_f32_matmul(
        ggml_backend_t backend,
        const uint32_t * instructions,
        uint32_t instruction_count,
        const int16_t * a,
        size_t a_elements,
        const int16_t * b,
        size_t b_elements,
        float * c,
        size_t c_elements);

static bool ggml_backend_xdna_run_q4k_q8k_k2560(
        ggml_backend_t backend,
        const uint32_t * instructions,
        uint32_t instruction_count,
        const void * q4_row,
        size_t q4_row_bytes,
        const float * activations,
        size_t activation_elements,
        bool refresh_activation,
        float * result
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node, int64_t row_index
#endif
        );

static bool ggml_backend_xdna_run_batched_shape(
        ggml_backend_xdna_backend_context * ctx, ggml_backend_xdna_batched_state & state,
        const void * q4_rows, size_t q4_rows_bytes, const float * activations,
        size_t activation_elements, float * result, size_t result_bytes,
        const char * node_name, int64_t k, int64_t rhs
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node
#endif
        );


static bool ggml_backend_xdna_run_matrix_shape(
        ggml_backend_xdna_backend_context * bctx, ggml_backend_xdna_batched_state & state,
        const void * q4_native_rows, size_t q4_native_bytes, const float * activations,
        int64_t k, int64_t n_tokens, float * result, size_t dst_bytes);
static bool ggml_backend_xdna_run_q4k_q8k_k2560_m9216(
        ggml_backend_t backend,
        const void * q4_rows,
        size_t q4_rows_bytes,
        const float * activations,
        size_t activation_elements,
        float * result,
        size_t result_bytes
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node
#endif
        , const char * node_name, int64_t k, int64_t rhs);
void ggml_backend_xdna_format_sha256(const unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE], char out[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1]);


static bool ggml_backend_xdna_is_view_op(enum ggml_op op) {
    return
        op == GGML_OP_VIEW ||
        op == GGML_OP_RESHAPE ||
        op == GGML_OP_PERMUTE ||
        op == GGML_OP_TRANSPOSE;
}


static bool ggml_backend_xdna_atomic_tensor_to_host(
        const ggml_tensor * tensor, std::vector<uint8_t> * storage) {
    if (tensor == nullptr || storage == nullptr) return false;
    const size_t bytes = ggml_nbytes(tensor);
    if (bytes == 0) return false;
    storage->resize(bytes);
    if (tensor->buffer != nullptr) {
        ggml_backend_tensor_get(tensor, storage->data(), 0, bytes);
        return true;
    }
    if (tensor->data == nullptr) return false;
    std::memcpy(storage->data(), tensor->data, bytes);
    return true;
}

// The exact set of shapes a kernel exists for. One helper governs the widening, the
// REQUIRE_NPU guard and the per-key census, so the three cannot drift apart.
static bool ggml_backend_xdna_is_npu_shape(enum ggml_type type, int64_t k, int64_t m) {
    if (type != GGML_TYPE_Q4_K) return false;
    return (k == 2560 && m == 9216) || (k == 9216 && m == 2560);
}

// Refusals per (type, K, M): the acceptance criterion is zero on the shapes above, and an
// aggregate count cannot express that.
struct ggml_backend_xdna_shape_stat {
    std::atomic<long long> refused{0};
    std::atomic<long long> ran{0};
};
static std::mutex & ggml_backend_xdna_stats_mutex() {
    static std::mutex m;
    return m;
}
static std::map<std::string, ggml_backend_xdna_shape_stat> & ggml_backend_xdna_stats() {
    // Deliberately leaked: the dumping flusher is a global and would otherwise run after this
    // map is destroyed, which reads freed std::string objects and prints empty keys.
    static auto * s = new std::map<std::string, ggml_backend_xdna_shape_stat>();
    return *s;
}
static void ggml_backend_xdna_stats_record(enum ggml_type type, int64_t k, int64_t m, int64_t n, bool ran) {
    char key[120];
    std::snprintf(key, sizeof(key), "type=%d K=%lld M=%lld n=%lld", static_cast<int>(type),
                  static_cast<long long>(k), static_cast<long long>(m),
                  static_cast<long long>(n));
    std::lock_guard<std::mutex> lock(ggml_backend_xdna_stats_mutex());
    auto & st = ggml_backend_xdna_stats()[key];
    if (ran) { ++st.ran; } else { ++st.refused; }
}
static void ggml_backend_xdna_stats_dump(const char * where) {
    std::lock_guard<std::mutex> lock(ggml_backend_xdna_stats_mutex());
    if (ggml_backend_xdna_stats().empty()) return;
    std::fprintf(stderr, "XDNA_SHAPE_STATS (%s)\n", where);
    for (const auto & kv : ggml_backend_xdna_stats()) {
        std::fprintf(stderr, "XDNA_SHAPE_STATS   %-28s ran=%lld refused=%lld\n", kv.first.c_str(),
                     static_cast<long long>(kv.second.ran.load()),
                     static_cast<long long>(kv.second.refused.load()));
    }
}
struct ggml_backend_xdna_stats_flusher {
    ~ggml_backend_xdna_stats_flusher() { ggml_backend_xdna_stats_dump("exit"); }
};
static ggml_backend_xdna_stats_flusher g_xdna_stats_flusher;

static bool ggml_backend_xdna_bo_buft_enabled();

// Numerical spot check for one Q4_K stream, run once per (backend instance, M).
// The reference activation is rebuilt from src1 with the same quantiser the kernel uses, so no
// internal BO has to be threaded out of the dispatch paths.
static void ggml_backend_xdna_spotcheck_q4k(
        ggml_backend_xdna_backend_context * bctx, const ggml_tensor * src0,
        const ggml_tensor * src1, const ggml_tensor * dst, int64_t m, int64_t k,
        bool is_last_col = false) {
    if (std::getenv("GGML_XDNA_SPOTCHECK") == nullptr) return;
    if (bctx == nullptr || src0 == nullptr || src1 == nullptr || dst == nullptr || dst->data == nullptr) return;
    // One key per (M, prefill-last-column): the last column of an ubatch exercises the column
    // offset, which column 0 never does.
    if (!bctx->spotchecked_m.insert(m * 2 + (is_last_col ? 1 : 0)).second) return;
    if (src0->type != GGML_TYPE_Q4_K || k % QK_K != 0) return;

    const int64_t k_blocks = k / QK_K;
    const int64_t rows[4] = { 0, 1, 4, m - 1 };
    const auto * w_blocks = static_cast<const block_q4_K *>(src0->data);
    const auto * npu_out  = static_cast<const float *>(dst->data);

    std::vector<block_q8_K> q8(static_cast<size_t>(k_blocks));
    quantize_row_q8_K_ref(static_cast<const float *>(src1->data), q8.data(), k);
    std::vector<float> a(static_cast<size_t>(k)), w(static_cast<size_t>(k));
    dequantize_row_q8_K(q8.data(), a.data(), k);

    float worst = 0.0f;
    for (int ci = 0; ci < 4; ++ci) {
        const int64_t r = rows[ci];
        if (r < 0 || r >= m) continue;
        dequantize_row_q4_K(w_blocks + r * k_blocks, w.data(), k);
        double ref = 0.0;
        for (int64_t i = 0; i < k; ++i) {
            ref += static_cast<double>(w[size_t(i)]) * static_cast<double>(a[size_t(i)]);
        }
        const float d = std::fabs(npu_out[r] - static_cast<float>(ref));
        if (d > worst) worst = d;
        std::fprintf(stderr, "%s M=%lld row=%lld npu=%f ref=%f diff=%g\n",
                     is_last_col ? "XDNA_SPOTCHECK_PREFILL_LASTCOL" : "XDNA_SPOTCHECK",
                     static_cast<long long>(m), static_cast<long long>(r),
                     static_cast<double>(npu_out[r]), ref, static_cast<double>(d));
    }
    std::fprintf(stderr, "%s M=%lld worst=%g\n",
                 is_last_col ? "XDNA_SPOTCHECK_PREFILL_LASTCOL" : "XDNA_SPOTCHECK", static_cast<long long>(m),
                 static_cast<double>(worst));
}

// The batch stream writes eight token slots per output row; GGML stores one row vector per token.
static void ggml_backend_xdna_copy_batch_output(
        float * dst, const float * src, size_t rows, size_t tokens) {
    constexpr size_t token_slots = 8;
    GGML_ASSERT(tokens >= 1 && tokens <= token_slots);
    for (size_t t = 0; t < tokens; ++t) {
        for (size_t r = 0; r < rows; ++r) {
            dst[t * rows + r] = src[r * token_slots + t];
        }
    }
}

// Defined further down, after the XRT dispatch header: forward declared so the early branch in
// graph_compute_single_node can call it.
static enum ggml_status ggml_backend_xdna_b1_dispatch(
        ggml_backend_t backend, struct ggml_tensor * node);

static enum ggml_status ggml_backend_xdna_graph_compute_single_node(
        ggml_backend_t backend, struct ggml_tensor * node);

static enum ggml_status ggml_backend_xdna_graph_compute_single_node(
        ggml_backend_t backend,
        struct ggml_tensor * node
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * runtime_trace_node
#endif
) {
    if (backend == nullptr) {
        return GGML_STATUS_FAILED;
    }
    if (node == nullptr ||
        node->op != GGML_OP_MUL_MAT ||
        node->src[0] == nullptr ||
        node->src[1] == nullptr) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled graph path requires one MUL_MAT node\n");
        return GGML_STATUS_FAILED;
    }

    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    ggml_xdna_kernel_region xdna_kernel_region;

    // Our kernel first: Q8_0 x Q8_G64 at M=9216, K=2560, the shape of blk.32's
    // gate and up. Placed before the Q4_K path because the two are told apart by the
    // weight type alone, and the Q4_K branch would otherwise never see a Q8_0 tensor.
    auto * q8_ctx = static_cast<ggml_backend_xdna_backend_context *>(backend->context);

    if (src0->type == GGML_TYPE_Q8_0 && q8_ctx != nullptr && q8_ctx->q8_gate_up.available &&
        src0->ne[0] == 2560 && src0->ne[1] == 9216 &&
        src1->ne[0] == 2560 && src1->ne[1] == 1 && node->type == GGML_TYPE_F32) {
        const auto t_q8_branch = std::chrono::steady_clock::now();
        constexpr int64_t rows = 9216;
        constexpr size_t row_bytes = 2880;          // 10 superblocks x (32 + 256)
        constexpr size_t act_bytes = 3040;          // Q8_G64, K=2560
        std::vector<uint8_t> packed(static_cast<size_t>(rows) * row_bytes);
        const auto * src = static_cast<const uint8_t *>(src0->data);
        for (int64_t r = 0; r < rows; ++r) {
            ggml_xdna::pack_q8_0_row(src + static_cast<size_t>(r) * 2720,
                                     packed.data() + static_cast<size_t>(r) * row_bytes, 80);
        }
        std::vector<uint8_t> act(act_bytes);
        ggml_xdna::quantize_row_q8_g64(static_cast<const float *>(src1->data),
                                       act.data(), 2560);
        std::vector<float> out(static_cast<size_t>(rows));
        if (!ggml_backend_xdna_run_q8_role(q8_ctx, q8_ctx->q8_gate_up,
                                          packed.data(), packed.size(),
                                          act.data(), act.size(),
                                          out.data(), out.size())) {
            return GGML_STATUS_FAILED;
        }
        std::memcpy(node->data, out.data(), out.size() * sizeof(float));
        g_xdna_q8_branch_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_q8_branch).count();
        g_xdna_q8_branch_n += 1;
        return GGML_STATUS_SUCCESS;
    }

    // Controlled Q4_K graph path.
    //
    // This intentionally does not change supports_op().
    // It can only be reached when graph_compute() is invoked
    // directly on an XDNA backend initialized with the
    // K=2560 Q4_K x Q8_K artifact.
    if (src0->type == GGML_TYPE_Q4_K) {
        constexpr int64_t k = 2560;

        constexpr size_t q4_native_row_bytes =
            10 * sizeof(block_q4_K);

        constexpr size_t f32_activation_bytes =
            static_cast<size_t>(k) * sizeof(float);

        if (src1->type != GGML_TYPE_F32 ||
            node->type != GGML_TYPE_F32) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT requires Q4_K x F32 -> F32\n");
            return GGML_STATUS_FAILED;
        }

        const int64_t m = src0->ne[1];

        // Prefill: N activation columns against the same weights. The kernel is a
        // single-vector kernel, so each column is one dispatch of the already validated N=1
        // path. Opt-in because it may well be slower than one batched CPU fallback.
        // Batched prefill replaces the per-column loop. supports_op claims
        // rhs->ne[1] > 1 only when GGML_XDNA_NPU_PREFILL is set, and the dispatch
        // below walks the batch in slices of eight, so nothing may consume the
        // node here first. Kept as a comment rather than deleted code: the loop
        // is what produced one dispatch per token, and its removal is the change.

        // The batched profile carries up to eight tokens per element, so a
        // multi-column RHS is shape-correct there; the caller slices anything
        // wider. Every other profile keeps the single-column contract that this
        // path was validated with.
        auto * const bctx = static_cast<ggml_backend_xdna_backend_context *>(backend->context);
        const bool batch_profile =
            (bctx != nullptr && ggml_xdna::q4_is_batched(bctx->q4_artifact_profile)) ||
            (bctx != nullptr && bctx->device_context != nullptr &&
             ggml_xdna::q4_is_batched(bctx->device_context->active_q4_artifact_profile));
        if (src0->ne[0] != k ||
            m <= 0 ||
            src0->ne[2] != 1 ||
            src0->ne[3] != 1 ||
            src1->ne[0] != k ||
            (batch_profile ? (src1->ne[1] < 1 || src1->ne[1] > 8) : (src1->ne[1] != 1)) ||
            src1->ne[2] != 1 ||
            src1->ne[3] != 1 ||
            node->ne[0] != m ||
            node->ne[1] != src1->ne[1] ||
            node->ne[2] != 1 ||
            node->ne[3] != 1) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT requires [2560,M] x [2560,N<=8] -> [M,N]\n");
            return GGML_STATUS_FAILED;
        }

        if (!ggml_is_contiguous(src0) ||
            !ggml_is_contiguous(src1) ||
            !ggml_is_contiguous(node)) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT requires contiguous tensors\n");
            return GGML_STATUS_FAILED;
        }

        if (src0->nb[1] != q4_native_row_bytes ||
            src1->nb[1] != f32_activation_bytes ||
            node->nb[0] != sizeof(float)) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT has unexpected tensor strides\n");
            return GGML_STATUS_FAILED;
        }

        if (src0->data == nullptr ||
            src1->data == nullptr ||
            node->data == nullptr) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT requires host-accessible tensor data\n");
            return GGML_STATUS_FAILED;
        }

        const size_t rows =
            static_cast<size_t>(m);

        const size_t expected_q4_bytes =
            rows * q4_native_row_bytes;

        // The batched dispatch takes up to eight tokens per launch, so the live
        // destination is rows x min(ne[1], 8) floats; the caller slices.
        const int64_t batch_tokens = src1->ne[1] < 8 ? src1->ne[1] : 8;
        const size_t expected_dst_bytes =
            rows * static_cast<size_t>(batch_tokens) * sizeof(float);

        const size_t actual_q4_bytes =
            ggml_nbytes(src0);

        const size_t actual_src1_bytes =
            ggml_nbytes(src1);

        const size_t actual_dst_bytes =
            ggml_nbytes(node);

        // The activation and the destination are one column per token, so both
        // scale with batch_tokens. Comparing src1 against a single column was the
        // check that silently rejected every batched node before it could reach
        // the dispatch.
        const size_t expected_src1_bytes =
            f32_activation_bytes * static_cast<size_t>(batch_tokens);

        if (actual_q4_bytes != expected_q4_bytes ||
            actual_src1_bytes != expected_src1_bytes ||
            actual_dst_bytes != expected_dst_bytes) {
            std::fprintf(
                stderr,
                "ggml_xdna: controlled Q4_K MUL_MAT byte sizes q4 %zu/%zu src1 %zu/%zu dst %zu/%zu n=%lld\n",
                actual_q4_bytes, expected_q4_bytes,
                actual_src1_bytes, expected_src1_bytes,
                actual_dst_bytes, expected_dst_bytes,
                (long long) batch_tokens);
            return GGML_STATUS_FAILED;
        }

        auto * ctx =
            static_cast<ggml_backend_xdna_backend_context *>(
                backend->context);

        if (ctx == nullptr ||
            !ggml_backend_xdna_load_instructions(ctx)) {
            return GGML_STATUS_FAILED;
        }

        const auto * q4_rows =
            static_cast<const uint8_t *>(
                src0->data);

        const auto * activations =
            static_cast<const float *>(
                src1->data);

        auto * result =
            static_cast<float *>(
                node->data);


        GGML_XDNA_DIAG_ONLY(++ctx->accepted_q4_nodes;)
        if (m == 9216 &&
            ctx->q4_m9216_available) {
        xdna_kernel_region.mark();
            if (!ggml_backend_xdna_run_q4k_q8k_k2560_m9216(
                    backend,
                    q4_rows,
                    expected_q4_bytes,
                    activations,
                    static_cast<size_t>(k) * static_cast<size_t>(src1->ne[1]),
                    result,
                    expected_dst_bytes
#if defined(GGML_XDNA_RUNTIME_TRACE)
                    , runtime_trace_node
#endif
                    , ggml_get_name(node), k, src1->ne[1])) {
                std::fprintf(stderr, "ggml_xdna: M=9216 multi-row Q4_K K=2560 execution failed\n");
                return GGML_STATUS_FAILED;
            }


            // One spot check per process: rows 0, 1, 4 and 9215 cover the first row, the
            // intra-4 packing boundary, the next group of four and the last row of the matrix.
            // A wrong stride constant shows up here; row 0 alone would not.
            ggml_backend_xdna_spotcheck_q4k(ctx, src0, src1, node, m, k);

            GGML_XDNA_DIAG_ONLY(++ctx->batched_m9216;)
            return GGML_STATUS_SUCCESS;
        }
        if ((m == 1024 && ctx->q4_m1024.available) || (m == 2560 && ctx->q4_m2560.available) ||
            (m == 4096 && ctx->q4_m4096.available) || (m == 8192 && ctx->q4_m8192.available)) {
            auto & state = m == 1024 ? ctx->q4_m1024
                         : m == 2560 ? ctx->q4_m2560
                         : m == 4096 ? ctx->q4_m4096
                         : ctx->q4_m8192;
            // ne[1] may exceed the eight slots one element carries, so the batch is
            // walked in slices. Each dispatch restarts at token 0 of its own output
            // buffer, which is why the de-tile index is local and only the
            // activation and destination pointers advance.
            const int64_t total_tokens = src1->ne[1];
            for (int64_t tok_off = 0; tok_off < total_tokens; tok_off += 8) {
                const int64_t chunk_b = total_tokens - tok_off < 8 ? total_tokens - tok_off : 8;
                const float * act_off = activations + static_cast<size_t>(tok_off) * static_cast<size_t>(k);
                float * dst_off = result + static_cast<size_t>(tok_off) * rows;
                if (!ggml_backend_xdna_run_matrix_shape(ctx, state, q4_rows, expected_q4_bytes,
                        act_off, k, chunk_b, dst_off,
                        rows * static_cast<size_t>(chunk_b) * sizeof(float))) {
                    return GGML_STATUS_FAILED;
                }
            }
            ggml_backend_xdna_spotcheck_q4k(ctx, src0, src1, node, m, k);
            GGML_XDNA_DIAG_ONLY(if (m == 1024) ++ctx->batched_m1024; else if (m == 4096) ++ctx->batched_m4096; else ++ctx->batched_m8192;)
            return GGML_STATUS_SUCCESS;
        }


        // Fallback primitive: one K=2560 dot product per launch.
        GGML_XDNA_DIAG_ONLY(++ctx->fallback_rows;)
        // Quantize/upload the shared activation on the first row, then
        // reuse the persistent Q8_K BO for all remaining rows.
        for (size_t row = 0; row < rows; ++row) {
            const void * q4_row =
                q4_rows +
                row * q4_native_row_bytes;

            if (!ggml_backend_xdna_run_q4k_q8k_k2560(
                    backend,
                    ctx->instructions.data(),
                    static_cast<uint32_t>(
                        ctx->instructions.size()),
                    q4_row,
                    q4_native_row_bytes,
                    activations,
                    static_cast<size_t>(k),
                    row == 0,
                    &result[row]
#if defined(GGML_XDNA_RUNTIME_TRACE)
                    , runtime_trace_node, static_cast<int64_t>(row)
#endif
                    )) {
                std::fprintf(
                    stderr,
                    "ggml_xdna: controlled Q4_K K=2560 MUL_MAT execution failed at row %zu\n",
                    row);
                return GGML_STATUS_FAILED;
            }
        }


        return GGML_STATUS_SUCCESS;
    }

    if (src0->type != GGML_TYPE_I16 ||
        src1->type != GGML_TYPE_I16 ||
        node->type != GGML_TYPE_F32) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled MUL_MAT requires I16 x I16 -> F32\n");
        return GGML_STATUS_FAILED;
    }

    constexpr int64_t size = 256;

    if (src0->ne[0] != size ||
        src0->ne[1] != size ||
        src0->ne[2] != 1 ||
        src0->ne[3] != 1 ||
        src1->ne[0] != size ||
        src1->ne[1] != size ||
        src1->ne[2] != 1 ||
        src1->ne[3] != 1 ||
        node->ne[0] != size ||
        node->ne[1] != size ||
        node->ne[2] != 1 ||
        node->ne[3] != 1) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled MUL_MAT requires 256x256 tensors\n");
        return GGML_STATUS_FAILED;
    }

    if (!ggml_is_contiguous(src0) ||
        !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(node)) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled MUL_MAT requires contiguous tensors\n");
        return GGML_STATUS_FAILED;
    }

    if (src0->data == nullptr ||
        src1->data == nullptr ||
        node->data == nullptr) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled MUL_MAT requires host-accessible tensor data\n");
        return GGML_STATUS_FAILED;
    }


    auto * ctx =
        static_cast<ggml_backend_xdna_backend_context *>(backend->context);

    if (ctx == nullptr || !ggml_backend_xdna_load_instructions(ctx)) {
        return GGML_STATUS_FAILED;
    }

    constexpr size_t elements = 256 * 256;

    const auto * src0_data =
        static_cast<const int16_t *>(src0->data);
    const auto * src1_data =
        static_cast<const int16_t *>(src1->data);

    auto * dst_data =
        static_cast<float *>(node->data);


    // GGML MUL_MAT semantics:
    //
    // dst[m, n] = dot(src0[n, :], src1[m, :])
    //
    // The NPU kernel computes C = A * B, therefore:
    // A = src1
    // B = transpose(src0)
    std::vector<int16_t> src0_transposed(elements);


    for (int64_t row = 0; row < size; ++row) {
        for (int64_t col = 0; col < size; ++col) {
            src0_transposed[
                static_cast<size_t>(col) * size + row] =
                src0_data[
                    static_cast<size_t>(row) * size + col];
        }
    }

    if (!ggml_backend_xdna_run_i16_f32_matmul(
            backend,
            ctx->instructions.data(),
            static_cast<uint32_t>(ctx->instructions.size()),
            src1_data,
            elements,
            src0_transposed.data(),
            elements,
            dst_data,
            elements)) {
        std::fprintf(
            stderr,
            "ggml_xdna: controlled MUL_MAT execution failed\n");
        return GGML_STATUS_FAILED;
    }



    return GGML_STATUS_SUCCESS;
}

static bool ggml_backend_xdna_gate_up_names_match(const char * gate_name, const char * up_name) {
    if (gate_name == nullptr || up_name == nullptr) return false;
    constexpr const char * gate_prefix = "ffn_gate-";
    constexpr const char * up_prefix = "ffn_up-";
    if (std::strncmp(gate_name, gate_prefix, std::strlen(gate_prefix)) != 0 ||
        std::strncmp(up_name, up_prefix, std::strlen(up_prefix)) != 0) return false;
    const char * gate_layer = gate_name + std::strlen(gate_prefix);
    const char * up_layer = up_name + std::strlen(up_prefix);
    return *gate_layer != '\0' && std::strcmp(gate_layer, up_layer) == 0;
}

static bool ggml_backend_xdna_gate_up_nodes_eligible(
        const ggml_tensor * gate, const ggml_tensor * up, int64_t max_tokens) {
    constexpr int64_t k = 2560, m = 9216;
    if (!gate || !up || gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT ||
        !ggml_backend_xdna_gate_up_names_match(ggml_get_name(gate), ggml_get_name(up)) ||
        !gate->src[0] || !gate->src[1] || !up->src[0] || !up->src[1] ||
        gate->src[1] != up->src[1] || gate->src[0] == up->src[0] || gate == up ||
        gate->data == nullptr || up->data == nullptr || gate->data == up->data ||
        gate->src[0]->data == nullptr || up->src[0]->data == nullptr || gate->src[1]->data == nullptr ||
        gate->src[0]->type != GGML_TYPE_Q4_K || up->src[0]->type != GGML_TYPE_Q4_K ||
        gate->src[1]->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
        gate->src[0]->ne[0] != k || up->src[0]->ne[0] != k ||
        gate->src[0]->ne[1] != m || up->src[0]->ne[1] != m ||
        gate->src[1]->ne[0] != k || gate->src[1]->ne[1] < 1 || gate->src[1]->ne[1] > max_tokens ||
        gate->ne[0] != m || up->ne[0] != m || gate->ne[1] != gate->src[1]->ne[1] || up->ne[1] != gate->ne[1] ||
        !ggml_is_contiguous(gate->src[0]) || !ggml_is_contiguous(up->src[0]) ||
        gate->src[0]->ne[2] != 1 || gate->src[0]->ne[3] != 1 || up->src[0]->ne[2] != 1 || up->src[0]->ne[3] != 1 ||
        gate->src[1]->ne[2] != 1 || gate->src[1]->ne[3] != 1 || gate->ne[2] != 1 || gate->ne[3] != 1 || up->ne[2] != 1 || up->ne[3] != 1 ||
        gate->src[0]->nb[1] != 10 * sizeof(block_q4_K) || up->src[0]->nb[1] != 10 * sizeof(block_q4_K) ||
        gate->src[1]->nb[1] != k * sizeof(float) || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        ggml_nbytes(gate->src[0]) != m * 10 * sizeof(block_q4_K) || ggml_nbytes(up->src[0]) != m * 10 * sizeof(block_q4_K) ||
        ggml_nbytes(gate->src[1]) != k * sizeof(float) * gate->ne[1] ||
        ggml_nbytes(gate) != m * sizeof(float) * gate->ne[1] || ggml_nbytes(up) != ggml_nbytes(gate) ||
        !ggml_is_contiguous(gate->src[1]) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(up)) return false;
    return true;
}
static int ggml_backend_xdna_run_gate_up_pair(
        ggml_backend_xdna_backend_context * ctx, const ggml_tensor * gate, const ggml_tensor * up);



static enum ggml_status ggml_backend_xdna_graph_compute(
        ggml_backend_t backend,
        struct ggml_cgraph * cgraph) {
    if (backend == nullptr || cgraph == nullptr) {
        return GGML_STATUS_FAILED;
    }
    auto * ctx = static_cast<ggml_backend_xdna_backend_context *>(backend->context);
    if (ctx != nullptr && ctx->task369_offline_scheduler_preflight) {
        std::fprintf(stderr, "TASK369_OFFLINE_PREFLIGHT_COMPUTE_BLOCKED xrt_open_attempts=0 npu_submissions=0\n");
        return GGML_STATUS_FAILED;
    }

    const int n_nodes =
        ggml_graph_n_nodes(cgraph);

    if (n_nodes == 0) {
        return GGML_STATUS_SUCCESS;
    }

#if defined(GGML_XDNA_RUNTIME_TRACE)
    const bool trace_requested = ggml_backend_xdna_runtime_trace_enabled();
    const uint64_t runtime_graph_id = trace_requested
        ? ggml_backend_xdna_runtime_trace_next_graph_id() : 0;
    const bool runtime_trace_enabled = trace_requested && runtime_graph_id != 0;
    ggml_backend_sched_trace_context scheduler_context{};
    const bool scheduler_context_valid = ggml_backend_sched_trace_context_get(&scheduler_context) &&
        scheduler_context.node_count == n_nodes &&
        scheduler_context.global_node_index_base >= scheduler_context.split_global_node_start &&
        scheduler_context.global_node_index_base + n_nodes <= scheduler_context.split_global_node_end_exclusive &&
        scheduler_context.local_split_node_index_base >= 0 &&
        scheduler_context.local_split_node_index_base + n_nodes <=
            scheduler_context.split_global_node_end_exclusive - scheduler_context.split_global_node_start;
    const ggml_backend_sched_trace_context * scheduler_context_ptr = scheduler_context_valid ? &scheduler_context : nullptr;
#endif
    int compute_nodes = 0;
    unsigned long long xdna_cpu_fallbacks = 0;
    int view_nodes = 0;
    const bool b1_enabled = ggml_xdna_b1_enabled();
    const size_t b1_weights_before = b1_enabled ? ctx->b1_weight_bos.size() : 0;
    const double b1_wait_before = b1_enabled ? ctx->b1_submit_wait_ms : 0;
    int b1_expected = 0;
    int b1_completed = 0;
    if (b1_enabled) {
        for (int i = 0; i < n_nodes; ++i) {
            const auto * node = ggml_graph_node(cgraph, i);
            b1_expected += node != nullptr && ggml_xdna_b1_supports_op(node);
        }
    }

    for (int i = 0; i < n_nodes; ++i) {
        struct ggml_tensor * node =
            ggml_graph_node(
                cgraph,
                i);

        if (node == nullptr) {
            std::fprintf(
                stderr,
                "ggml_xdna: null graph node at index %d\n",
                i);
            return GGML_STATUS_FAILED;
        }

        // Keep this classification exactly aligned with the GGML
        // scheduler's private ggml_is_view_op() helper.
        if (ggml_backend_xdna_is_view_op(node->op)) {
            ++view_nodes;
            continue;
        }
        if (b1_enabled && ggml_xdna_b1_supports_op(node)) {
            const auto status = ggml_backend_xdna_b1_dispatch(backend, node);
            if (status != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_xdna: B1 split coverage failed: completed=%d expected=%d\n",
                             b1_completed, b1_expected);
                return status;
            }
            ++b1_completed;
            ++compute_nodes;
            continue;
        }
        const char * fusion_env = std::getenv("GGML_XDNA_GATE_UP_FUSION");
        if (fusion_env != nullptr && std::strcmp(fusion_env, "1") == 0 && i + 1 < n_nodes) {
            struct ggml_tensor * mate = ggml_graph_node(cgraph, i + 1);
            if (b1_enabled && mate != nullptr && ggml_xdna_b1_supports_op(mate)) {
                mate = nullptr;
            }
            const int64_t max_tokens = ggml_xdna::q4_is_batched(ctx->q4_artifact_profile) ? 8 : 1;
            if (ctx->q4_m9216_available && ggml_backend_xdna_gate_up_nodes_eligible(node, mate, max_tokens)) {
                const int fused = ggml_backend_xdna_run_gate_up_pair(
                    static_cast<ggml_backend_xdna_backend_context *>(backend->context), node, mate);
                if (fused < 0) {
                    std::fprintf(stderr, "ggml_xdna: Gate/Up pair dispatch failed; no individual replay\n");
                    return GGML_STATUS_FAILED;
                }
                if (fused > 0) {
                    ++g_gate_up_fused;
                    ++compute_nodes;
                    GGML_XDNA_DIAG_ONLY(ctx->accepted_q4_nodes += 2;)
                    ++compute_nodes;
                    ++i;
                    continue;
                }
            }
        }
#if defined(GGML_XDNA_RUNTIME_TRACE)
        ggml_backend_xdna_runtime_trace_node trace_node{};
        const ggml_backend_xdna_runtime_trace_node * trace_node_ptr = nullptr;
        if (runtime_trace_enabled && node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr &&
            node->src[1] != nullptr && node->src[0]->type == GGML_TYPE_Q4_K && node->src[0]->ne[0] == 2560) {
            trace_node.graph_id = runtime_graph_id;
            trace_node.node_index = i;
            trace_node.scheduler_graph_id = scheduler_context_valid ? scheduler_context.scheduler_graph_id : 0;
            trace_node.scheduler_split_id = scheduler_context_valid ? scheduler_context.scheduler_split_id : 0;
            trace_node.scheduler_dispatch_id = scheduler_context_valid ? scheduler_context.scheduler_dispatch_id : 0;
            trace_node.global_node_index = scheduler_context_valid
                ? scheduler_context.global_node_index_base + i : 0;
            trace_node.local_split_node_index = scheduler_context_valid
                ? scheduler_context.local_split_node_index_base + i : 0;
            trace_node.split_global_node_start = scheduler_context_valid ? scheduler_context.split_global_node_start : 0;
            trace_node.split_global_node_end_exclusive = scheduler_context_valid ? scheduler_context.split_global_node_end_exclusive : 0;
            trace_node.node_name = ggml_get_name(node);
            trace_node.ggml_op = ggml_op_name(node->op);
            trace_node.m = node->src[0]->ne[1];
            trace_node.k = node->src[0]->ne[0];
            trace_node.rhs = node->src[1]->ne[1];
            trace_node_ptr = &trace_node;
        }
#endif
#if defined(GGML_XDNA_RUNTIME_TRACE)
        if (runtime_trace_enabled) {
            ggml_backend_xdna_scheduler_trace_node_event(scheduler_context_ptr, runtime_graph_id, i, node);
        }
#endif

        // Anything that is not a matmul our kernel owns runs in place on the mapped BO through the
        // CPU delegate: nothing to copy, nothing to synchronise. A matmul of a type we have no
        // kernel for is delegated too, because the single-node path would return SUCCESS without
        // computing it and the numbers would be silently wrong.
        const bool npu_matmul = node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr &&
            (node->src[0]->type == GGML_TYPE_Q8_0 || node->src[0]->type == GGML_TYPE_Q4_K);
        if (ggml_backend_xdna_bo_buft_enabled() && ctx->device_context != nullptr &&
            ctx->device_context->cpu_internal && !npu_matmul) {
            ggml_tensor * single_node = node;
            ggml_cgraph one = {};
            one.size = 1;
            one.n_nodes = 1;
            one.nodes = &single_node;   // nodes is a pointer, not an array
            const auto t_delegate = std::chrono::steady_clock::now();
            const enum ggml_status st = ctx->device_context->cpu_internal->iface.graph_compute(
                ctx->device_context->cpu_internal.get(), &one);
            g_xdna_cpu_delegate_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_delegate).count();
            g_xdna_cpu_delegate_calls += 1;
            if (st != GGML_STATUS_SUCCESS) {
                std::fprintf(stderr, "ggml_xdna: cpu delegate failed on node %d (op=%d)\n",
                             i, static_cast<int>(node->op));
                return st;
            }
            ++compute_nodes;
            continue;
        }

        const auto t_single_node = std::chrono::steady_clock::now();
        enum ggml_status status =
            ggml_backend_xdna_graph_compute_single_node(
                backend,
                node
#if defined(GGML_XDNA_RUNTIME_TRACE)
, trace_node_ptr
#endif
                );
        g_xdna_single_node_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_single_node).count();
        g_xdna_single_node_calls += 1;

        // The kernel refused this node (a shape or a type it has no kernel for). Recover on the
        // CPU delegate, in place on the same mapped BO, instead of failing the whole ubatch.
        if (std::getenv("GGML_XDNA_CENSUS") != nullptr && node->op == GGML_OP_MUL_MAT &&
            node->src[0] != nullptr && node->src[1] != nullptr) {
            static std::set<std::string> gc_seen;
            char k2[320];
            std::snprintf(k2, sizeof(k2),
                          "arrived=%s type=%d K=%lld M=%lld N=%lld buf=%s",
                          status == GGML_STATUS_SUCCESS ? "ran" : "refused",
                          static_cast<int>(node->src[0]->type),
                          static_cast<long long>(node->src[0]->ne[0]),
                          static_cast<long long>(node->src[0]->ne[1]),
                          static_cast<long long>(node->src[1]->ne[1]),
                          node->src[0]->buffer != nullptr
                              ? ggml_backend_buffer_name(node->src[0]->buffer) : "(none)");
            if (gc_seen.insert(k2).second) {
                std::fprintf(stderr, "XDNA_GC_CENSUS %s\n", k2);
            }
        }

        if (node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr && node->src[1] != nullptr) {
            const bool ran = status == GGML_STATUS_SUCCESS;
            ggml_backend_xdna_stats_record(node->src[0]->type, node->src[0]->ne[0],
                                           node->src[0]->ne[1], node->src[1]->ne[1], ran);
            // One probe per (shape, ran/refused): what differs, and whether the output is real.
            if (node->src[0]->type == GGML_TYPE_Q4_K && node->src[0]->ne[0] == 2560 &&
                node->src[0]->ne[1] == 9216) {
                static std::set<std::string> probed;
                char pk[160];
                std::snprintf(pk, sizeof(pk), "%s N=%lld t1=%d c1=%d ne3=%lld",
                              ran ? "ran" : "refused",
                              static_cast<long long>(node->src[1]->ne[1]),
                              static_cast<int>(node->src[1]->type),
                              ggml_is_contiguous(node->src[1]) ? 1 : 0,
                              static_cast<long long>(node->src[1]->ne[3]));
                if (probed.insert(pk).second) {
                    const float * out = ran && node->data != nullptr
                                            ? static_cast<const float *>(node->data) : nullptr;
                    std::fprintf(stderr,
                                 "XDNA_PROBE %s out0=%g out1=%g out2=%g out3=%g src1ne0=%lld\n",
                                 pk, out ? out[0] : 0.0f, out ? out[1] : 0.0f,
                                 out ? out[2] : 0.0f, out ? out[3] : 0.0f,
                                 static_cast<long long>(node->src[1]->ne[0]));
                }
            }
        }

        // Validation mode: a matmul the kernel is supposed to run must fail the ubatch rather
        // than be rescued. Otherwise a run where the NPU computed nothing is indistinguishable
        // from a correct one.
        const bool require_npu = std::getenv("GGML_XDNA_REQUIRE_NPU") != nullptr;
        if (status != GGML_STATUS_SUCCESS && ggml_backend_xdna_bo_buft_enabled() &&
            ctx->device_context != nullptr && ctx->device_context->cpu_internal &&
            !(require_npu && npu_matmul)) {
            ggml_tensor * fb_node = node;
            ggml_cgraph fb = {};
            fb.size = 1;
            fb.n_nodes = 1;
            fb.nodes = &fb_node;
              const auto t_fallback = std::chrono::steady_clock::now();
              status = ctx->device_context->cpu_internal->iface.graph_compute(
                  ctx->device_context->cpu_internal.get(), &fb);
              g_xdna_cpu_delegate_ms += std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_fallback).count();
              g_xdna_cpu_delegate_calls += 1;
            ++xdna_cpu_fallbacks;
            if (status == GGML_STATUS_SUCCESS) {
                ++compute_nodes;
                continue;
            }
        }

        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(
                stderr,
                "ggml_xdna: graph node %d failed "
                "(op=%d)\n",
                i,
                static_cast<int>(node->op));
            return status;
        }

        ++compute_nodes;
    }

    if (b1_expected != 0 || b1_completed != 0) {
        std::fprintf(stderr, "ggml_xdna: B1 split coverage completed=%d expected=%d "
                             "new_weight_bos=%zu submit_wait_ms=%.3f\n",
                     b1_completed, b1_expected, ctx->b1_weight_bos.size() - b1_weights_before,
                     ctx->b1_submit_wait_ms - b1_wait_before);
        if (b1_completed != b1_expected) {
            return GGML_STATUS_FAILED;
        }
    }
    const char * fusion_env = std::getenv("GGML_XDNA_GATE_UP_FUSION");
    if (xdna_cpu_fallbacks > 0) {
        std::fprintf(stderr, "ggml_xdna: %llu node(s) fell back to the CPU delegate\n",
                     static_cast<unsigned long long>(xdna_cpu_fallbacks));
    }

    if (fusion_env != nullptr && std::strcmp(fusion_env, "1") == 0) {
        std::fprintf(stderr, "ggml_xdna: Gate/Up fusion ledger pairs=%llu submissions=%llu total_xrt_submissions=%llu ggml_compute_nodes=%d\n",
            static_cast<unsigned long long>(ctx->gate_up_pairs_fused),
            static_cast<unsigned long long>(ctx->gate_up_submissions),
            static_cast<unsigned long long>(ctx->gate_up_submissions),
            compute_nodes);
    }

    return GGML_STATUS_SUCCESS;
}

static bool ggml_backend_xdna_run_i16_f32_matmul(
        ggml_backend_t backend,
        const uint32_t * instructions,
        uint32_t instruction_count,
        const int16_t * a,
        size_t a_elements,
        const int16_t * b,
        size_t b_elements,
        float * c,
        size_t c_elements) {
    if (backend == nullptr ||
        instructions == nullptr ||
        instruction_count == 0 ||
        a == nullptr ||
        a_elements == 0 ||
        b == nullptr ||
        b_elements == 0 ||
        c == nullptr ||
        c_elements == 0) {
        std::fprintf(stderr, "ggml_xdna: invalid i16-f32 matmul arguments\n");
        return false;
    }

    auto * ctx =
        static_cast<ggml_backend_xdna_backend_context *>(backend->context);

    if (ctx == nullptr ||
        ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr ||
        ctx->kernel == nullptr) {
        std::fprintf(
            stderr,
            "ggml_xdna: i16-f32 matmul requires an initialized XRT kernel\n");
        return false;
    }

    try {
        xrt::device & device =
            *ctx->device_context->xrt_device;

        xrt::kernel & kernel =
            *ctx->kernel;

        xrt::bo bo_instr(
            device,
            static_cast<size_t>(instruction_count) * sizeof(uint32_t),
            XCL_BO_FLAGS_CACHEABLE,
            kernel.group_id(1));

        xrt::bo bo_a(
            device,
            a_elements * sizeof(int16_t),
            XRT_BO_FLAGS_HOST_ONLY,
            kernel.group_id(3));

        xrt::bo bo_b(
            device,
            b_elements * sizeof(int16_t),
            XRT_BO_FLAGS_HOST_ONLY,
            kernel.group_id(4));

        xrt::bo bo_c(
            device,
            c_elements * sizeof(float),
            XRT_BO_FLAGS_HOST_ONLY,
            kernel.group_id(5));

        void * buf_instr = bo_instr.map<void *>();
        std::memcpy(
            buf_instr,
            instructions,
            static_cast<size_t>(instruction_count) * sizeof(uint32_t));
        bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        int16_t * buf_a = bo_a.map<int16_t *>();
        std::memcpy(
            buf_a,
            a,
            a_elements * sizeof(int16_t));
        bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        int16_t * buf_b = bo_b.map<int16_t *>();
        std::memcpy(
            buf_b,
            b,
            b_elements * sizeof(int16_t));
        bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        float * buf_c = bo_c.map<float *>();
        std::memset(
            buf_c,
            0,
            c_elements * sizeof(float));
        bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

        constexpr unsigned int opcode = 3;

        auto run = kernel(
            opcode,
            bo_instr,
            instruction_count,
            bo_a,
            bo_b,
            bo_c);

        const ert_cmd_state completion_state = ggml_backend_xdna_wait_run(run, GGML_XDNA_ERT_WAIT_LIMIT);
        if (completion_state != ERT_CMD_STATE_COMPLETED) {
            std::fprintf(stderr, "ggml_xdna: ggml_backend_xdna_run_i16_f32_matmul M=256 K=256 wait_state=%d expected=%d\n",
                         static_cast<int>(completion_state), static_cast<int>(ERT_CMD_STATE_COMPLETED));
            return false;
        }

        bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        std::memcpy(
            c,
            buf_c,
            c_elements * sizeof(float));

        return true;
    } catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: i16-f32 matmul execution failed: %s\n",
            e.what());
        return false;
    } catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: i16-f32 matmul execution failed: unknown error\n");
        return false;
    }
}

static bool ggml_backend_xdna_init_batched_shape(
        ggml_backend_xdna_backend_context * ctx,
        ggml_backend_xdna_batched_state & state, size_t rows,
        const char * path, const char * instruction_path,
        const char * expected_xclbin,
        const char * expected_instructions) {
    if (ctx == nullptr || ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr || path == nullptr || path[0] == '\0') return false;
    try {
        unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
        if (!ggml_backend_xdna_hash_file_sha256(path, digest)) return false;
        char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
        ggml_backend_xdna_format_sha256(digest, actual);
        if (std::string(actual) != expected_xclbin) {
            std::fprintf(stderr, "ggml_xdna: M=%zu batched XCLBIN fingerprint mismatch: %s\n", rows, actual);
            return false;
        }
        const std::filesystem::path artifact_path(path);
        const std::string inst_path = instruction_path != nullptr && instruction_path[0] != '\0'
            ? instruction_path
            : (artifact_path.parent_path() / "insts.bin").string();
        std::ifstream file(inst_path, std::ios::binary | std::ios::ate);
        const std::streamsize size = file ? file.tellg() : 0;
        if (size <= 0 || size % static_cast<std::streamsize>(sizeof(uint32_t)) != 0) return false;
        state.instructions.resize(static_cast<size_t>(size) / sizeof(uint32_t));
        file.seekg(0, std::ios::beg);
        if (!file.read(reinterpret_cast<char *>(state.instructions.data()), size)) return false;
        ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(state.instructions.data()), static_cast<size_t>(size));
        ggml_backend_xdna_format_sha256(digest, actual);
        if (std::string(actual) != expected_instructions) {
            std::fprintf(stderr, "ggml_xdna: M=%zu batched instruction fingerprint mismatch: %s\n", rows, actual);
            state.instructions.clear(); return false;
        }
        state.rows = rows; state.xclbin_path = path;
        const std::string shape_name = "M" + std::to_string(rows);
        std::string resolved_kernel_name;
        if (!ggml_backend_xdna_acquire_q4_shared_kernel(
                ctx, shape_name.c_str(), state.xclbin_path, ctx->kernel_name.c_str(), false,
                state.xclbin, state.hw_context, state.kernel, resolved_kernel_name)) {
            return false;
        }
        if (resolved_kernel_name != ctx->kernel_name) {
            std::fprintf(stderr, "ggml_xdna: M=%zu kernel identity differs from primary Q4 kernel\n", rows);
            return false;
        }
        state.available = true;
        std::fprintf(stderr, "ggml_xdna: M=%zu batched fast path ready\n", rows);
        return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: M=%zu batched init failed: %s\n", rows, e.what());
        state.available = false; return false;
    } catch (...) { state.available = false; return false; }
}

static ggml_backend_xdna_q4_shape ggml_backend_xdna_q4_shape_from_rows(size_t rows) {
    switch (rows) {
        case 9216: return ggml_backend_xdna_q4_shape::m9216;
        case 4096: return ggml_backend_xdna_q4_shape::m4096;
        case 8192: return ggml_backend_xdna_q4_shape::m8192;
        default:   return ggml_backend_xdna_q4_shape::m1024;
    }
}

// Applies the persistent Q4_K -> 152-byte transport cache when enabled by
// GGML_XDNA_Q4K_TRANSPORT_CACHE or, if disabled/uninitialized, performs the
// exact existing native -> transport conversion directly. Either way,
// `dst_transport` (the mapped Q4 execution BO buffer) ends up holding valid
// transport bytes for `rows` rows; nothing about Q4 BO sync/XRT/output
// changes. `q4_native_rows` is used as the cache key: it is the ggml
// tensor's data pointer, stable for the lifetime of an immutable weight
// tensor within one model/context.
static bool ggml_backend_xdna_q4_cache_apply(
        ggml_backend_xdna_backend_context * ctx,
        ggml_backend_xdna_q4_shape shape,
        const void * q4_native_rows,
        size_t rows,
        void * dst_transport) {
    constexpr size_t block_count = 10;
    constexpr size_t q4_transport_block_bytes = 152;
    constexpr size_t q4_native_row_bytes = block_count * sizeof(block_q4_K);
    constexpr size_t q4_transport_row_bytes = block_count * q4_transport_block_bytes;

    if (ctx == nullptr || q4_native_rows == nullptr || dst_transport == nullptr || rows == 0) {
        return false;
    }

    const size_t native_bytes    = rows * q4_native_row_bytes;
    const size_t transport_bytes = rows * q4_transport_row_bytes;

    auto & cache = ctx->q4_cache;
    if (!cache.env_checked) {
        cache.enabled = ggml_backend_xdna_env_flag_enabled("GGML_XDNA_Q4K_TRANSPORT_CACHE");
        cache.env_checked = true;
        std::fprintf(stderr, "ggml_xdna: Q4 transport cache %s\n", cache.enabled ? "ENABLED" : "disabled");
    }

    auto convert_into = [&](uint8_t * dst) {
        GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
        const auto * native = static_cast<const uint8_t *>(q4_native_rows);
        for (size_t row = 0; row < rows; ++row) {
            const uint8_t * native_row    = native + row * q4_native_row_bytes;
            uint8_t       * transport_row = dst    + row * q4_transport_row_bytes;
            for (size_t block = 0; block < block_count; ++block) {
                block_q4_K b;
                std::memcpy(&b, native_row + block * sizeof(b), sizeof(b));
                uint8_t * out = transport_row + block * q4_transport_block_bytes;
                std::memcpy(out, &b, sizeof(b));
                const float d    = ggml_fp16_to_fp32(b.d);
                const float dmin = ggml_fp16_to_fp32(b.dmin);
                std::memcpy(out + sizeof(b), &d, sizeof(d));
                std::memcpy(out + sizeof(b) + sizeof(d), &dmin, sizeof(dmin));
            }
        }
        GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
        GGML_XDNA_DIAG_ONLY(ctx->timers.q4_conversion_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        GGML_XDNA_DIAG_ONLY(cache.blocks_converted += rows * block_count;)
        GGML_XDNA_DIAG_ONLY(cache.native_bytes_converted += native_bytes;)
        GGML_XDNA_DIAG_ONLY(cache.transport_bytes_generated += transport_bytes;)
    };

    if (!cache.enabled) {
        convert_into(static_cast<uint8_t *>(dst_transport));
        return true;
    }

    auto it = cache.entries.find(q4_native_rows);
    const bool valid_hit =
        it != cache.entries.end() &&
        it->second.m               == rows &&
        it->second.native_bytes    == native_bytes &&
        it->second.transport_bytes == transport_bytes &&
        it->second.transport.size() == transport_bytes;

    ggml_backend_xdna_q4_cache_entry * entry = nullptr;

    if (valid_hit) {
        GGML_XDNA_DIAG_ONLY(++cache.hits;)
        switch (shape) {
            case ggml_backend_xdna_q4_shape::m9216: GGML_XDNA_DIAG_ONLY(++cache.hits_m9216;) break;
            case ggml_backend_xdna_q4_shape::m4096: GGML_XDNA_DIAG_ONLY(++cache.hits_m4096;) break;
            case ggml_backend_xdna_q4_shape::m8192: GGML_XDNA_DIAG_ONLY(++cache.hits_m8192;) break;
            case ggml_backend_xdna_q4_shape::m1024: GGML_XDNA_DIAG_ONLY(++cache.hits_m1024;) break;
        }
        entry = &it->second;
    } else {
        // Miss, or a stale entry whose metadata no longer matches (e.g. a
        // recycled pointer): rebuild safely rather than trust stale bytes.
        GGML_XDNA_DIAG_ONLY(++cache.misses;)
        ggml_backend_xdna_q4_cache_entry fresh;
        fresh.m               = rows;
        fresh.native_bytes    = native_bytes;
        fresh.transport_bytes = transport_bytes;
        fresh.transport.assign(transport_bytes, 0);
        convert_into(fresh.transport.data());
        entry = &(cache.entries[q4_native_rows] = std::move(fresh));
    }

    GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
    std::memcpy(dst_transport, entry->transport.data(), transport_bytes);
    GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
    GGML_XDNA_DIAG_ONLY(ctx->timers.q4_cached_memcpy_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
    GGML_XDNA_DIAG_ONLY(cache.transport_bytes_copied += transport_bytes;)

    return true;
}


static int ggml_backend_xdna_run_gate_up_pair(
        ggml_backend_xdna_backend_context * ctx, const ggml_tensor * gate, const ggml_tensor * up) {
    constexpr size_t rows = 9216, k = 2560;
    constexpr size_t q4_one = rows * 10 * 152, q4_both = 2 * q4_one;
    constexpr size_t q8_token_bytes = 10 * ggml_xdna::q8_g64_block_bytes;
    constexpr size_t q8_tail_offset = 8 * q8_token_bytes;
    const bool batching = ctx != nullptr && ggml_xdna::q4_is_batched(ctx->q4_artifact_profile);
    const size_t q8_bytes = batching ? q8_tail_offset + 16 : 10 * sizeof(block_q8_K);
    const size_t out_one_bytes = rows * sizeof(float) * (batching ? 8 : 1);
    const size_t inst_bytes = batching ? 189876 : 378228;
    constexpr uint32_t opcode = 3;
    const bool bf16_selected = ctx != nullptr && ctx->gate_up_selected_variant == ggml_xdna::gate_up_variant::bf16;
    const auto * artifacts = batching ? ggml_xdna::q4_artifacts(ctx->q4_artifact_profile) : nullptr;
    const char * xclbin_sha = bf16_selected ? ctx->gate_up_bf16_xclbin_sha256.c_str() :
        batching ? artifacts->xclbin_sha256 : "6c8d80d654a981afeea2457d0974086c92b423c1b58a612dc506b62af3f15766";
    const char * inst_sha = batching ? artifacts->instruction_sha256[5] :
        "0eb1a652b48c4951a30804e975a0788081402b965db828a874969bbfd159705c";
    xrt::kernel * selected_kernel = ctx == nullptr ? nullptr : (bf16_selected ? ctx->gate_up_bf16_kernel.get() : ctx->q4_m9216_kernel.get());

    xrt::hw_context * selected_hw_context = ctx == nullptr ? nullptr : (bf16_selected ? ctx->gate_up_bf16_hw_context.get() : ctx->q4_m9216_hw_context.get());
    if (!ctx || !gate || !up || !ctx->device_context || !ctx->device_context->xrt_device ||
        !ctx->q4_m9216_available || !ctx->q4_m9216_kernel || selected_kernel == nullptr ||
        selected_hw_context == nullptr || (batching && bf16_selected)) return bf16_selected ? -1 : 0;
    const char * inst_env = std::getenv("GGML_XDNA_GATE_UP_INSTS");
    if (!inst_env || !*inst_env) return bf16_selected ? -1 : 0;
    if (ctx->gate_up_runtime_attempted && !ctx->gate_up_runtime_initialized) return bf16_selected ? -1 : 0;
    if (!ctx->gate_up_runtime_initialized) ctx->gate_up_runtime_attempted = true;
    bool submitted = false;
    try {
        if (!ctx->gate_up_runtime_initialized) {
            std::ifstream file(inst_env, std::ios::binary | std::ios::ate);
            if (!file || file.tellg() != static_cast<std::streamsize>(inst_bytes)) return bf16_selected ? -1 : 0;
            ctx->gate_up_instructions.resize(inst_bytes / sizeof(uint32_t));
            file.seekg(0);
            if (!file.read(reinterpret_cast<char *>(ctx->gate_up_instructions.data()), inst_bytes)) return bf16_selected ? -1 : 0;
            unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
            char hex[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
            ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(ctx->gate_up_instructions.data()), inst_bytes);
            ggml_backend_xdna_format_sha256(digest, hex);
            if (std::strcmp(hex, inst_sha) != 0) return bf16_selected ? -1 : 0;
            ctx->gate_up_group_instr = selected_kernel->group_id(1);
            ctx->gate_up_group_q4 = selected_kernel->group_id(3);
            ctx->gate_up_group_q8 = selected_kernel->group_id(4);
            ctx->gate_up_group_out = selected_kernel->group_id(5);
            ctx->gate_up_bo_instr = std::make_unique<xrt::bo>(*selected_hw_context, inst_bytes, xrt::bo::flags::cacheable, ctx->gate_up_group_instr);
            ctx->gate_up_bo_q8 = std::make_unique<xrt::bo>(*selected_hw_context, q8_bytes, xrt::bo::flags::host_only, ctx->gate_up_group_q8);
            ctx->gate_up_bo_out = std::make_unique<xrt::bo>(*selected_hw_context, 2 * out_one_bytes, xrt::bo::flags::host_only, ctx->gate_up_group_out);
            std::memcpy(ctx->gate_up_bo_instr->map<void *>(), ctx->gate_up_instructions.data(), inst_bytes);
            ctx->gate_up_buf_q8 = ctx->gate_up_bo_q8->map<void *>();
            ctx->gate_up_buf_out = ctx->gate_up_bo_out->map<float *>();
            ggml_backend_xdna_sync_host_written_bo(*ctx->gate_up_bo_instr, "unified Gate/Up instruction BO");
            ctx->gate_up_runtime_initialized = true;
            std::fprintf(stderr, "XDNA_GATE_UP_RUNTIME_READY variant=%s xclbin_path=%s xclbin_sha256=%s instruction_sha256=%s groups=%u,%u,%u,%u\n",
                ggml_xdna::gate_up_variant_name(ctx->gate_up_selected_variant),
                bf16_selected ? ctx->gate_up_bf16_xclbin_path.c_str() : ctx->q4_m9216_xclbin_path.c_str(),
                xclbin_sha, inst_sha, ctx->gate_up_group_instr, ctx->gate_up_group_q4, ctx->gate_up_group_q8, ctx->gate_up_group_out);
        }
        const void * gate_rows = gate->src[0]->data;
        const void * up_rows = up->src[0]->data;
        auto it = ctx->gate_up_weight_bos.find(gate_rows);
        xrt::bo * q4bo = nullptr;
        if (it != ctx->gate_up_weight_bos.end()) {
            if (it->second.up_rows != up_rows) return bf16_selected ? -1 : 0;
            q4bo = it->second.bo.get();
        } else {
            constexpr size_t cache_limit = 2ull * 1024 * 1024 * 1024;
            if (ctx->gate_up_weight_bo_bytes + q4_both > cache_limit) return bf16_selected ? -1 : 0;
            auto bo = std::make_unique<xrt::bo>(*selected_hw_context, q4_both, xrt::bo::flags::host_only, ctx->gate_up_group_q4);
            auto * mapped = static_cast<uint8_t *>(bo->map<void *>());
            if (!ggml_backend_xdna_q4_cache_apply(ctx, ggml_backend_xdna_q4_shape::m9216, gate_rows, rows, mapped) ||
                !ggml_backend_xdna_q4_cache_apply(ctx, ggml_backend_xdna_q4_shape::m9216, up_rows, rows, mapped + q4_one)) return bf16_selected ? -1 : 0;
            ggml_backend_xdna_sync_host_written_bo(*bo, "DEV-22 combined Gate/Up persistent Q4 BO");
            ggml_backend_xdna_backend_context::gate_up_weight_entry entry;
            entry.up_rows = up_rows;
            entry.bo = std::move(bo);
            it = ctx->gate_up_weight_bos.emplace(gate_rows, std::move(entry)).first;
            ctx->gate_up_weight_bo_bytes += q4_both;
            q4bo = it->second.bo.get();
        }
        const auto * activations = static_cast<const float *>(gate->src[1]->data);
        const auto tokens = static_cast<uint32_t>(gate->ne[1]);
        GGML_ASSERT(tokens >= 1 && tokens <= (batching ? 8u : 1u));
        std::memset(ctx->gate_up_buf_q8, 0, q8_bytes);
        if (batching) {
            auto * packed = static_cast<uint8_t *>(ctx->gate_up_buf_q8);
            for (size_t t = 0; t < tokens; ++t) {
                ggml_xdna::quantize_row_q8_g64(activations + t * k, packed + t * q8_token_bytes, k);
            }
            std::memcpy(packed + q8_tail_offset, &tokens, sizeof(tokens));
        } else {
            quantize_row_q8_K_ref(activations, static_cast<block_q8_K *>(ctx->gate_up_buf_q8), k);
        }
        ggml_backend_xdna_sync_host_written_bo(*ctx->gate_up_bo_q8, "DEV-22 shared Q8 activation BO");
        GGML_XDNA_DIAG_ONLY(const auto gate_up_submit_start = std::chrono::steady_clock::now();)
        auto run = (*selected_kernel)(opcode, *ctx->gate_up_bo_instr,
            static_cast<uint32_t>(ctx->gate_up_instructions.size()), *q4bo, *ctx->gate_up_bo_q8, *ctx->gate_up_bo_out);
        submitted = true;
        ++ctx->gate_up_submissions;
        GGML_XDNA_DIAG_ONLY(++ctx->xrt_runs;)
        const auto state = ggml_backend_xdna_wait_run(run, GGML_XDNA_ERT_WAIT_LIMIT);
        GGML_XDNA_DIAG_ONLY(++ctx->run_waits;)
        GGML_XDNA_DIAG_ONLY(ctx->timers.xrt_submit_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gate_up_submit_start).count();)
        if (state != ERT_CMD_STATE_COMPLETED) return -1;
        GGML_XDNA_DIAG_ONLY(++ctx->run_completed;)
        ctx->gate_up_bo_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        if (batching) {
            ggml_backend_xdna_copy_batch_output(static_cast<float *>(gate->data), ctx->gate_up_buf_out, rows, tokens);
            ggml_backend_xdna_copy_batch_output(static_cast<float *>(up->data),
                ctx->gate_up_buf_out + out_one_bytes / sizeof(float), rows, tokens);
        } else {
            std::memcpy(gate->data, ctx->gate_up_buf_out, out_one_bytes);
            std::memcpy(up->data, ctx->gate_up_buf_out + rows, out_one_bytes);
        }
        ++ctx->gate_up_pairs_fused;
        std::fprintf(stderr, "XDNA_GATE_UP_DISPATCH variant=%s gate_node=%s up_node=%s M=9216 K=2560 rhs=%u kernel=%s xclbin_sha256=%s instruction_sha256=%s\n",
            ggml_xdna::gate_up_variant_name(ctx->gate_up_selected_variant), ggml_get_name(gate), ggml_get_name(up), tokens,
            bf16_selected ? ctx->gate_up_bf16_kernel->get_name().c_str() : ctx->kernel_name.c_str(), xclbin_sha, inst_sha);

        return 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: Gate/Up combined dispatch failed: %s\n", e.what());
        return submitted || bf16_selected ? -1 : 0;
    }
}

static bool ggml_backend_xdna_run_batched_shape(
        ggml_backend_xdna_backend_context * ctx, ggml_backend_xdna_batched_state & state,
        const void * q4_rows, size_t q4_rows_bytes, const float * activations,
        size_t activation_elements, float * result, size_t result_bytes,
        const char * node_name, int64_t k, int64_t rhs
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node
#endif
        ) {
    ggml_xdna_fn_timer fn_timer(&g_xdna_batched_total_ms);
    constexpr size_t block_count = 10, q4_transport_block_bytes = 152;
    constexpr size_t q4_native_row_bytes = block_count * sizeof(block_q4_K);
    constexpr size_t q4_transport_row_bytes = block_count * q4_transport_block_bytes;
    constexpr size_t q8_row_bytes = block_count * sizeof(block_q8_K);
    if (!ctx || !state.available || state.kernel == nullptr || q4_rows == nullptr || activations == nullptr || result == nullptr ||
        q4_rows_bytes != state.rows * q4_native_row_bytes || activation_elements != 2560 || result_bytes != state.rows * sizeof(float)) return false;
#if defined(GGML_XDNA_RUNTIME_TRACE)
    uint64_t trace_submission_id = 0;
    const char * trace_kernel_name = ctx->kernel_name.c_str();
#endif
    try {
        auto & device = *ctx->device_context->xrt_device;
        auto & kernel = *state.kernel;
        const uint32_t instruction_count = static_cast<uint32_t>(state.instructions.size());
        const size_t instruction_bytes = static_cast<size_t>(instruction_count) * sizeof(uint32_t);
        if (!state.bos_initialized) {
            GGML_XDNA_XRT_TRACE(ctx, ("M" + std::to_string(state.rows)).c_str(),
                "BO_SET_CREATE", "ALLOCATE_AND_MAP", "BEGIN", ctx->device_context->q4_shared.get(),
                state.kernel.get(), "NONE", "allocate instruction, Q4, Q8 and output BOs");
            state.bo_instr = std::make_unique<xrt::bo>(device, instruction_count * sizeof(uint32_t), XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
            state.bo_q4 = std::make_unique<xrt::bo>(device, state.rows * q4_transport_row_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
            state.bo_q8 = std::make_unique<xrt::bo>(device, q8_row_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
            state.bo_out = std::make_unique<xrt::bo>(device, state.rows * sizeof(float), XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));
            state.buf_instr = state.bo_instr->map<void *>(); state.buf_q4 = state.bo_q4->map<void *>();
            state.buf_q8 = state.bo_q8->map<void *>(); state.buf_out = state.bo_out->map<float *>();
            std::memcpy(state.buf_instr, state.instructions.data(), instruction_count * sizeof(uint32_t));
            // K=2560 integration: mandatory host ordering rule.
            ggml_backend_xdna_sync_host_written_bo(*state.bo_instr, "K=2560 batched instruction BO (CACHEABLE)");
            state.instruction_count = instruction_count; state.bos_initialized = true;
            GGML_XDNA_XRT_TRACE(ctx, ("M" + std::to_string(state.rows)).c_str(),
                "BO_SET_CREATE", "ALLOCATE_AND_MAP", "PASS", ctx->device_context->q4_shared.get(),
                state.kernel.get(), "NONE", "backend-owned BO set mapped and instruction BO synced");
        }
        else if (state.instruction_count != instruction_count || std::memcmp(state.buf_instr, state.instructions.data(), instruction_count * sizeof(uint32_t)) != 0) return false;
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
        const auto hot_cache_t0 = std::chrono::steady_clock::now();
#endif
        if (!ggml_backend_xdna_q4_cache_apply(ctx, ggml_backend_xdna_q4_shape_from_rows(state.rows), q4_rows, state.rows, state.buf_q4)) {
            return false;
        }
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
        ctx->hot_q4_cache_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - hot_cache_t0).count();
#endif
        {
            std::vector<block_q8_K> q8(block_count); std::memset(q8.data(), 0, q8_row_bytes);
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            const auto hot_q8_t0 = std::chrono::steady_clock::now();
#endif
            quantize_row_q8_K_ref(activations, q8.data(), 2560); std::memcpy(state.buf_q8, q8.data(), q8_row_bytes);
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            ctx->hot_q8_quant_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - hot_q8_t0).count();
#endif
        }
        {
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            const auto hot_t0 = std::chrono::steady_clock::now();
#endif
            ggml_backend_xdna_sync_host_written_bo(*state.bo_q4, "K=2560 batched q4 transport (HOST_ONLY)");
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            ctx->hot_q4_sync_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - hot_t0).count();
            ++ctx->hot_q4_to_device;
#endif
        }
        {
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            const auto hot_t1 = std::chrono::steady_clock::now();
#endif
            ggml_backend_xdna_sync_host_written_bo(*state.bo_q8, "K=2560 batched q8 activation (HOST_ONLY)");
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            ctx->hot_q8_sync_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - hot_t1).count();
#endif
        }
        {
            const size_t shape_index = static_cast<size_t>(ggml_backend_xdna_q4_shape_from_rows(state.rows));
            GGML_XDNA_DIAG_ONLY(auto & timing = ctx->shape_timing[shape_index];)
            GGML_XDNA_DIAG_ONLY(const auto submit_begin = std::chrono::steady_clock::now();)
#if defined(GGML_XDNA_RUNTIME_TRACE)
            trace_submission_id = trace_node == nullptr
                ? 0 : ggml_backend_xdna_runtime_trace_next_submission_id();
#endif
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            const auto hot_submit_t0 = std::chrono::steady_clock::now();
#endif
#if defined(GGML_XDNA_RUNTIME_TRACE)
            auto run = [&]() {
                if (trace_node == nullptr) {
                    return (*state.kernel)(3u, *state.bo_instr, instruction_count, *state.bo_q4, *state.bo_q8, *state.bo_out);
                }
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "KERNEL_CALL_ENTER");
                try {
                    return (*state.kernel)(3u, *state.bo_instr, instruction_count, *state.bo_q4, *state.bo_q8, *state.bo_out);
                } catch (const std::exception & e) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "KERNEL_CALL_EXCEPTION", nullptr, e.what());
                    throw;
                } catch (...) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "KERNEL_CALL_EXCEPTION", nullptr, "unknown exception");
                    throw;
                }
            }();
            if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "KERNEL_CALL_RETURNED");
#else
            auto run = (*state.kernel)(3u, *state.bo_instr, instruction_count, *state.bo_q4, *state.bo_q8, *state.bo_out);
#endif
            GGML_XDNA_DIAG_ONLY(const auto submit_end = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->hot_submit_construct_ms += std::chrono::duration<double, std::milli>(submit_end - submit_begin).count(); )
            GGML_XDNA_DIAG_ONLY(const auto wait_begin = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(++ctx->xrt_runs; ++ctx->run_waits;)
#if defined(GGML_XDNA_RUNTIME_TRACE)
            const ert_cmd_state completion_state = ggml_backend_xdna_runtime_trace_wait(
                trace_node, trace_submission_id, trace_kernel_name, "batched", -1, run, GGML_XDNA_ERT_WAIT_LIMIT);
#else
            const ert_cmd_state completion_state = ggml_backend_xdna_wait_run(run, GGML_XDNA_ERT_WAIT_LIMIT);
#endif
            if (completion_state != ERT_CMD_STATE_COMPLETED) {
                std::fprintf(stderr,
                    "ggml_xdna: ggml_backend_xdna_run_batched_shape M=%zu K=%zu wait_state=%d expected=%d\n",
                    state.rows, k, static_cast<int>(completion_state), static_cast<int>(ERT_CMD_STATE_COMPLETED));
                return false;
            }
            GGML_XDNA_DIAG_ONLY(const auto wait_end = std::chrono::steady_clock::now();)
#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
            ctx->hot_submit_wait_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - hot_submit_t0).count();
            ++ctx->hot_run_count;
#endif
            GGML_XDNA_DIAG_ONLY(timing.wait_ms += std::chrono::duration<double, std::milli>(wait_end - wait_begin).count();)
            GGML_XDNA_DIAG_ONLY(++timing.ops;)
            GGML_XDNA_DIAG_ONLY(ctx->timers.xrt_submit_wait_ms += std::chrono::duration<double, std::milli>(wait_end - submit_begin).count();)
        }
        {
            GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
#if defined(GGML_XDNA_RUNTIME_TRACE)
            if (trace_node != nullptr) {
                try {
        GGML_XDNA_DIAG_ONLY(const auto t_out_sync = std::chrono::steady_clock::now();)
                    state.bo_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        GGML_XDNA_DIAG_ONLY(ctx->hot_out_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_out_sync).count();)
                } catch (const std::exception & e) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", e.what());
                    throw;
                } catch (...) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", "unknown exception");
                    throw;
                }
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "OUTPUT_SYNC_RETURNED", "ERT_CMD_STATE_COMPLETED");
            } else
#endif
        GGML_XDNA_DIAG_ONLY(const auto t_out_sync = std::chrono::steady_clock::now();)
            state.bo_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        GGML_XDNA_DIAG_ONLY(ctx->hot_out_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_out_sync).count();)
            GGML_XDNA_DIAG_ONLY(++ctx->output_from_device;)
            std::memcpy(result, state.buf_out, result_bytes);
#if defined(GGML_XDNA_RUNTIME_TRACE)
            if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "batched", -1, "RESULT_COPY_DONE", "ERT_CMD_STATE_COMPLETED");
#endif
            GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->timers.output_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        }
        return true;
    } catch (...) {
        return false;
    }
}
// persistent Q4_K weights
//
// Returns a persistent, already-filled, already-synced Q4 transport BO for one
// M=9216 weight tensor, or nullptr when the persistent path is disabled,
// unavailable or over budget. On nullptr the caller uses the existing shared
// BO plus the existing per-call convert/cache path, so behaviour is unchanged.
//
// The BO is created on first use of that tensor, filled exactly once through the
// existing lossless, deterministic native Q4_K -> 152-byte transport conversion
// (144-byte GGML block + fp32 d + fp32 dmin), synced to the device exactly once,
// and then reused byte-for-byte by every later token.
static xrt::bo * ggml_backend_xdna_m9216_weight_bo(
        ggml_backend_xdna_backend_context * ctx,
        const void * q4_rows,
        size_t transport_bytes) {
    using entry_t =
        ggml_backend_xdna_backend_context::q4_m9216_weight_bo_entry;

    // The M=9216 weight set is ~897 MiB of transport bytes. 2 GiB leaves
    // headroom for the other shapes while refusing unbounded growth.
    constexpr size_t budget_bytes = 2ull * 1024 * 1024 * 1024;

    if (!ctx->q4_weight_bo_env_checked) {
        const char * v = std::getenv("GGML_XDNA_Q4K_PERSISTENT_WEIGHTS");
        ctx->q4_weight_bo_enabled =
            (v == nullptr) || (std::strcmp(v, "0") != 0);
        ctx->q4_weight_bo_env_checked = true;
        std::fprintf(stderr,
            "ggml_xdna: Q4 persistent weight BOs %s\n",
            ctx->q4_weight_bo_enabled ? "ENABLED" : "disabled");
    }

    if (!ctx->q4_weight_bo_enabled) {
        return nullptr;
    }

    auto it = ctx->q4_m9216_weight_bos.find(q4_rows);
    if (it != ctx->q4_m9216_weight_bos.end()) {
        GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_reuses;)
        return it->second.bo.get();
    }

    if (ctx->q4_weight_bo_bytes + transport_bytes > budget_bytes) {
        GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_cap_hits;)
        return nullptr;
    }

    try {
        auto bo = std::make_unique<xrt::bo>(
            *ctx->device_context->xrt_device,
            transport_bytes,
            XRT_BO_FLAGS_HOST_ONLY,
            ctx->q4_m9216_kernel->group_id(3));

        void * mapped = bo->map<void *>();

        if (!ggml_backend_xdna_q4_cache_apply(
                ctx, ggml_backend_xdna_q4_shape::m9216,
                q4_rows, 9216, mapped)) {
            GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_failures;)
            return nullptr;
        }

        ggml_backend_xdna_sync_host_written_bo(
            *bo, "M=9216 persistent weight BO (HOST_ONLY, one-time)");

        entry_t entry;
        entry.mapped_bytes = transport_bytes;
        entry.bo = std::move(bo);

        auto & stored = ctx->q4_m9216_weight_bos[q4_rows];
        stored = std::move(entry);

        ctx->q4_weight_bo_bytes += transport_bytes;
        GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_creates;)

        return stored.bo.get();
    } catch (const std::exception & e) {
        GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_failures;)
        std::fprintf(stderr,
            "ggml_xdna: persistent weight BO allocation failed (%.2f MiB): %s\n",
            static_cast<double>(transport_bytes) / (1024.0 * 1024.0),
            e.what());
        return nullptr;
    } catch (...) {
        GGML_XDNA_DIAG_ONLY(++ctx->weight_bo_failures;)
        return nullptr;
    }
}

static bool ggml_backend_xdna_run_q4k_q8k_k2560_m9216(
        ggml_backend_t backend,
        const void * q4_rows,
        size_t q4_rows_bytes,
        const float * activations,
        size_t activation_elements,
        float * result,
        size_t result_bytes
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node
#endif
        , const char * node_name, int64_t k, int64_t rhs) {
    ggml_xdna_fn_timer fn_timer(&g_xdna_m9216_total_ms);
    ++g_m9216_calls;
    constexpr size_t rows = 9216;
    constexpr int64_t elements = 2560;
    constexpr size_t block_count = 10;
    constexpr size_t q4_transport_block_bytes = 152;

    static_assert(QK_K == 256, "unexpected QK_K");
    static_assert(sizeof(block_q4_K) == 144, "unexpected Q4_K block size");
    static_assert(sizeof(block_q8_K) == 292, "unexpected Q8_K block size");

    constexpr size_t q4_native_row_bytes =
        block_count * sizeof(block_q4_K);

    constexpr size_t q4_transport_row_bytes =
        block_count * q4_transport_block_bytes;

    constexpr size_t q4_transport_bytes =
        rows * q4_transport_row_bytes;

    constexpr size_t q8_row_bytes =
        block_count * ggml_xdna::q8_g64_block_bytes;   // Q8_G64, what the a8_16 kernel reads

    constexpr size_t output_bytes =
        rows * sizeof(float);

    if (backend == nullptr ||
        q4_rows == nullptr ||
        activations == nullptr ||
        result == nullptr ||
        q4_rows_bytes != rows * q4_native_row_bytes ||
        // both scale with the number of columns: the batched element carries up
        // to eight activations and returns one row per column, while the weights
        // stay one transport row per output row.
        activation_elements != static_cast<size_t>(elements) * static_cast<size_t>(rhs) ||
        result_bytes != output_bytes * static_cast<size_t>(rhs)) {
        std::fprintf(
            stderr,
            "ggml_xdna: invalid M=9216 multi-row Q4_K x Q8_K arguments\n");
        return false;
    }

    auto * ctx =
        static_cast<ggml_backend_xdna_backend_context *>(
            backend->context);

    if (ctx == nullptr ||
        ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr ||
        !ctx->q4_m9216_available ||
        ctx->q4_m9216_kernel == nullptr ||
        ctx->q4_m9216_instructions.empty()) {
        std::fprintf(
            stderr,
            "ggml_xdna: M=9216 multi-row fast path is not initialized\n");
        return false;
    }

    // the batched profile's @q8 element is eight rows plus the token tail, and
    // its output element is eight rows of floats; the single-column profile
    // collapses both to what they were
    const bool batching =
        ctx->device_context != nullptr &&
        ggml_xdna::q4_is_batched(ctx->device_context->active_q4_artifact_profile);
    const size_t q8_element_bytes = batching ? 8 * q8_row_bytes + 16 : q8_row_bytes;
    const size_t out_element_bytes = batching ? 8 * output_bytes : output_bytes;
#if defined(GGML_XDNA_RUNTIME_TRACE)
    uint64_t trace_submission_id = 0;
    const char * trace_kernel_name = ctx->kernel_name.c_str();
#endif


    try {
        xrt::device & device =
            *ctx->device_context->xrt_device;

        xrt::kernel & kernel =
            *ctx->q4_m9216_kernel;

        const uint32_t instruction_count =
            static_cast<uint32_t>(
                ctx->q4_m9216_instructions.size());

        const size_t instruction_bytes =
            static_cast<size_t>(instruction_count) *
            sizeof(uint32_t);

        if (!ctx->q4_m9216_bos_initialized) {
            GGML_XDNA_XRT_TRACE(ctx, "M9216", "BO_SET_CREATE", "ALLOCATE_AND_MAP", "BEGIN",
                ctx->device_context->q4_shared.get(), ctx->q4_m9216_kernel.get(), "NONE",
                "allocate instruction, Q4, Q8 and output BOs");
            auto bo_instr = std::make_unique<xrt::bo>(
                device,
                instruction_bytes,
                XCL_BO_FLAGS_CACHEABLE,
                kernel.group_id(1));

            auto bo_q4 = std::make_unique<xrt::bo>(
                device,
                q4_transport_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(3));

            auto bo_q8 = std::make_unique<xrt::bo>(
                device,
                q8_element_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(4));

            auto bo_out = std::make_unique<xrt::bo>(
                device,
                out_element_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(5));

            void * buf_instr =
                bo_instr->map<void *>();

            void * buf_q4 =
                bo_q4->map<void *>();

            void * buf_q8 =
                bo_q8->map<void *>();

            float * buf_out =
                bo_out->map<float *>();

            std::memcpy(
                buf_instr,
                ctx->q4_m9216_instructions.data(),
                instruction_bytes);

            // K=2560 integration: mandatory host ordering rule.
            ggml_backend_xdna_sync_host_written_bo(
                *bo_instr,
                "K=2560 M=9216 instruction BO (CACHEABLE)");

            ctx->q4_m9216_bo_instr =
                std::move(bo_instr);

            ctx->q4_m9216_bo_q4 =
                std::move(bo_q4);

            ctx->q4_m9216_bo_q8 =
                std::move(bo_q8);

            ctx->q4_m9216_bo_out =
                std::move(bo_out);

            ctx->q4_m9216_buf_instr =
                buf_instr;

            ctx->q4_m9216_buf_q4 =
                buf_q4;

            ctx->q4_m9216_buf_q8 =
                buf_q8;

            ctx->q4_m9216_buf_out =
                buf_out;

            ctx->q4_m9216_instruction_count =
                instruction_count;

            ctx->q4_m9216_bos_initialized =
                true;
            GGML_XDNA_XRT_TRACE(ctx, "M9216", "BO_SET_CREATE", "ALLOCATE_AND_MAP", "PASS",
                ctx->device_context->q4_shared.get(), ctx->q4_m9216_kernel.get(), "NONE",
                "backend-owned BO set mapped and instruction BO synced");
        }
        else if (
            ctx->q4_m9216_instruction_count != instruction_count ||
            std::memcmp(
                ctx->q4_m9216_buf_instr,
                ctx->q4_m9216_instructions.data(),
                instruction_bytes) != 0) {
            std::fprintf(
                stderr,
                "ggml_xdna: persistent M=9216 instruction BO mismatch\n");
            return false;
        }

        // persistent Q4_K weights: prefer this tensor's own
        // persistent, already-filled, already-synced BO.  nullptr means the
        // existing shared BO + per-call convert/sync path below is used.
        xrt::bo * persistent_q4 =
            ggml_backend_xdna_m9216_weight_bo(
                ctx, q4_rows, q4_transport_bytes);

        xrt::bo & bo_q4 =
            persistent_q4 != nullptr
                ? *persistent_q4
                : *ctx->q4_m9216_bo_q4;

        xrt::bo & bo_q8 =
            *ctx->q4_m9216_bo_q8;

        xrt::bo & bo_out =
            *ctx->q4_m9216_bo_out;

        if (persistent_q4 == nullptr) {
            if (!ggml_backend_xdna_q4_cache_apply(
                    ctx, ggml_backend_xdna_q4_shape::m9216,
                    q4_rows, rows, ctx->q4_m9216_buf_q4)) {
                return false;
            }
        }

        {
            GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
            {
                std::vector<uint8_t> q8_blocks(q8_element_bytes);
                std::memset(q8_blocks.data(), 0, q8_element_bytes);
                for (int64_t c = 0; c < rhs; ++c) {
                    ggml_xdna::quantize_row_q8_g64(
                        activations + c * elements,
                        q8_blocks.data() + static_cast<size_t>(c) * q8_row_bytes,
                        elements);
                }
                if (batching) {
                    // the count travels as data: the core loads it from this tail
                    const uint32_t n = static_cast<uint32_t>(rhs);
                    std::memcpy(q8_blocks.data() + 8 * q8_row_bytes, &n, sizeof(n));
                }
                std::memcpy(ctx->q4_m9216_buf_q8, q8_blocks.data(), q8_element_bytes);
            }
            GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->timers.q8_quant_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        }

        if (persistent_q4 == nullptr) {
            GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
            ggml_backend_xdna_sync_host_written_bo(bo_q4, "K=2560 M=9216 q4 transport (HOST_ONLY)");
            GGML_XDNA_DIAG_ONLY(++ctx->q4_to_device;)
            GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->timers.q4_sync_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        }

        {
            GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
            ggml_backend_xdna_sync_host_written_bo(bo_q8, "K=2560 M=9216 q8 activation (HOST_ONLY)");
            GGML_XDNA_DIAG_ONLY(++ctx->q8_to_device;)
            GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->timers.q8_sync_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        }

        constexpr unsigned int opcode = 3;
        {
            GGML_XDNA_DIAG_ONLY(auto & timing = ctx->shape_timing[static_cast<size_t>(ggml_backend_xdna_q4_shape::m9216)];)
            GGML_XDNA_DIAG_ONLY(const auto submit_begin = std::chrono::steady_clock::now();)
#if defined(GGML_XDNA_RUNTIME_TRACE)
            trace_submission_id = trace_node == nullptr
                ? 0 : ggml_backend_xdna_runtime_trace_next_submission_id();
#endif
#if defined(GGML_XDNA_RUNTIME_TRACE)
            auto run = [&]() {
                if (trace_node == nullptr) {
                    return kernel(opcode, *ctx->q4_m9216_bo_instr, instruction_count, bo_q4, bo_q8, bo_out);
                }
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "KERNEL_CALL_ENTER");
                try {
                    return kernel(opcode, *ctx->q4_m9216_bo_instr, instruction_count, bo_q4, bo_q8, bo_out);
                } catch (const std::exception & e) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "KERNEL_CALL_EXCEPTION", nullptr, e.what());
                    throw;
                } catch (...) {
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "KERNEL_CALL_EXCEPTION", nullptr, "unknown exception");
                    throw;
                }
            }();
#else
            auto run = kernel(
                opcode,
                *ctx->q4_m9216_bo_instr,
                instruction_count,
                bo_q4,
                bo_q8,
                bo_out);
#endif
#if defined(GGML_XDNA_RUNTIME_TRACE)
            if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "KERNEL_CALL_RETURNED");
#endif
            GGML_XDNA_DIAG_ONLY(const auto submit_end = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(++ctx->run_constructed;)
            GGML_XDNA_DIAG_ONLY(++ctx->run_live;)
            GGML_XDNA_DIAG_ONLY(ctx->hot_submit_construct_ms += std::chrono::duration<double, std::milli>(submit_end - submit_begin).count(); )
            GGML_XDNA_DIAG_ONLY(const auto wait_begin = std::chrono::steady_clock::now();)
#if defined(GGML_XDNA_RUNTIME_TRACE)
            const ert_cmd_state completion_state = ggml_backend_xdna_runtime_trace_wait(
                trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, run, GGML_XDNA_ERT_WAIT_LIMIT);
#else
            const ert_cmd_state completion_state = ggml_backend_xdna_wait_run(run, GGML_XDNA_ERT_WAIT_LIMIT);
    ++g_m9216_ran;
#endif
            if (completion_state != ERT_CMD_STATE_COMPLETED) {
                std::fprintf(stderr,
                    "ggml_xdna: ggml_backend_xdna_run_q4k_q8k_k2560_m9216 M=9216 K=2560 wait_state=%d expected=%d\n",
                    static_cast<int>(completion_state), static_cast<int>(ERT_CMD_STATE_COMPLETED));
                return false;
            }
            GGML_XDNA_DIAG_ONLY(++ctx->xrt_runs; ++ctx->run_waits;)
            GGML_XDNA_DIAG_ONLY(const auto wait_end = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(++ctx->run_completed;)
            GGML_XDNA_DIAG_ONLY(--ctx->run_live;)
            GGML_XDNA_DIAG_ONLY(++ctx->run_destroyed;)
            GGML_XDNA_DIAG_ONLY(timing.wait_ms += std::chrono::duration<double, std::milli>(wait_end - wait_begin).count();)
            GGML_XDNA_DIAG_ONLY(++timing.ops;)
            GGML_XDNA_DIAG_ONLY(ctx->timers.xrt_submit_wait_ms += std::chrono::duration<double, std::milli>(wait_end - submit_begin).count();)
        }

        {
            GGML_XDNA_DIAG_ONLY(const auto t0 = std::chrono::steady_clock::now();)
            {
#if defined(GGML_XDNA_RUNTIME_TRACE)
                if (trace_node != nullptr) {
                    try {
        GGML_XDNA_DIAG_ONLY(const auto t_out_sync = std::chrono::steady_clock::now();)
                        bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        GGML_XDNA_DIAG_ONLY(ctx->hot_out_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_out_sync).count();)
                    } catch (const std::exception & e) {
                        ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", e.what());
                        throw;
                    } catch (...) {
                        ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", "unknown exception");
                        throw;
                    }
                    ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "OUTPUT_SYNC_RETURNED", "ERT_CMD_STATE_COMPLETED");
                } else
#endif
        GGML_XDNA_DIAG_ONLY(const auto t_out_sync = std::chrono::steady_clock::now();)
                bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
        GGML_XDNA_DIAG_ONLY(ctx->hot_out_sync_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_out_sync).count();)
            }
            GGML_XDNA_DIAG_ONLY(++ctx->output_from_device;)
            if (!batching) {
                std::memcpy(result, ctx->q4_m9216_buf_out, output_bytes);
            } else {
                ggml_backend_xdna_copy_batch_output(result, ctx->q4_m9216_buf_out, rows, static_cast<size_t>(rhs));
            }
#if defined(GGML_XDNA_RUNTIME_TRACE)
            if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "m9216", -1, "RESULT_COPY_DONE", "ERT_CMD_STATE_COMPLETED");
#endif
            GGML_XDNA_DIAG_ONLY(const auto t1 = std::chrono::steady_clock::now();)
            GGML_XDNA_DIAG_ONLY(ctx->timers.output_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();)
        }

        return true;
    }
    catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: M=9216 multi-row execution failed: %s\n",
            e.what());
        return false;
    }
    catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: M=9216 multi-row execution failed: unknown error\n");
        return false;
    }
}
// Whole-matrix driver for the A8-16 batched shapes. The per-row driver below
// launches one row per submission with one-row BOs, which is what the canonical
// kernels took. The a8_16 sequences consume the whole matrix in a single launch
// (memref<rows*1520>, memref<3040>, memref<rows*4>), so a 4-byte output BO let
// them write past it: the spot check then read NaN for M=4096 and zero for
// M=9216. Sizes here come from the sequence signatures, not from the old ABI.
static bool ggml_backend_xdna_run_matrix_shape(
        ggml_backend_xdna_backend_context * bctx,
        ggml_backend_xdna_batched_state & state,
        const void * q4_native_rows,
        size_t q4_native_bytes,
        const float * activations,
        int64_t k,
        int64_t n_tokens,
        float * result,
        size_t dst_bytes) {
    constexpr size_t block_count = 10;
    constexpr size_t q4_transport_row_bytes = block_count * 152;
    constexpr size_t b_max = 8;

    if (bctx == nullptr || bctx->device_context == nullptr ||
        bctx->device_context->xrt_device == nullptr || state.kernel == nullptr ||
        q4_native_rows == nullptr || activations == nullptr || result == nullptr) {
        return false;
    }

    const size_t rows = state.rows;
    const size_t q4_transport_bytes = rows * q4_transport_row_bytes;
    // One element carries b_max activations and the count in a 16-byte tail, at a
    // fixed offset: the kernel reads it there whatever n_tokens is, so the BO
    // geometry does not depend on the batch and never needs re-initialising.
    const size_t token_bytes = block_count * ggml_xdna::q8_g64_block_bytes;   // 3040
    const size_t tail_off    = b_max * token_bytes;                          // 24320
    const size_t q8_row_bytes = tail_off + 16;   // ABI: count plus 12 bytes of padding
    const size_t out_bo_bytes     = rows * b_max * sizeof(float);   // the BO, not the dst

    if (rows == 0 || n_tokens < 1 || n_tokens > static_cast<int64_t>(b_max) ||
        static_cast<size_t>(k) != block_count * QK_K ||
        q4_native_bytes != rows * block_count * sizeof(block_q4_K) ||
        dst_bytes != rows * static_cast<size_t>(n_tokens) * sizeof(float)) {
        // One named tag per condition: a single "return false" cannot say which of
        // the five failed, and the batch profile fails only for n > 1.
        std::fprintf(stderr,
            "XDNA_RMS_REFUSED rows=%zu n=%lld k=%lld q4b=%zu want_q4=%zu dst=%zu want_dst=%zu"
            " [rows0=%d nrang=%d kbad=%d q4bad=%d dstbad=%d]\n",
            rows, (long long) n_tokens, (long long) k,
            q4_native_bytes, rows * block_count * sizeof(block_q4_K),
            dst_bytes, rows * static_cast<size_t>(n_tokens) * sizeof(float),
            (int) (rows == 0),
            (int) (n_tokens < 1 || n_tokens > static_cast<int64_t>(b_max)),
            (int) (static_cast<size_t>(k) != block_count * QK_K),
            (int) (q4_native_bytes != rows * block_count * sizeof(block_q4_K)),
            (int) (dst_bytes != rows * static_cast<size_t>(n_tokens) * sizeof(float)));
        return false;
    }


    auto & device = *bctx->device_context->xrt_device;
    xrt::kernel & kernel = *state.kernel;
    const uint32_t instruction_count = static_cast<uint32_t>(state.instructions.size());
    const size_t instruction_bytes = static_cast<size_t>(instruction_count) * sizeof(uint32_t);
    // xrt::bo throws, and an exception escaping this function terminates the
    // process with 0xC0000409 rather than surfacing as a backend error. The BOs
    // here are larger than the single-vector path's (rows*8*4 and 24336), so a
    // driver refusal is a realistic outcome, not a hypothetical one.
    try {
    if (!state.bos_initialized) {
        auto bo_instr = std::make_unique<xrt::bo>(device, instruction_bytes, XCL_BO_FLAGS_CACHEABLE, kernel.group_id(1));
        auto bo_q4    = std::make_unique<xrt::bo>(device, q4_transport_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(3));
        auto bo_q8    = std::make_unique<xrt::bo>(device, q8_row_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(4));
        auto bo_out   = std::make_unique<xrt::bo>(device, out_bo_bytes, XRT_BO_FLAGS_HOST_ONLY, kernel.group_id(5));

        state.buf_instr = bo_instr->map<void *>();
        state.buf_q4    = bo_q4->map<void *>();
        state.buf_q8    = bo_q8->map<void *>();
        state.buf_out   = bo_out->map<float *>();

        std::memcpy(state.buf_instr, state.instructions.data(), instruction_bytes);
        ggml_backend_xdna_sync_host_written_bo(*bo_instr, "matrix instruction BO");

        state.instruction_count = instruction_count;
        state.bo_instr = std::move(bo_instr);
        state.bo_q4    = std::move(bo_q4);
        state.bo_q8    = std::move(bo_q8);
        state.bo_out   = std::move(bo_out);
        state.bos_initialized = true;
    } else if (state.instruction_count != instruction_count) {
        std::fprintf(stderr, "ggml_xdna: matrix instruction BO mismatch for M=%zu\n", rows);
        return false;
    }

    if (!ggml_backend_xdna_q4_cache_apply(bctx, ggml_backend_xdna_q4_shape_from_rows(rows),
            q4_native_rows, rows, state.buf_q4)) {
        return false;
    }
    ggml_backend_xdna_sync_host_written_bo(*state.bo_q4, "matrix Q4 transport");

    std::memset(state.buf_q8, 0, q8_row_bytes);
    for (int64_t t = 0; t < n_tokens; ++t) {
        ggml_xdna::quantize_row_q8_g64(
            activations + static_cast<size_t>(t) * static_cast<size_t>(k),
            static_cast<uint8_t *>(state.buf_q8) + static_cast<size_t>(t) * token_bytes,
            k);
    }
    const int32_t live = static_cast<int32_t>(n_tokens);
    std::memcpy(static_cast<uint8_t *>(state.buf_q8) + tail_off, &live, sizeof(live));
    ggml_backend_xdna_sync_host_written_bo(*state.bo_q8, "matrix Q8 activation");

    constexpr unsigned int opcode = 3;
    auto run = kernel(opcode, *state.bo_instr, instruction_count,
                      *state.bo_q4, *state.bo_q8, *state.bo_out);
    run.wait();
    state.bo_out->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    ggml_backend_xdna_copy_batch_output(result, state.buf_out, rows, static_cast<size_t>(n_tokens));
    return true;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: M=%zu batched dispatch failed: %s\n", rows, e.what());
        state.bos_initialized = false;
        return false;
    }
}
static bool ggml_backend_xdna_run_q4k_q8k_k2560(
        ggml_backend_t backend,
        const uint32_t * instructions,
        uint32_t instruction_count,
        const void * q4_row,
        size_t q4_row_bytes,
        const float * activations,
        size_t activation_elements,
        bool refresh_activation,
        float * result
#if defined(GGML_XDNA_RUNTIME_TRACE)
        , const ggml_backend_xdna_runtime_trace_node * trace_node, int64_t row_index
#endif
        ) {
    constexpr int64_t elements = 2560;
    constexpr size_t block_count = 10;
    constexpr size_t q4_transport_block_bytes = 152;

    static_assert(QK_K == 256, "unexpected QK_K");
    static_assert(sizeof(block_q4_K) == 144, "unexpected Q4_K block size");
    static_assert(sizeof(block_q8_K) == 292, "unexpected Q8_K block size");

    constexpr size_t q4_native_row_bytes =
        block_count * sizeof(block_q4_K);

    constexpr size_t q4_transport_row_bytes =
        block_count * q4_transport_block_bytes;

    constexpr size_t q8_row_bytes =
        block_count * ggml_xdna::q8_g64_block_bytes;   // Q8_G64, what the a8_16 kernels read

    if (backend == nullptr ||
        instructions == nullptr ||
        instruction_count == 0 ||
        q4_row == nullptr ||
        activations == nullptr ||
        result == nullptr ||
        q4_row_bytes != q4_native_row_bytes ||
        activation_elements != static_cast<size_t>(elements)) {
        std::fprintf(
            stderr,
            "ggml_xdna: invalid Q4_K x Q8_K K=2560 arguments\n");
        return false;
    }

    auto * ctx =
        static_cast<ggml_backend_xdna_backend_context *>(
            backend->context);

    if (ctx == nullptr ||
        ctx->device_context == nullptr ||
        ctx->device_context->xrt_device == nullptr ||
        ctx->kernel == nullptr) {
        std::fprintf(
            stderr,
            "ggml_xdna: Q4_K x Q8_K K=2560 requires an initialized XRT kernel\n");
        return false;
    }

    const auto * q4_native =
        static_cast<const uint8_t *>(q4_row);

    std::vector<uint8_t> q4_transport(
        q4_transport_row_bytes);

    for (size_t block = 0; block < block_count; ++block) {
        block_q4_K native_block;

        std::memcpy(
            &native_block,
            q4_native + block * sizeof(block_q4_K),
            sizeof(native_block));

        uint8_t * dst =
            q4_transport.data() +
            block * q4_transport_block_bytes;

        std::memcpy(
            dst,
            &native_block,
            sizeof(native_block));

        const float d =
            ggml_fp16_to_fp32(native_block.d);

        const float dmin =
            ggml_fp16_to_fp32(native_block.dmin);

        std::memcpy(
            dst + sizeof(block_q4_K),
            &d,
            sizeof(d));

        std::memcpy(
            dst + sizeof(block_q4_K) + sizeof(d),
            &dmin,
            sizeof(dmin));
    }

    std::vector<uint8_t> q8_blocks;

    if (refresh_activation) {
        q8_blocks.resize(q8_row_bytes);

        // quantize_row_q8_g64 writes every field, but keep the zero fill so a
        // short activation cannot leave a stale tail in the row.
        std::memset(
            q8_blocks.data(),
            0,
            q8_row_bytes);

        ggml_xdna::quantize_row_q8_g64(
            activations,
            q8_blocks.data(),
            elements);
    }

    try {
        xrt::device & device =
            *ctx->device_context->xrt_device;

        xrt::kernel & kernel =
            *ctx->kernel;

        const size_t instruction_bytes =
            static_cast<size_t>(instruction_count) *
                sizeof(uint32_t);

        if (!ctx->q4_bos_initialized) {
            GGML_XDNA_XRT_TRACE(ctx, "PER_ROW", "BO_SET_CREATE", "ALLOCATE_AND_MAP", "BEGIN",
                ctx->device_context->q4_shared.get(), ctx->kernel.get(), "NONE",
                "allocate instruction, Q4, Q8 and output BOs");
            auto bo_instr = std::make_unique<xrt::bo>(
                device,
                instruction_bytes,
                XCL_BO_FLAGS_CACHEABLE,
                kernel.group_id(1));

            auto bo_q4 = std::make_unique<xrt::bo>(
                device,
                q4_transport_row_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(3));

            auto bo_q8 = std::make_unique<xrt::bo>(
                device,
                q8_row_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(4));

            auto bo_out = std::make_unique<xrt::bo>(
                device,
                sizeof(float),
                XRT_BO_FLAGS_HOST_ONLY,
                kernel.group_id(5));

            void * buf_instr =
                bo_instr->map<void *>();

            void * buf_q4 =
                bo_q4->map<void *>();

            void * buf_q8 =
                bo_q8->map<void *>();

            float * buf_out =
                bo_out->map<float *>();

            std::memcpy(
                buf_instr,
                instructions,
                instruction_bytes);

            // K=2560 integration: mandatory host ordering rule.
            ggml_backend_xdna_sync_host_written_bo(
                *bo_instr,
                "K=2560 per-row instruction BO (CACHEABLE)");

            ctx->q4_bo_instr = std::move(bo_instr);
            ctx->q4_bo_q4 = std::move(bo_q4);
            ctx->q4_bo_q8 = std::move(bo_q8);
            ctx->q4_bo_out = std::move(bo_out);

            ctx->q4_buf_instr = buf_instr;
            ctx->q4_buf_q4 = buf_q4;
            ctx->q4_buf_q8 = buf_q8;
            ctx->q4_buf_out = buf_out;

            ctx->q4_instruction_count =
                instruction_count;

            ctx->q4_bos_initialized = true;
            GGML_XDNA_XRT_TRACE(ctx, "PER_ROW", "BO_SET_CREATE", "ALLOCATE_AND_MAP", "PASS",
                ctx->device_context->q4_shared.get(), ctx->kernel.get(), "NONE",
                "backend-owned BO set mapped and instruction BO synced");
        }
        else if (
            ctx->q4_instruction_count != instruction_count ||
            std::memcmp(
                ctx->q4_buf_instr,
                instructions,
                instruction_bytes) != 0) {
            std::fprintf(
                stderr,
                "ggml_xdna: persistent Q4_K BO instruction mismatch\n");
            return false;
        }

        xrt::bo & bo_instr =
            *ctx->q4_bo_instr;

        xrt::bo & bo_q4 =
            *ctx->q4_bo_q4;

        xrt::bo & bo_q8 =
            *ctx->q4_bo_q8;

        xrt::bo & bo_out =
            *ctx->q4_bo_out;

        void * buf_q4 =
            ctx->q4_buf_q4;

        void * buf_q8 =
            ctx->q4_buf_q8;

        float * buf_out =
            ctx->q4_buf_out;

        std::memcpy(
            buf_q4,
            q4_transport.data(),
            q4_transport_row_bytes);

        // K=2560 integration: mandatory host ordering rule - flush
        // every host-written HOST_ONLY BO before the launch. The output BO is never
        // written by the host on this path (no prefill), so it needs no pre-launch
        // flush; it is only read back after run.wait().
        ggml_backend_xdna_sync_host_written_bo(
            bo_q4,
            "K=2560 per-row q4 transport (HOST_ONLY)");

        if (refresh_activation) {
            std::memcpy(
                buf_q8,
                q8_blocks.data(),
                q8_row_bytes);

            ggml_backend_xdna_sync_host_written_bo(
                bo_q8,
                "K=2560 per-row q8 activation (HOST_ONLY)");
        }


        constexpr unsigned int opcode = 3;

#if defined(GGML_XDNA_RUNTIME_TRACE)
        const uint64_t trace_submission_id = trace_node == nullptr
            ? 0 : ggml_backend_xdna_runtime_trace_next_submission_id();
        const char * trace_kernel_name = ctx->kernel_name.c_str();
#endif
#if defined(GGML_XDNA_RUNTIME_TRACE)
        auto run = [&]() {
            if (trace_node == nullptr) {
                return kernel(opcode, bo_instr, instruction_count, bo_q4, bo_q8, bo_out);
            }
            ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "KERNEL_CALL_ENTER");
            try {
                return kernel(opcode, bo_instr, instruction_count, bo_q4, bo_q8, bo_out);
            } catch (const std::exception & e) {
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "KERNEL_CALL_EXCEPTION", nullptr, e.what());
                throw;
            } catch (...) {
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "KERNEL_CALL_EXCEPTION", nullptr, "unknown exception");
                throw;
            }
        }();
        if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "KERNEL_CALL_RETURNED");
#else
        auto run = kernel(
            opcode,
            bo_instr,
            instruction_count,
            bo_q4,
            bo_q8,
            bo_out);
#endif

#if defined(GGML_XDNA_RUNTIME_TRACE)
        const ert_cmd_state completion_state = ggml_backend_xdna_runtime_trace_wait(
            trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, run, GGML_XDNA_ERT_WAIT_LIMIT);
#else
        const ert_cmd_state completion_state = ggml_backend_xdna_wait_run(run, GGML_XDNA_ERT_WAIT_LIMIT);
#endif
        if (completion_state != ERT_CMD_STATE_COMPLETED) {
            std::fprintf(stderr, "ggml_xdna: ggml_backend_xdna_run_q4k_q8k_k2560 M=1 K=2560 wait_state=%d expected=%d\n",
                         static_cast<int>(completion_state), static_cast<int>(ERT_CMD_STATE_COMPLETED));
            return false;
        }

#if defined(GGML_XDNA_RUNTIME_TRACE)
        if (trace_node != nullptr) {
            try {
                bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
            } catch (const std::exception & e) {
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", e.what());
                throw;
            } catch (...) {
                ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "OUTPUT_SYNC_EXCEPTION", "ERT_CMD_STATE_COMPLETED", "unknown exception");
                throw;
            }
            ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "OUTPUT_SYNC_RETURNED", "ERT_CMD_STATE_COMPLETED");
        } else
#endif
        bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

        *result = *buf_out;
#if defined(GGML_XDNA_RUNTIME_TRACE)
        if (trace_node != nullptr) ggml_backend_xdna_runtime_trace_event(*trace_node, trace_submission_id, trace_kernel_name, "per_row", row_index, "RESULT_COPY_DONE", "ERT_CMD_STATE_COMPLETED");
#endif

        return true;
    }
    catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: Q4_K x Q8_K K=2560 execution failed: %s\n",
            e.what());
        return false;
    }
    catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: Q4_K x Q8_K K=2560 execution failed: unknown error\n");
        return false;
    }
}

static struct ggml_backend_i ggml_backend_xdna_i = {
    /* .get_name                = */ ggml_backend_xdna_get_name,
    /* .free                    = */ ggml_backend_xdna_free,
    /* .set_tensor_async        = */ nullptr,
    /* .get_tensor_async        = */ nullptr,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ nullptr,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_xdna_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

static ggml_guid_t ggml_backend_xdna_guid(void) {
    static ggml_guid guid = {
        0x58, 0x44, 0x4e, 0x41,
        0x2d, 0x47, 0x47, 0x4d,
        0x4c, 0x2d, 0x58, 0x52,
        0x54, 0x2d, 0x30, 0x31
    };

    return &guid;
}

static bool ggml_backend_xdna_init_bf16_gate_up_kernel(
        ggml_backend_xdna_backend_context * ctx, const std::string & path,
        const std::vector<char> & loaded_bytes) {
    if (ctx == nullptr || ctx->device_context == nullptr || ctx->device_context->xrt_device == nullptr ||
        ctx->device_context->q4_shared == nullptr || ctx->q4_m9216_kernel == nullptr ||
        ctx->q4_artifact_profile != ggml_xdna::q4_artifact_profile::a8_16) {
        std::fprintf(stderr, "ggml_xdna: BF16 Gate/Up XRT context is unavailable or incompatible\n");
        return false;
    }
    auto resources = ctx->device_context->q4_shared;
    std::string normalized_path;
    std::lock_guard<std::mutex> lock(resources->resource_mutex);
    auto fail = [&](const char * message) {
        resources->gate_up_bf16_failure_latched = true;
        resources->gate_up_bf16_failure_message = message != nullptr ? message : "unknown BF16 Gate/Up XRT resource failure";
        std::fprintf(stderr, "ggml_xdna: BF16 Gate/Up initialization failed: %s\n", resources->gate_up_bf16_failure_message.c_str());
        return false;
    };
    if (resources->gate_up_bf16_failure_latched) {
        std::fprintf(stderr, "ggml_xdna: BF16 Gate/Up initialization failed: %s\n", resources->gate_up_bf16_failure_message.c_str());
        return false;
    }
    try {
        normalized_path = std::filesystem::absolute(path).lexically_normal().string();
        if (resources->gate_up_bf16_hw_context != nullptr) {
            if (resources->gate_up_bf16_xclbin == nullptr ||
                resources->gate_up_bf16_path != normalized_path ||
                resources->gate_up_bf16_sha256 != ggml_xdna::BF16_GATE_UP_XCLBIN_SHA256 ||
                resources->gate_up_bf16_registration_count != 1 ||
                resources->gate_up_bf16_registered_uuid != resources->gate_up_bf16_uuid ||
                resources->gate_up_bf16_xclbin->get_uuid().to_string() != resources->gate_up_bf16_uuid ||
                resources->gate_up_bf16_hw_context->get_xclbin_uuid().to_string() != resources->gate_up_bf16_uuid) {
                return fail("cached BF16 XCLBIN/registration/context identity mismatch");
            }
        } else {
            if (resources->gate_up_bf16_registration_count != 0 || !resources->gate_up_bf16_registered_uuid.empty()) {
                return fail("BF16 XCLBIN registration state is incomplete");
            }
            auto xclbin = std::make_shared<xrt::xclbin>(loaded_bytes);
            const std::string xclbin_uuid = xclbin->get_uuid().to_string();
            const auto kernels = xclbin->get_kernels();
            const auto kernel = std::find_if(kernels.begin(), kernels.end(), [&](const xrt::xclbin::kernel & candidate) {
                return candidate.get_name().rfind(ctx->kernel_name, 0) == 0;
            });
            if (kernel == kernels.end()) return fail("MLIR_AIE kernel missing from pinned BF16 XCLBIN");
            const xrt::uuid registered_uuid = ctx->device_context->xrt_device->register_xclbin(*xclbin);
            if (registered_uuid.to_string() != xclbin_uuid) return fail("registered BF16 XCLBIN UUID mismatch");
            auto hw_context = std::make_shared<xrt::hw_context>(*ctx->device_context->xrt_device, registered_uuid);
            if (hw_context->get_xclbin_uuid().to_string() != xclbin_uuid) return fail("BF16 hardware context UUID mismatch");
            resources->gate_up_bf16_path = normalized_path;
            resources->gate_up_bf16_sha256 = ggml_xdna::BF16_GATE_UP_XCLBIN_SHA256;
            resources->gate_up_bf16_uuid = xclbin_uuid;
            resources->gate_up_bf16_registered_uuid = registered_uuid.to_string();
            resources->gate_up_bf16_xclbin = std::move(xclbin);
            resources->gate_up_bf16_hw_context = std::move(hw_context);
            resources->gate_up_bf16_registration_count = 1;
        }
        const auto kernels = resources->gate_up_bf16_xclbin->get_kernels();
        const auto kernel_info = std::find_if(kernels.begin(), kernels.end(), [&](const xrt::xclbin::kernel & candidate) {
            return candidate.get_name().rfind(ctx->kernel_name, 0) == 0;
        });
        if (kernel_info == kernels.end()) return fail("MLIR_AIE kernel missing from pinned BF16 XCLBIN");
        const std::string resolved_name = kernel_info->get_name();
        auto kernel = std::make_unique<xrt::kernel>(*resources->gate_up_bf16_hw_context, resolved_name);
        const auto * fp32_artifacts = ggml_xdna::q4_artifacts(ctx->q4_artifact_profile);
        const char * fp32_sha256 = fp32_artifacts != nullptr ? fp32_artifacts->xclbin_sha256 : "UNAVAILABLE";
        const std::string fp32_context_uuid = ctx->q4_m9216_hw_context != nullptr
            ? ctx->q4_m9216_hw_context->get_xclbin_uuid().to_string() : "UNAVAILABLE";
        const std::string bf16_context_uuid = resources->gate_up_bf16_hw_context->get_xclbin_uuid().to_string();
        std::string fp32_cu_name = "UNAVAILABLE";
        if (ctx->q4_m9216_xclbin != nullptr) {
            const auto fp32_kernels = ctx->q4_m9216_xclbin->get_kernels();
            const auto fp32_info = std::find_if(fp32_kernels.begin(), fp32_kernels.end(), [&](const xrt::xclbin::kernel & candidate) {
                return candidate.get_name() == ctx->q4_m9216_kernel->get_name();
            });
            if (fp32_info != fp32_kernels.end()) {
                const auto fp32_cus = fp32_info->get_cus();
                if (!fp32_cus.empty()) fp32_cu_name = fp32_cus.front().get_name();
            }
        }
        const auto bf16_cus = kernel_info->get_cus();
        const std::string bf16_cu_name = bf16_cus.empty() ? "UNAVAILABLE" : bf16_cus.front().get_name();
        constexpr int group_args[] = {1, 3, 4, 5};
        constexpr const char * group_names[] = {"instr", "bo0", "bo1", "bo2"};
        constexpr const char * group_types[] = {"char *", "void*", "void*", "void*"};
        constexpr const char * group_memories[] = {"SRAM", "HOST", "HOST", "HOST"};
        const auto fp32_kernels = ctx->q4_m9216_xclbin->get_kernels();
        const auto fp32_info = std::find_if(fp32_kernels.begin(), fp32_kernels.end(), [&](const xrt::xclbin::kernel & candidate) {
            return candidate.get_name() == ctx->q4_m9216_kernel->get_name();
        });
        if (fp32_info == fp32_kernels.end() || fp32_info->get_cus().empty() || bf16_cus.empty())
            return fail("Gate/Up ABI validation could not resolve each XCLBIN compute unit");
        if (resolved_name != "MLIR_AIE" || fp32_info->get_name() != "MLIR_AIE")
            return fail("Gate/Up ABI validation resolved an unexpected kernel identity");
        if (resources->gate_up_bf16_uuid != "4a6f2f6c-727d-a8a2-fbba-3ade9bbbb015" ||
            ctx->q4_m9216_xclbin->get_uuid().to_string() != "596794a6-74b7-8dcc-49b9-587105189b60")
            return fail("Gate/Up ABI validation XCLBIN UUID does not match pinned image");
        for (int arg_index : group_args) {
            const size_t i = static_cast<size_t>(std::find(std::begin(group_args), std::end(group_args), arg_index) - std::begin(group_args));
            for (const auto & image : {std::pair<const char *, const xrt::xclbin::kernel *>{"FP32", &*fp32_info},
                                      {"BF16", &*kernel_info}}) {
                const auto arg = image.second->get_arg(arg_index);
                const auto memories = arg.get_mems();
                if (arg.get_index() != static_cast<size_t>(arg_index) || arg.get_name() != group_names[i] ||
                    arg.get_host_type() != group_types[i] || memories.size() != 1 ||
                    memories.front().get_tag() != group_memories[i]) {
                    std::fprintf(stderr, "XDNA_GATE_UP_GROUP_ABI image=%s arg_index=%d name=%s expected_name=%s expected_type=%s expected_memory=%s status=METADATA_FAIL phase=PRE_BO_ALLOCATION\n",
                        image.first, arg_index, arg.get_name().c_str(), group_names[i], group_types[i], group_memories[i]);
                    return fail("Gate/Up per-context argument metadata/connectivity ABI mismatch");
                }
                int group = -1;
                try { group = (image.first[0] == 'F' ? *ctx->q4_m9216_kernel : *kernel).group_id(arg_index); }
                catch (const std::exception & e) {
                    std::fprintf(stderr, "XDNA_GATE_UP_GROUP_ABI image=%s arg_index=%d status=QUERY_EXCEPTION phase=PRE_BO_ALLOCATION error=%s\n", image.first, arg_index, e.what());
                    throw;
                }
                if (group < 0) return fail("Gate/Up per-context group query returned an unresolved group");
                std::fprintf(stderr, "XDNA_GATE_UP_GROUP_ABI image=%s arg_index=%d meaning=%s group=%d kernel=%s cu=%s context_uuid=%s status=PASS phase=PRE_BO_ALLOCATION\n",
                    image.first, arg_index, group_names[i], group, image.second->get_name().c_str(),
                    image.second->get_cus().front().get_name().c_str(),
                    image.first[0] == 'F' ? fp32_context_uuid.c_str() : bf16_context_uuid.c_str());
            }
        }
        std::fprintf(stderr, "XDNA_GATE_UP_GROUP_ABI_CHECK status=PASS policy=FAIL_CLOSED comparison=PER_CONTEXT_METADATA_AND_GROUP_RESOLUTION phase=PRE_BO_ALLOCATION\n");
        ctx->gate_up_bf16_xclbin = resources->gate_up_bf16_xclbin;
        ctx->gate_up_bf16_hw_context = resources->gate_up_bf16_hw_context;
        ctx->gate_up_bf16_kernel = std::move(kernel);
        ctx->gate_up_bf16_xclbin_path = resources->gate_up_bf16_path;
        ctx->gate_up_bf16_xclbin_sha256 = resources->gate_up_bf16_sha256;
        const auto * artifacts = ggml_xdna::q4_artifacts(ctx->q4_artifact_profile);
        std::fprintf(stderr,
            "XDNA_GATE_UP_VARIANT_LOADED variant=bf16 xclbin_path=%s xclbin_sha256=%s xclbin_bytes=%zu kernel=%s "
            "streams_m1024=%s streams_m4096=%s streams_m8192=%s streams_m9216=%s streams_gate_up_m9216=%s "
            "gate_up_shape=M9216,K2560,rhs=1 abi_memory_groups=PASS\n",
            ctx->gate_up_bf16_xclbin_path.c_str(), ctx->gate_up_bf16_xclbin_sha256.c_str(), loaded_bytes.size(), resolved_name.c_str(),
            artifacts->instruction_sha256[0], artifacts->instruction_sha256[1], artifacts->instruction_sha256[2],
            artifacts->instruction_sha256[3], artifacts->instruction_sha256[4],
            artifacts->instruction_sha256[5]);
        return true;
    } catch (const std::exception & e) {
        return fail(e.what());
    } catch (...) {
        return fail("unknown exception while registering BF16 Gate/Up XCLBIN");
    }
}

static bool
ggml_backend_xdna_init_q4k_q8k_k2560_m9216(
        ggml_backend_xdna_backend_context * ctx,
        const char * xclbin_path, const char * instruction_path,
        const char * expected_instructions_hex) {
    if (ctx == nullptr ||
        xclbin_path == nullptr ||
        xclbin_path[0] == '\0') {
        return false;
    }

    const auto * artifact_profile = ggml_xdna::q4_artifacts(ctx->q4_artifact_profile);
    if (artifact_profile == nullptr) return false;

    ctx->q4_m9216_xclbin_path =
        xclbin_path;

    const std::filesystem::path artifact_path(
        ctx->q4_m9216_xclbin_path);

    ctx->q4_m9216_instructions_path =
        instruction_path != nullptr && instruction_path[0] != '\0'
            ? instruction_path
            : (artifact_path.parent_path() / "insts.bin").string();
    unsigned char actual_xclbin[
        GGML_XDNA_SHA256_DIGEST_SIZE];

    if (!ggml_backend_xdna_hash_file_sha256(
            ctx->q4_m9216_xclbin_path,
            actual_xclbin)) {
        return false;
    }

    char actual_xclbin_hex[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
    ggml_backend_xdna_format_sha256(actual_xclbin, actual_xclbin_hex);
    if (std::strcmp(actual_xclbin_hex, artifact_profile->xclbin_sha256) != 0) {
        std::fprintf(stderr,
            "ggml_xdna: M=9216 XCLBIN fingerprint mismatch for %s: %s\n",
            artifact_profile->name, actual_xclbin_hex);
        return false;
    }

    try {
        std::ifstream file(
            ctx->q4_m9216_instructions_path,
            std::ios::binary |
                std::ios::ate);

        if (!file) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed to open M=9216 instructions: %s\n",
                ctx->q4_m9216_instructions_path.c_str());
            return false;
        }

        const std::streamsize size =
            file.tellg();

        if (size <= 0 ||
            size % static_cast<std::streamsize>(
                sizeof(uint32_t)) != 0) {
            std::fprintf(
                stderr,
                "ggml_xdna: invalid M=9216 instruction file size\n");
            return false;
        }

        ctx->q4_m9216_instructions.resize(
            static_cast<size_t>(size) /
            sizeof(uint32_t));

        file.seekg(
            0,
            std::ios::beg);

        if (!file.read(
                reinterpret_cast<char *>(
                    ctx->q4_m9216_instructions.data()),
                size)) {
            std::fprintf(
                stderr,
                "ggml_xdna: failed to read M=9216 instructions\n");

            ctx->q4_m9216_instructions.clear();
            return false;
        }

        unsigned char actual_instructions[
            GGML_XDNA_SHA256_DIGEST_SIZE];

        ggml_xdna_sha256_hash(
            actual_instructions,
            reinterpret_cast<const unsigned char *>(
                ctx->q4_m9216_instructions.data()),
            ctx->q4_m9216_instructions.size() *
                sizeof(uint32_t));

        char actual_hex[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
        ggml_backend_xdna_format_sha256(actual_instructions, actual_hex);
        if (expected_instructions_hex == nullptr ||
            std::strcmp(actual_hex, expected_instructions_hex) != 0) {
            std::fprintf(stderr,
                "ggml_xdna: M=9216 instruction fingerprint mismatch\n"
                "ggml_xdna: actual SHA256: %s\n"
                "ggml_xdna: instruction file: %s\n",
                actual_hex, ctx->q4_m9216_instructions_path.c_str());
            ctx->q4_m9216_instructions.clear();
            return false;
        }

        std::string resolved_name;
        if (!ggml_backend_xdna_acquire_q4_shared_kernel(
                ctx, "M9216", ctx->q4_m9216_xclbin_path, ctx->kernel_name.c_str(), false,
                ctx->q4_m9216_xclbin, ctx->q4_m9216_hw_context,
                ctx->q4_m9216_kernel, resolved_name)) {
            return false;
        }
        if (resolved_name != ctx->kernel_name) {
            std::fprintf(stderr, "ggml_xdna: M=9216 kernel identity differs from primary Q4 kernel\n");
            return false;
        }

        ctx->q4_m9216_available =
            true;

        std::fprintf(
            stderr,
            "ggml_xdna: M=9216 multi-row fast path ready: "
            "%zu instruction words, kernel %s\n",
            ctx->q4_m9216_instructions.size(),
            resolved_name.c_str());

        return true;
    }
    catch (const std::exception & e) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to initialize M=9216 fast path: %s\n",
            e.what());

        ctx->q4_m9216_available =
            false;

        return false;
    }
    catch (...) {
        std::fprintf(
            stderr,
            "ggml_xdna: failed to initialize M=9216 fast path: "
            "unknown error\n");

        ctx->q4_m9216_available =
            false;

        return false;
    }
}
// __fastfail bypasses SEH, vectored handlers and signal(SIGABRT): by the time it
// raises, nothing can observe it. std::terminate and the CRT invalid-parameter
// path both run *before* the fail, so they are the only hooks that can print.
// No allocation, no std::string, no iostream: this runs while the process is
// already dying, and a second exception here would replace the dump with silence.
static void ggml_backend_xdna_terminate_dump() {
    std::fprintf(stderr, "\nXDNA_TERMINATE: process is terminating\n");
    if (auto eptr = std::current_exception()) {
        try {
            std::rethrow_exception(eptr);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "XDNA_TERMINATE what: %s\n", e.what());
        } catch (...) {
            std::fprintf(stderr, "XDNA_TERMINATE what: (non-std exception)\n");
        }
    } else {
        std::fprintf(stderr, "XDNA_TERMINATE what: (no active exception)\n");
    }
    void * frames[32] = {};
    const unsigned short n = CaptureStackBackTrace(0, 32, frames, nullptr);
    for (unsigned short i = 0; i < n; ++i) {
        std::fprintf(stderr, "XDNA_TERMINATE frame[%u] %p\n", (unsigned) i, frames[i]);
    }
    std::fflush(stderr);
    std::abort();
}

static void ggml_backend_xdna_invalid_parameter(const wchar_t *, const wchar_t *,
                                                const wchar_t *, unsigned int line,
                                                uintptr_t) {
    std::fprintf(stderr, "XDNA_INVALID_PARAM line=%u\n", line);
    void * frames[32] = {};
    const unsigned short n = CaptureStackBackTrace(0, 32, frames, nullptr);
    for (unsigned short i = 0; i < n; ++i) {
        std::fprintf(stderr, "XDNA_INVALID_PARAM frame[%u] %p\n", (unsigned) i, frames[i]);
    }
    std::fflush(stderr);
    std::abort();
}

static void ggml_backend_xdna_install_crash_hooks() {
    static std::atomic<bool> installed{false};
    if (installed.exchange(true)) return;
    std::set_terminate(ggml_backend_xdna_terminate_dump);
    _set_invalid_parameter_handler(ggml_backend_xdna_invalid_parameter);
}

// defined further down, next to the B1 dispatch it belongs to
static void b1_register_census(void);

static ggml_backend_t ggml_backend_xdna_device_init(
        ggml_backend_dev_t dev,
        const char * params) {
    // Installed before anything touches the device: the fastfail happens during
    // model load, so an hook registered later would miss it entirely.
    ggml_backend_xdna_install_crash_hooks();
    // The census hook is registered here, at device init, and not on the first dispatch: a hook
    // registered by the first dispatch misses the first graph, because that graph's census runs
    // before its own dispatch does. Same reason as the crash hooks above.
    // observed, not assumed: whether the opt-in reached this process at all
    {
        const char * flag = std::getenv("GGML_XDNA_B1");
        const char * dir = std::getenv("GGML_XDNA_B1_DIR");
        std::fprintf(stderr, "ggml_xdna: B1 init flag=%s enabled=%d dir=%s\n",
                     flag != nullptr ? flag : "(unset)",
                     ggml_xdna_b1_enabled() ? 1 : 0,
                     dir != nullptr ? dir : "(unset)");
    }
    if (ggml_xdna_b1_enabled()) {
        b1_register_census();
    }
    ggml_backend_xdna_context * device_ctx =
        ggml_backend_xdna_get_context(dev);


#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    const bool task352_mode = params != nullptr && std::strcmp(params, "task352-atomic-ffn-q4-one-shot") == 0;
#else
    const bool task352_mode = false;
#endif
    const char * offline_env = std::getenv("GGML_XDNA_OFFLINE_SCHEDULER_PREFLIGHT");
    const bool offline_preflight = offline_env != nullptr && std::strcmp(offline_env, "1") == 0;
    if (device_ctx == nullptr || device_ctx->xrt_session == nullptr || device_ctx->q4_shared == nullptr) return nullptr;
    if (offline_preflight) {
        ggml_backend_xdna_atomic_ffn_config config;
        if (!ggml_backend_xdna_atomic_ffn_preflight(device_ctx, &config)) {
        (void) config;
            std::fprintf(stderr, "TASK369_OFFLINE_PREFLIGHT_BACKEND status=FAIL reason=artifact_preflight_failed xrt_open_attempts=0\n");
            return nullptr;
        }
        std::fprintf(stderr, "TASK370_FFN_STREAMS_RESOLVED q4=%s q6=%s xclbin=%s xrt_opens=0 submissions=0\n",
            config.q4_instructions.c_str(), config.q6_instructions.c_str(), config.xclbin.c_str());
        std::lock_guard<std::mutex> lock(device_ctx->q4_shared->state_mutex);
        if (device_ctx->active_backend_count != 0) return nullptr;
        auto * backend_ctx = new ggml_backend_xdna_backend_context;
        backend_ctx->device_context = device_ctx;
        backend_ctx->kernel_profile = ggml_backend_xdna_kernel_profile::q4k_q8k_k2560;
        backend_ctx->device_profile_registered = true;
        backend_ctx->task369_offline_scheduler_preflight = true;
        device_ctx->task369_offline_scheduler_preflight = true;
        device_ctx->active_profile = ggml_backend_xdna_kernel_profile::q4k_q8k_k2560;
        device_ctx->active_q4_artifact_profile = ggml_xdna::q4_artifact_profile::a8_16;
        device_ctx->q4_m9216_available = true;
        ++device_ctx->active_backend_count;
        std::fprintf(stderr, "TASK369_OFFLINE_PREFLIGHT_BACKEND status=PASS xrt_open_attempts=0 npu_submissions=0\n");
        return new ggml_backend{ggml_backend_xdna_guid(), ggml_backend_xdna_i, dev, backend_ctx};
    }
    std::lock_guard<std::mutex> device_state_lock(device_ctx->q4_shared->state_mutex);

    const char * resolved_params = params;

    // Normal llama.cpp backend initialization passes nullptr.
    // Allow an XDNA-specific opt-in without changing generic llama
    // initialization or command-line parameter plumbing.
    //
    // Explicit non-empty backend params always take precedence.
    if (resolved_params == nullptr || resolved_params[0] == '\0') {
        const char * env_params =
            std::getenv("GGML_XDNA_BACKEND_PARAMS");

        if (env_params != nullptr && env_params[0] != '\0') {
            resolved_params = env_params;
        }
    }
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    if (task352_mode) {
        ggml_backend_xdna_atomic_ffn_config config;
        if (!device_ctx->task352_authorized || device_ctx->active_backend_count != 0 ||
            !ggml_backend_xdna_atomic_ffn_preflight(device_ctx, &config)) return nullptr;
        auto * backend_ctx = new ggml_backend_xdna_backend_context;
        backend_ctx->device_context = device_ctx;
        backend_ctx->kernel_profile = ggml_backend_xdna_kernel_profile::none;
        device_ctx->active_profile = ggml_backend_xdna_kernel_profile::none;
        ++device_ctx->active_backend_count;
        backend_ctx->device_profile_registered = true;
        return new ggml_backend{ggml_backend_xdna_guid(), ggml_backend_xdna_i, dev, backend_ctx};
    }
#endif

    ggml_backend_xdna_kernel_profile requested_profile =
        ggml_backend_xdna_kernel_profile::none;

    std::string xclbin_path;

    if (!ggml_backend_xdna_parse_init_params(
            resolved_params,
            &requested_profile,
            &xclbin_path)) {
        return nullptr;
    }
#if defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
    if (device_ctx->task370_authorized) {
        ggml_backend_xdna_atomic_ffn_config config;
        if (device_ctx->active_backend_count != 0 ||
            !ggml_backend_xdna_atomic_ffn_preflight(device_ctx, &config) ||
            requested_profile != ggml_backend_xdna_kernel_profile::q4k_q8k_k2560 ||
            config.xclbin != xclbin_path || resolved_params == nullptr ||
            device_ctx->xrt_session->device_open_attempts.load() != 0 ||
            device_ctx->xrt_session->submissions.load() != 0) return nullptr;
        const std::string expected_params =
            std::string("profile=q4k_q8k_k2560;") + config.xclbin;
        if (expected_params != resolved_params) return nullptr;
        auto * backend_ctx = new ggml_backend_xdna_backend_context;
        backend_ctx->device_context = device_ctx;
        backend_ctx->kernel_profile = requested_profile;
        backend_ctx->xclbin_path = config.xclbin;
        backend_ctx->q4_artifact_profile = ggml_xdna::q4_artifact_profile::a8_16;
        backend_ctx->device_profile_registered = true;
        device_ctx->active_profile = requested_profile;
        device_ctx->active_q4_artifact_profile = ggml_xdna::q4_artifact_profile::a8_16;
        ++device_ctx->active_backend_count;
        std::fprintf(stderr, "TASK370_FFN_STREAMS_RESOLVED q4=%s q6=%s xclbin=%s xrt_opens=0 submissions=0\n",
            config.q4_instructions.c_str(), config.q6_instructions.c_str(), config.xclbin.c_str());
        return new ggml_backend{ggml_backend_xdna_guid(), ggml_backend_xdna_i, dev, backend_ctx};
    }
#endif
    if (!task352_mode && !device_ctx->xrt_session->open_device(nullptr)) return nullptr;
    if (!task352_mode) device_ctx->xrt_device = device_ctx->xrt_session->device.get();
    ggml_xdna::q4_artifact_profile requested_q4_profile =
        ggml_xdna::q4_artifact_profile::a8_16;
    const char * q4_profile_env = std::getenv("GGML_XDNA_Q4_PROFILE");
    if (!ggml_xdna::parse_q4_artifact_profile(q4_profile_env, &requested_q4_profile)) {
        std::fprintf(stderr, "ggml_xdna: invalid GGML_XDNA_Q4_PROFILE='%s' (expected a8_16, a8_16_batch, or a8_16_batch_cache)\n",
            q4_profile_env != nullptr ? q4_profile_env : "<unset>");
        return nullptr;
    }
    if (requested_profile != ggml_backend_xdna_kernel_profile::q4k_q8k_k2560 &&
        requested_q4_profile != ggml_xdna::q4_artifact_profile::a8_16) {
        std::fprintf(stderr, "ggml_xdna: GGML_XDNA_Q4_PROFILE applies only to profile=q4k_q8k_k2560\n");
        return nullptr;
    }
    const char * gate_up_variant_env = std::getenv("GGML_XDNA_GATE_UP_VARIANT");
    const char * gate_up_bf16_xclbin_path = std::getenv("GGML_XDNA_GATE_UP_BF16_XCLBIN");
    const char * gate_up_selection_error = nullptr;
    ggml_xdna::gate_up_variant requested_gate_up_variant = ggml_xdna::gate_up_variant::fp32;
    if (!ggml_xdna::resolve_gate_up_variant(gate_up_variant_env, gate_up_bf16_xclbin_path,
            requested_q4_profile, &requested_gate_up_variant, &gate_up_selection_error)) {
        std::fprintf(stderr, "ggml_xdna: explicit Gate/Up variant rejected: %s\n", gate_up_selection_error);
        return nullptr;
    }
    if (requested_gate_up_variant == ggml_xdna::gate_up_variant::bf16) {
        const char * fusion_env = std::getenv("GGML_XDNA_GATE_UP_FUSION");
        if (fusion_env == nullptr || std::strcmp(fusion_env, "1") != 0) {
            std::fprintf(stderr, "ggml_xdna: BF16 Gate/Up requires GGML_XDNA_GATE_UP_FUSION=1; refusing FP32 fallback\n");
            return nullptr;
        }
    }

    if (device_ctx->active_backend_count != 0 && device_ctx->active_profile != requested_profile) {
        std::fprintf(
            stderr,
            "ggml_xdna: cannot initialize profile '%s'; "
            "device already has %zu backend instance(s) using profile '%s'\n",
            ggml_backend_xdna_kernel_profile_name(requested_profile),
            device_ctx->active_backend_count,
            ggml_backend_xdna_kernel_profile_name(
                device_ctx->active_profile));
        return nullptr;
    }
    if (requested_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560 &&
        device_ctx->active_backend_count != 0 &&
        !ggml_xdna::q4_profiles_compatible(device_ctx->active_q4_artifact_profile, requested_q4_profile)) {
        std::fprintf(stderr, "ggml_xdna: cannot mix Q4 artifact profile '%s' with active '%s' on one device\n",
            ggml_xdna::q4_artifacts(requested_q4_profile)->name,
            ggml_xdna::q4_artifacts(device_ctx->active_q4_artifact_profile)->name);
        return nullptr;
    }

    auto * backend_ctx =
        new ggml_backend_xdna_backend_context;

    backend_ctx->device_context = device_ctx;
    backend_ctx->kernel_profile = requested_profile;
    backend_ctx->q4_artifact_profile = requested_q4_profile;
    backend_ctx->gate_up_selected_variant = requested_gate_up_variant;

    if (requested_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560) {
        const auto * artifacts = ggml_xdna::q4_artifacts(requested_q4_profile);
        std::fprintf(stderr, "XDNA_Q4_ARTIFACT_PROFILE name=%s xclbin_sha256=%s\n",
            artifacts->name, artifacts->xclbin_sha256);
    }
    if (requested_profile !=
        ggml_backend_xdna_kernel_profile::none) {
        const char * runtime_xclbin =
            requested_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560
                ? std::getenv("GGML_XDNA_Q4K_RUNTIME_XCLBIN")
                : nullptr;
        backend_ctx->xclbin_path =
            runtime_xclbin != nullptr && runtime_xclbin[0] != '\0'
                ? runtime_xclbin
                : xclbin_path;

        if (!ggml_backend_xdna_validate_kernel_profile(
                backend_ctx)) {
            delete backend_ctx;
            return nullptr;
        }
    }

    const char * kernel_params =
        backend_ctx->xclbin_path.empty()
            ? nullptr
            : backend_ctx->xclbin_path.c_str();
    if (!ggml_backend_xdna_init_kernel(
            backend_ctx,
            kernel_params)) {
        delete backend_ctx;
        return nullptr;
    }

    if (requested_profile ==
            ggml_backend_xdna_kernel_profile::q4k_q8k_k2560) {
        const char * runtime_xclbin = std::getenv("GGML_XDNA_Q4K_RUNTIME_XCLBIN");
        if (runtime_xclbin == nullptr || runtime_xclbin[0] == '\0') {
            std::fprintf(stderr, "ggml_xdna: GGML_XDNA_Q4K_RUNTIME_XCLBIN is required\n");
            delete backend_ctx;
            return nullptr;
        }
        const auto * selected_artifacts = ggml_xdna::q4_artifacts(backend_ctx->q4_artifact_profile);
        if (selected_artifacts == nullptr) { delete backend_ctx; return nullptr; }
        struct shape_spec {
            size_t rows;
            size_t artifact_index;
            const char * inst_env;
            ggml_backend_xdna_batched_state ggml_backend_xdna_backend_context::* state;
        };
        const shape_spec shapes[] = {
            {1024, 0, "GGML_XDNA_Q4K_M1024_INSTS", &ggml_backend_xdna_backend_context::q4_m1024},
            {2560, 1, "GGML_XDNA_Q4K_M2560_INSTS", &ggml_backend_xdna_backend_context::q4_m2560},
            {4096, 2, "GGML_XDNA_Q4K_M4096_INSTS", &ggml_backend_xdna_backend_context::q4_m4096},
            {8192, 3, "GGML_XDNA_Q4K_M8192_INSTS", &ggml_backend_xdna_backend_context::q4_m8192},
        };
        for (const auto & shape : shapes) {
            const char * insts = std::getenv(shape.inst_env);
            if (insts == nullptr || insts[0] == '\0' ||
                !ggml_backend_xdna_init_batched_shape(
                    backend_ctx, backend_ctx->*shape.state, shape.rows, runtime_xclbin, insts,
                    selected_artifacts->xclbin_sha256, selected_artifacts->instruction_sha256[shape.artifact_index])) {
                std::fprintf(stderr, "ggml_xdna: missing or invalid canonical instructions for M=%zu\n", shape.rows);
                delete backend_ctx;
                return nullptr;
            }
        }
        const char * insts9216 = std::getenv("GGML_XDNA_Q4K_M9216_INSTS");
        if (insts9216 == nullptr || insts9216[0] == '\0' ||
            !ggml_backend_xdna_init_q4k_q8k_k2560_m9216(
                backend_ctx, runtime_xclbin, insts9216,
                selected_artifacts->instruction_sha256[4])) {
            std::fprintf(stderr, "ggml_xdna: missing or invalid canonical instructions for M=9216\n");
            delete backend_ctx;
            return nullptr;
        }
        if (selected_artifacts->instruction_sha256[5] != nullptr) {
            const char * gate_up_insts = std::getenv("GGML_XDNA_GATE_UP_INSTS");
            unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
            char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
            if (gate_up_insts == nullptr || gate_up_insts[0] == '\0' ||
                !ggml_backend_xdna_hash_file_sha256(gate_up_insts, digest)) {
                std::fprintf(stderr, "ggml_xdna: missing or unreadable Gate/Up instructions\n");
                delete backend_ctx;
                return nullptr;
            }
            ggml_backend_xdna_format_sha256(digest, actual);
            if (std::strcmp(actual, selected_artifacts->instruction_sha256[5]) != 0) {
                std::fprintf(stderr, "ggml_xdna: Gate/Up instruction fingerprint mismatch\n");
                delete backend_ctx;
                return nullptr;
            }
        }
        if (backend_ctx->gate_up_selected_variant == ggml_xdna::gate_up_variant::bf16) {
            std::vector<char> bf16_xclbin_bytes;
            const char * artifact_error = nullptr;
            if (!ggml_xdna::read_verified_bf16_gate_up_xclbin(gate_up_bf16_xclbin_path, &bf16_xclbin_bytes, &artifact_error)) {
                std::fprintf(stderr, "ggml_xdna: explicit BF16 Gate/Up artifact rejected: %s\n", artifact_error);
                delete backend_ctx;
                return nullptr;
            }
            if (!ggml_backend_xdna_init_bf16_gate_up_kernel(backend_ctx, gate_up_bf16_xclbin_path, bf16_xclbin_bytes)) {
                delete backend_ctx;
                return nullptr;
            }
        } else {
            std::fprintf(stderr,
                "XDNA_GATE_UP_VARIANT_SELECTED variant=fp32 xclbin_path=%s xclbin_sha256=%s kernel=%s gate_up_shape=M9216,K2560,rhs=1\n",
                backend_ctx->q4_m9216_xclbin_path.c_str(), ggml_xdna::q4_artifacts(requested_q4_profile)->xclbin_sha256,
                backend_ctx->kernel_name.c_str());
        }
        std::fprintf(stderr,
            "XDNA_Q4_STREAMS_VALIDATED profile=%s m1024=%s m2560=%s m4096=%s m8192=%s m9216=%s gate_up=%s\n",
            selected_artifacts->name, selected_artifacts->instruction_sha256[0], selected_artifacts->instruction_sha256[1],
            selected_artifacts->instruction_sha256[2], selected_artifacts->instruction_sha256[3],
            selected_artifacts->instruction_sha256[4], selected_artifacts->instruction_sha256[5]);
    }
    if (requested_profile ==
            ggml_backend_xdna_kernel_profile::q4k_q8k_k2560) {
        device_ctx->q4_m9216_available = backend_ctx->q4_m9216_available;
        device_ctx->q4_m1024_available = backend_ctx->q4_m1024.available;
        device_ctx->q4_m4096_available = backend_ctx->q4_m4096.available;
        device_ctx->q4_m8192_available = backend_ctx->q4_m8192.available;
    }
    if (device_ctx->active_backend_count == 0) {
        device_ctx->active_profile = requested_profile;
        if (requested_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560) {
            device_ctx->active_q4_artifact_profile = requested_q4_profile;
        }
    }

    ++device_ctx->active_backend_count;
    backend_ctx->device_profile_registered = true;

    std::fprintf(
        stderr,
        "ggml_xdna: backend profile '%s' registered "
        "(%zu active instance(s))\n",
        ggml_backend_xdna_kernel_profile_name(
            requested_profile),
        device_ctx->active_backend_count);

    auto * backend = new ggml_backend {
        /* .guid    = */ ggml_backend_xdna_guid(),
        /* .iface   = */ ggml_backend_xdna_i,
        /* .device  = */ dev,
        /* .context = */ backend_ctx,
    };
    return backend;
}

// ---------------------------------------------------------------- buffer type
// Opt-in: without GGML_XDNA_BO_BUFT this returns the CPU buffer type, so the default path is
// byte-for-byte what it was. With it, memory is owned by an xrt::bo and is_host is false, which
// is what makes llama.cpp place the operations here.
struct ggml_backend_xdna_bo_context {
    std::shared_ptr<xrt::bo> bo;
    void * mapped = nullptr;
    size_t size = 0;
};

static bool ggml_backend_xdna_bo_buft_enabled() {
    return std::getenv("GGML_XDNA_BO_BUFT") != nullptr;
}

// Live BO accounting: the driver limit was never measured, so it is counted rather than assumed.
static std::atomic<long long> xdna_live_bos{0};
static std::atomic<long long> xdna_live_bo_bytes{0};

static void ggml_backend_xdna_bo_free(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    if (ctx != nullptr) {
        --xdna_live_bos;
        xdna_live_bo_bytes -= static_cast<long long>(ctx->size);
    }
    delete ctx;
}
static void * ggml_backend_xdna_bo_base(ggml_backend_buffer_t buffer) {
    return static_cast<ggml_backend_xdna_bo_context *>(buffer->context)->mapped;
}
static size_t ggml_backend_xdna_bo_offset(const ggml_backend_xdna_bo_context * ctx, const void * data) {
    return static_cast<const uint8_t *>(data) - static_cast<const uint8_t *>(ctx->mapped);
}
// The offset is derived from the tensor's data pointer, and the sync is an XRT call
// that throws on an unaligned or out-of-range range. Neither was checked: an offset
// outside the BO wrote past the mapping, and a throwing sync escaped into ggml's C
// frames and terminated the process with 0xC0000409. Both are reported here instead.
static bool ggml_backend_xdna_bo_range_ok(const ggml_backend_xdna_bo_context * ctx,
                                          size_t off, size_t size, const char * where) {
    if (ctx == nullptr || ctx->mapped == nullptr) return false;
    if (off > ctx->size || size > ctx->size - off) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr,
                "ggml_xdna: %s out of range off=%zu size=%zu bo=%zu -- skipped\n",
                where, off, size, ctx->size);
        }
        return false;
    }
    return true;
}

static void ggml_backend_xdna_bo_sync(xrt::bo * bo, xclBOSyncDirection dir, size_t size, size_t off) {
    if (bo == nullptr) return;
    try {
        bo->sync(dir, size, off);
    } catch (const std::exception & e) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            std::fprintf(stderr, "ggml_xdna: BO sync failed size=%zu off=%zu: %s\n", size, off, e.what());
        }
    }
}

static void ggml_backend_xdna_bo_set(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                     const void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    const size_t off = ggml_backend_xdna_bo_offset(ctx, tensor->data) + offset;
    if (!ggml_backend_xdna_bo_range_ok(ctx, off, size, "set")) return;
    std::memcpy(static_cast<uint8_t *>(ctx->mapped) + off, data, size);
    ggml_backend_xdna_bo_sync(ctx->bo.get(), XCL_BO_SYNC_BO_TO_DEVICE, size, off);
}
static void ggml_backend_xdna_bo_get(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
                                     void * data, size_t offset, size_t size) {
    auto * ctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    const size_t off = ggml_backend_xdna_bo_offset(ctx, tensor->data) + offset;
    if (!ggml_backend_xdna_bo_range_ok(ctx, off, size, "get")) return;
    ggml_backend_xdna_bo_sync(ctx->bo.get(), XCL_BO_SYNC_BO_FROM_DEVICE, size, off);
    std::memcpy(data, static_cast<const uint8_t *>(ctx->mapped) + off, size);
}
static void ggml_backend_xdna_bo_memset(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                        uint8_t value, size_t offset, size_t size) {
    auto * ctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    const size_t off = ggml_backend_xdna_bo_offset(ctx, tensor->data) + offset;
    if (!ggml_backend_xdna_bo_range_ok(ctx, off, size, "memset")) return;
    std::memset(static_cast<uint8_t *>(ctx->mapped) + off, value, size);
    ggml_backend_xdna_bo_sync(ctx->bo.get(), XCL_BO_SYNC_BO_TO_DEVICE, size, off);
}
static void ggml_backend_xdna_bo_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    std::memset(ctx->mapped, value, ctx->size);
    ctx->bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, ctx->size, 0);
}

// __func__ is used to recognise our own buffers without depending on the buft pointer.
static bool ggml_backend_xdna_bo_cpy(ggml_backend_buffer_t buffer, const ggml_tensor * src,
                                     ggml_tensor * dst) {
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(dst)) {
        return false;   // ggml falls back to get_tensor + temporary + set_tensor
    }
    const size_t nbytes = ggml_nbytes(src);
    auto * dctx = static_cast<ggml_backend_xdna_bo_context *>(buffer->context);
    const bool dst_is_ours = dst->buffer == buffer && dctx != nullptr && dctx->mapped != nullptr;
    const bool src_is_ours = src->buffer != nullptr && src->buffer->iface.cpy_tensor == ggml_backend_xdna_bo_cpy;
    if (src_is_ours && ggml_backend_buffer_is_host(dst->buffer)) {
        auto * sctx = static_cast<ggml_backend_xdna_bo_context *>(src->buffer->context);
        const size_t soff = ggml_backend_xdna_bo_offset(sctx, src->data);
        sctx->bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, soff);
        std::memcpy(dst->data, static_cast<const uint8_t *>(sctx->mapped) + soff, nbytes);
        return true;
    }
    if (ggml_backend_buffer_is_host(src->buffer) && dst_is_ours) {
        const size_t doff = ggml_backend_xdna_bo_offset(dctx, dst->data);
        std::memcpy(static_cast<uint8_t *>(dctx->mapped) + doff, src->data, nbytes);
        dctx->bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, nbytes, doff);
        return true;
    }
    if (src_is_ours && dst_is_ours) {
        auto * sctx = static_cast<ggml_backend_xdna_bo_context *>(src->buffer->context);
        const size_t soff = ggml_backend_xdna_bo_offset(sctx, src->data);
        const size_t doff = ggml_backend_xdna_bo_offset(dctx, dst->data);
        sctx->bo->sync(XCL_BO_SYNC_BO_FROM_DEVICE, nbytes, soff);
        std::memcpy(static_cast<uint8_t *>(dctx->mapped) + doff,
                    static_cast<const uint8_t *>(sctx->mapped) + soff, nbytes);
        dctx->bo->sync(XCL_BO_SYNC_BO_TO_DEVICE, nbytes, doff);
        return true;
    }
    return false;
}

static const char * ggml_backend_xdna_buft_name(ggml_backend_buffer_type_t b) { (void) b; return "AIE2_XRT"; }
static size_t ggml_backend_xdna_buft_align(ggml_backend_buffer_type_t b) {
    (void) b;
    // 4096 so that every tensor->data - base offset is page-aligned, which is what
    // xrt::bo(parent, bytes, offset) needs for the per-tensor sub-buffers. The padding cost is
    // ~300 tensors x 2 KB = 600 KB against a 3.02 GiB peak.
    return 4096;
}
static bool ggml_backend_xdna_buft_is_host(ggml_backend_buffer_type_t b) { (void) b; return false; }
static bool ggml_backend_xdna_cpu_buft_is_host(ggml_backend_buffer_type_t b) {
    (void) b; return true;
}

static ggml_backend_buffer_t ggml_backend_xdna_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * dctx = static_cast<ggml_backend_xdna_context *>(buft->context);
    if (dctx == nullptr || dctx->shared_ctx == nullptr) return nullptr;
    try {
        auto * ctx = new ggml_backend_xdna_bo_context();
        ctx->size = size;
        // Same construction as the proven dispatch path: the device overload with the group id
        // read live from the kernel. Constructed directly, not through make_shared.
        xrt::bo bo(*dctx->xrt_device, size, XRT_BO_FLAGS_HOST_ONLY,
                   static_cast<uint32_t>(dctx->shared_group));
        ctx->bo = std::make_shared<xrt::bo>(std::move(bo));
        ctx->mapped = ctx->bo->map<void *>();
        if (ctx->mapped == nullptr) { delete ctx; return nullptr; }
        ++xdna_live_bos;
        xdna_live_bo_bytes += static_cast<long long>(size);
        if (std::getenv("GGML_XDNA_CENSUS") != nullptr) {
            std::fprintf(stderr, "XDNA_BO alloc size=%zu live=%lld bytes=%lld\n", size,
                         static_cast<long long>(xdna_live_bos),
                         static_cast<long long>(xdna_live_bo_bytes));
        }
        static const ggml_backend_buffer_i iface = {
            ggml_backend_xdna_bo_free, ggml_backend_xdna_bo_base, nullptr,
            ggml_backend_xdna_bo_memset, ggml_backend_xdna_bo_set, ggml_backend_xdna_bo_get,
            nullptr, nullptr, ggml_backend_xdna_bo_cpy, ggml_backend_xdna_bo_clear, nullptr,
        };
        return ggml_backend_buffer_init(buft, iface, ctx, size);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "ggml_xdna: BO allocation of %zu B failed: %s\n", size, e.what());
        return nullptr;
    }
}

static ggml_backend_buffer_type_t ggml_backend_xdna_device_get_buffer_type(
        ggml_backend_dev_t dev) {
    auto * dctx = ggml_backend_xdna_get_context(dev);
    // The type must be reachable by name before the kernel is initialised: --override-tensor
    // resolves the name while arguments are parsed. Readiness is checked in alloc, not here.
    if (!ggml_backend_xdna_bo_buft_enabled() || dctx == nullptr) {
        return ggml_backend_cpu_buffer_type();
    }
    static ggml_backend_buffer_type buft = {
        { ggml_backend_xdna_buft_name, ggml_backend_xdna_buft_alloc,
          ggml_backend_xdna_buft_align, nullptr, nullptr, ggml_backend_xdna_buft_is_host },
        dev, nullptr,
    };
    buft.context = static_cast<void *>(dctx);
    return &buft;
}

static ggml_backend_buffer_t ggml_backend_xdna_device_buffer_from_host_ptr(
        ggml_backend_dev_t dev,
        void * ptr,
        size_t size,
        size_t max_tensor_size) {
    (void) dev;
    (void) max_tensor_size;

    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

// The B1 route's gate, one definition shared with the standalone self-test.
// Opt-in: with GGML_XDNA_B1 unset these functions answer false and nothing changes.
#include "b1_gate.h"

// The XRT side of the route lives here rather than at the top of the file so that the backend
// still builds without the AOT artifacts present: nothing is opened until the flag is on.
#include "b1_dispatch.h"
#include "b1_repack.h"   // undo ggmls Q4_K repack, when the weights buffer is the repack one

// Executes one MUL_MAT on the NPU. Reached only from graph_compute_single_node, only when the
// opt-in is set and the gate accepted the node, so shape, dtypes and contiguity are known good.
//
// Weight BOs belong to the backend instance and are released at teardown.
// [GGML_XDNA_B1] the whole-graph census hook. ggml-base owns the graph; this file owns the
// predicate and the count. Registered on the first dispatch, and only when the route is on.
extern "C" void ggml_b1_set_census(int (*fn)(const struct ggml_tensor * const *, int), const int * completed);
static int g_b1_dispatched_total = 0;   // single dispatch in flight, guarded by b1_mutex below

static int b1_census_eligible(const struct ggml_tensor * const * nodes, int n_nodes);

static void b1_register_census(void) {
    static bool done = false;
    if (!done) {
        done = true;
        ggml_b1_set_census(b1_census_eligible, &g_b1_dispatched_total);
    }
}

// the hook wants a plain int; the census returns a struct with the MUL_MAT total as well
static int b1_census_eligible(const struct ggml_tensor * const * nodes, int n_nodes) {
    return ggml_xdna_b1_census_nodes(nodes, n_nodes).eligible;
}

static enum ggml_status ggml_backend_xdna_b1_dispatch(
        ggml_backend_t backend, struct ggml_tensor * node) {
    auto * ctx = static_cast<ggml_backend_xdna_backend_context *>(backend->context);
    const int64_t artifact_n = ggml_xdna_b1_artifact_n(node->ne[1]);
    const bool padded = artifact_n != node->ne[1];
    ggml_xdna_b1_route route{ nullptr, false };
    if (!ggml_xdna_b1_route_of(node, &route)) {
        return GGML_STATUS_FAILED;   // the gate and the dispatcher disagreed: refuse, never guess
    }

    static std::mutex b1_mutex;
    std::lock_guard<std::mutex> lock(b1_mutex);

    const bool shared = ggml_xdna_b1_shared_enabled();
    const bool shared128 = shared && ggml_xdna_b1_rung128_enabled();
    const int64_t engine_n = shared ? B1_N : artifact_n;
    static std::map<std::string, std::unique_ptr<b1::engine, void (*)(b1::engine *)>> b1_engines;
    const std::string engine_key = std::string(route.tag) + (shared ? "@shared" : "@" + std::to_string(engine_n));
    auto it = b1_engines.find(engine_key);
    if (it == b1_engines.end()) {
        // one directory per rung: the same file name exists in each, and only the hash tells
        // them apart (attn_gate.insts.bin is 51728 B at both 256 and 512)
        const char * dir_env = engine_n == B1_N     ? "GGML_XDNA_B1_DIR"
                             : engine_n == B1_N_MID ? "GGML_XDNA_B1_DIR256"
                             : engine_n == B1_N_LOW ? "GGML_XDNA_B1_DIR128"
                             :                          "GGML_XDNA_B1_DIR64";
        const char * dir = std::getenv(dir_env);
        if (dir == nullptr || dir[0] == '\0') {
            std::fprintf(stderr,
                         "ggml_xdna: B1 needs %s for N=%lld\n",
                         dir_env,
                         (long long) node->ne[1]);
            return GGML_STATUS_FAILED;
        }
        const std::string base = dir;
        try {
            std::string mid_path;
            if (shared) {
                const char * mid_dir = std::getenv("GGML_XDNA_B1_DIR256");
                if (!mid_dir || !*mid_dir) throw std::runtime_error("shared B1 needs GGML_XDNA_B1_DIR256");
                mid_path = std::string(mid_dir) + "/" + route.tag + ".insts.bin";
            }
            std::string low_path;
            if (shared128) {
                const char * low_dir = std::getenv("GGML_XDNA_B1_DIR128");
                if (!low_dir || !*low_dir) throw std::runtime_error("shared N=128 needs GGML_XDNA_B1_DIR128");
                low_path = std::string(low_dir) + "/" + route.tag + ".insts.bin";
            }
            auto * raw = b1::open((base + "/" + route.tag + ".xclbin").c_str(),
                                  (base + "/" + route.tag + ".insts.bin").c_str(),
                                  shared ? mid_path.c_str() : nullptr,
                                  shared128 ? low_path.c_str() : nullptr);
            it = b1_engines.emplace(
                engine_key,
                std::unique_ptr<b1::engine, void (*)(b1::engine *)>(raw, b1::close)).first;
            std::fprintf(stderr, "ggml_xdna: B1 opened %s (N=%lld%s)\n", route.tag,
                         (long long) engine_n, shared ? ", shared with N=256" : "");
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "ggml_xdna: B1 open failed for %s: %s\n", route.tag, ex.what());
            return GGML_STATUS_FAILED;
        }
    }
    b1::engine * e = it->second.get();
    e->mid_active = shared && artifact_n == B1_N_MID;
    e->low_active = shared128 && artifact_n == B1_N_LOW;

    const struct ggml_tensor * w = node->src[0];
    const struct ggml_tensor * a = node->src[1];
    for (const ggml_tensor * tensor : {w, a, static_cast<const ggml_tensor *>(node)}) {
        if (tensor->data == nullptr || tensor->buffer == nullptr ||
            !ggml_backend_buffer_is_host(tensor->buffer)) {
            std::fprintf(stderr, "ggml_xdna: B1 requires allocated host-accessible buffers\n");
            return GGML_STATUS_FAILED;
        }
    }
    const int64_t m = w->ne[1];
    const int64_t k = w->ne[0];
    const int64_t n = node->ne[1];
    const size_t a_bytes = static_cast<size_t>(m) * static_cast<size_t>(k) * 2;

    // resident weights: dequantised once per tensor, straight into the mapped BO
    auto & b1_weight_bos = ctx->b1_weight_bos;
    auto wb = b1_weight_bos.find(w);
    if (wb == b1_weight_bos.end()) {
        try {
            const auto start = std::chrono::steady_clock::now();
            auto bo = std::make_unique<xrt::bo>(b1::alloc_a(e, a_bytes));
            auto * dst = static_cast<uint16_t *>(bo->map<void *>());
            const ggml_type_traits * traits = ggml_get_type_traits(w->type);
            const size_t row_size = ggml_row_size(w->type, k);
            std::vector<float> row(static_cast<size_t>(k));
            const auto * src = static_cast<const uint8_t *>(w->data);

            // With GGML_CPU_REPACK=ON the CPU buffer rewrote this weight into block_q4_Kx8 in
            // place, and ggml cannot read it back (the repack buffer sets get_tensor = nullptr).
            // Recover the plain blocks before dequantising; refuse loudly for a type whose inverse
            // is not implemented rather than dequantise the wrong bytes.
            std::vector<uint8_t> unpacked;
            if (std::getenv("GGML_XDNA_B1_WHY") != nullptr) {
                std::fprintf(stderr, "XDNA_B1_DISPATCH %s type=%s buft=%s\\n",
                             w->name != nullptr ? w->name : "(unnamed)",
                             ggml_type_name(w->type),
                             w->buffer != nullptr ? ggml_backend_buffer_name(w->buffer) : "(none)");
            }
            if (b1::is_repacked_buffer(w->buffer != nullptr
                                           ? ggml_backend_buffer_name(w->buffer) : nullptr)) {
                if (w->type == GGML_TYPE_Q4_K && b1::unpack_q4_Kx8(src, m, k, unpacked)) {
                    src = unpacked.data();
                    std::fprintf(stderr, "ggml_xdna: B1 unpacked repacked %s\n",
                                 w->name != nullptr ? w->name : "(unnamed)");
                } else {
                    std::fprintf(stderr,
                                 "ggml_xdna: B1 cannot read repacked %s (type %s): inverse not "
                                 "implemented for this type\n",
                                 w->name != nullptr ? w->name : "(unnamed)",
                                 ggml_type_name(w->type));
                    return GGML_STATUS_FAILED;
                }
            }
            for (int64_t r = 0; r < m; ++r) {
                traits->to_float(src + static_cast<size_t>(r) * row_size, row.data(), k);
                uint16_t * out = dst + static_cast<size_t>(r) * static_cast<size_t>(k);
                for (int64_t i = 0; i < k; ++i) {
                    out[i] = ggml_xdna_b1_f32_to_bf16(row[i]);
                }
            }
            bo->sync(XCL_BO_SYNC_BO_TO_DEVICE);   // once, at the end of the tensor
            wb = b1_weight_bos.emplace(w, std::move(bo)).first;
            ctx->b1_weight_bytes += a_bytes;
            ctx->b1_weight_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "ggml_xdna: B1 weight upload failed: %s\n", ex.what());
            return GGML_STATUS_FAILED;
        }
    }

    // activations: bf16 as-is, or f32 converted per call
    std::vector<uint16_t> act_bf16;
    const void * act = a->data;
    if (route.act_f32 || padded) {
        const auto start = std::chrono::steady_clock::now();
        const size_t count = static_cast<size_t>(n) * k;
        act_bf16.resize(static_cast<size_t>(artifact_n) * k);
        if (route.act_f32) {
            const auto * src = static_cast<const float *>(a->data);
            for (size_t i = 0; i < count; ++i) {
                act_bf16[i] = ggml_xdna_b1_f32_to_bf16(src[i]);
            }
        } else {
            std::memcpy(act_bf16.data(), a->data, count * sizeof(uint16_t));
        }
        act = act_bf16.data();
        ctx->b1_activation_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
    }

    try {
        b1_register_census();
        b1::transfer_times times;
        std::vector<float> padded_c(padded ? static_cast<size_t>(artifact_n) * m : 0);
        ctx->b1_submit_wait_ms += b1::run(e, *wb->second, act, static_cast<size_t>(artifact_n) * k * sizeof(uint16_t),
                padded ? padded_c.data() : static_cast<float *>(node->data),
                static_cast<size_t>(m) * artifact_n * sizeof(float), &times);
        if (padded) {
            std::memcpy(node->data, padded_c.data(), static_cast<size_t>(m) * n * sizeof(float));
            if (std::getenv("GGML_XDNA_B1_WHY") != nullptr) {
                std::fprintf(stderr, "XDNA_B1_PAD %s %lld->%lld\n", w->name, (long long) n, (long long) artifact_n);
            }
        }
        ctx->b1_input_ms += times.input_ms;
        // Diagnostic: substitute a CPU matmul without changing placement or the rest of the graph.
        if (const char * replay_mode = std::getenv("GGML_XDNA_B1_CPU_REPLAY")) {
            if (!ctx->b1_replay_cpu) {
                ctx->b1_replay_cpu = std::shared_ptr<ggml_backend>(ggml_backend_xdna_make_cpu_delegate(8), ggml_backend_free);
            }
            if (!ctx->b1_replay_cpu) {
                throw std::runtime_error("B1 CPU replay backend unavailable");
            }
            const auto dense_bf16 = [](ggml_tensor t, const void * data) {
                t.type = GGML_TYPE_BF16;
                t.buffer = nullptr;
                t.data = const_cast<void *>(data);
                t.nb[0] = sizeof(uint16_t);
                for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                    t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
                }
                return t;
            };
            auto rw = dense_bf16(*w, wb->second->map<void *>());
            auto ra = dense_bf16(*a, act);
            const bool original = std::strcmp(replay_mode, "original") == 0;
            if (!original && std::strcmp(replay_mode, "bf16") != 0) {
                throw std::runtime_error("GGML_XDNA_B1_CPU_REPLAY must be bf16 or original");
            }
            auto rd = *node;
            std::vector<float> output(static_cast<size_t>(m) * n);
            rd.buffer = nullptr;
            rd.data = output.data();
            rd.src[0] = original ? const_cast<ggml_tensor *>(w) : &rw;
            rd.src[1] = original ? const_cast<ggml_tensor *>(a) : &ra;
            ggml_tensor * replay_node = &rd;
            ggml_cgraph replay = {};
            replay.size = replay.n_nodes = 1;
            replay.nodes = &replay_node;
            auto cpu = ctx->b1_replay_cpu.get();
            if (cpu->iface.graph_compute(cpu, &replay) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("B1 CPU replay compute failed");
            }
            const auto * actual = static_cast<const float *>(node->data);
            double squared_error = 0, squared_ref = 0;
            float max_abs = 0;
            for (size_t i = 0; i < output.size(); ++i) {
                const float d = std::abs(actual[i] - output[i]);
                if (!std::isfinite(d)) throw std::runtime_error("non-finite B1 replay difference");
                max_abs = std::max(max_abs, d);
                squared_error += double(d) * d;
                squared_ref += double(output[i]) * output[i];
            }
            std::fprintf(stderr, "XDNA_B1_CPU_REPLAY %s max_abs=%.8g rel_l2=%.8g\n", w->name,
                         max_abs, squared_ref > 0 ? std::sqrt(squared_error / squared_ref) : std::sqrt(squared_error));
            std::memcpy(node->data, output.data(), output.size() * sizeof(float));
        }
        g_b1_dispatched_total += 1;   // after b1::run returned, so a throw above is not counted
        ctx->b1_output_ms += times.output_ms;
        // [GGML_XDNA_B1_DUMP] one-shot dump of a real dispatch, for the replay that decides whether
        // the route or the reference is the one disagreeing with the CPU. Files: act.bf16, c.f32 and
        // meta.txt with tag, m, k, n and the weight tensor name.
        {
            static std::set<std::string> dumped_tags;
            const auto write_file = [](const std::filesystem::path & path, const void * p, size_t bytes) {
                std::ofstream f(path, std::ios::binary | std::ios::trunc);
                f.exceptions(std::ios::failbit | std::ios::badbit);
                f.write(static_cast<const char *>(p), static_cast<std::streamsize>(bytes));
                f.close();
            };
            const char * dir = std::getenv("GGML_XDNA_B1_DUMP");
            // Bound capture to one full benchmark pass per tag, rather than truncating gate/up at 40.
            const char * dump_all = std::getenv("GGML_XDNA_B1_DUMP_ALL");
            if (dump_all != nullptr && dump_all[0] != '\0') {
                static int all_index = 0;
                const std::string spec = dump_all;
                const size_t colon = spec.rfind(':');
                const std::string tag = colon == std::string::npos ? std::string() : spec.substr(colon + 1);
                const bool known_tag = std::any_of(std::begin(b1_shapes), std::end(b1_shapes),
                    [&](const b1_shape & shape) { return tag == shape.tag; });
                if (colon == 0 || !known_tag) {
                    throw std::runtime_error("GGML_XDNA_B1_DUMP_ALL must be directory:artifact_tag");
                }
                if (tag == route.tag && all_index < 152) {
                    const auto stem = std::filesystem::path(spec.substr(0, colon)) /
                        (tag + "_" + std::to_string(all_index));
                    write_file(stem.string() + "_act.bf16", act, static_cast<size_t>(n) * static_cast<size_t>(k) * 2);
                    write_file(stem.string() + "_c.f32", node->data, static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float));
                    std::ofstream meta(stem.string() + "_meta.txt", std::ios::trunc);
                    meta.exceptions(std::ios::failbit | std::ios::badbit);
                    meta << "tag " << route.tag << "\nm " << m << "\nk " << k << "\nn " << n
                         << "\nweight " << w->name << "\n";
                    meta.close();
                    ++all_index;
                }
            }
            if (dir != nullptr && dir[0] != '\0' && dumped_tags.insert(route.tag).second) {
                const std::string base = std::string(dir) + "/" + route.tag;
                write_file(base + "_act.bf16", act,
                           static_cast<size_t>(n) * static_cast<size_t>(k) * 2);
                write_file(base + "_c.f32", node->data,
                           static_cast<size_t>(m) * static_cast<size_t>(n) * sizeof(float));
                std::ofstream meta(base + "_meta.txt", std::ios::trunc);
                meta.exceptions(std::ios::failbit | std::ios::badbit);
                meta << "tag " << route.tag << "\n"
                     << "m " << m << "\n"
                     << "k " << k << "\n"
                     << "n " << n << "\n"
                     << "weight " << (w->name != nullptr ? w->name : "(unnamed)") << "\n"
                     << "wtype " << static_cast<int>(w->type) << "\n"
                     << "act_f32 " << (route.act_f32 ? 1 : 0) << "\n";
                meta.close();
                std::fprintf(stderr, "ggml_xdna: B1 dump written to %s (%s %lldx%lldx%lld)\n",
                             dir, route.tag, (long long) m, (long long) k, (long long) n);
            }
        }
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "ggml_xdna: B1 dispatch failed: %s\n", ex.what());
        return GGML_STATUS_FAILED;
    }
    ++ctx->b1_completed;
    return GGML_STATUS_SUCCESS;
}
static bool ggml_backend_xdna_device_supports_op(
        ggml_backend_dev_t dev,
        const struct ggml_tensor * op) {
    const ggml_backend_xdna_context * device_ctx =
        ggml_backend_xdna_get_context(dev);

    if (device_ctx == nullptr || device_ctx->q4_shared == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> device_state_lock(device_ctx->q4_shared->state_mutex);
    if (device_ctx->active_backend_count == 0) {
        return false;
    }

    if (op == nullptr) return false;

    // The census must run on every path, not only when the backend owns the
    // buffers: it is the only place that shows what ne[1] the scheduler offers,
    // and that number decides whether a batched dispatch is even reachable.
    if (std::getenv("GGML_XDNA_CENSUS") != nullptr && op->op == GGML_OP_MUL_MAT &&
        op->src[0] != nullptr && op->src[1] != nullptr) {
            static std::set<std::string> so_seen;
            char k1[384];
            std::snprintf(k1, sizeof(k1), "%s <- %s type=%d K=%lld M=%lld N=%lld buf=%s",
                          op->name != nullptr ? op->name : "(unnamed)",
                          op->src[0]->name != nullptr ? op->src[0]->name : "(unnamed)",
                          static_cast<int>(op->src[0]->type),
                          static_cast<long long>(op->src[0]->ne[0]),
                          static_cast<long long>(op->src[0]->ne[1]),
                          static_cast<long long>(op->src[1]->ne[1]),
                          op->src[0]->buffer != nullptr
                              ? ggml_backend_buffer_name(op->src[0]->buffer) : "(none)");
            if (so_seen.insert(k1).second) {
                std::fprintf(stderr, "XDNA_SO_CENSUS %s\n", k1);
            }
        }
    // B1: the bf16 GEMM route claims its own nodes and nothing else. Checked before the BO
    // buffer type because this route does not need it -- its operands are plain bf16 rows.
    // The gate is b1_gate.h, the same one the standalone self-test calls.
    if (ggml_xdna_b1_enabled() && ggml_xdna_b1_supports_op(op)) {
        return true;
    }
    // Why the route passed on this node, once per distinct reason and shape, when asked. A gate
    // that refuses silently is how a 152 -> 44 coverage loss went unnoticed, and how an N=1 graph
    // under llama-server looked like a broken route.
    if (ggml_xdna_b1_enabled() && std::getenv("GGML_XDNA_B1_WHY") != nullptr &&
        op != nullptr && op->op == GGML_OP_MUL_MAT &&
        op->src[0] != nullptr && op->src[1] != nullptr) {
        const char * why = ggml_xdna_b1_refusal(op);
        if (why != nullptr) {
            static std::set<std::string> seen;
            char key[256];
            std::snprintf(key, sizeof(key), "%s | w=%s a=%s out=%s M=%lld K=%lld N=%lld buft=%s",
                          why,
                          ggml_type_name(op->src[0]->type), ggml_type_name(op->src[1]->type),
                          ggml_type_name(op->type),
                          (long long) op->src[0]->ne[1], (long long) op->src[0]->ne[0],
                          (long long) op->ne[1],
                          op->src[0]->buffer != nullptr
                              ? ggml_backend_buffer_name(op->src[0]->buffer) : "(none)");
            if (seen.insert(key).second) {
                std::fprintf(stderr, "XDNA_B1_WHY %s\n", key);
            // The oracle for the repack inverse: dump the weight's bytes as ggml left them, once
            // per tensor, so an inverse can be checked byte-exact against the GGUF's plain bytes
            // for the same tensor. Only for the types and shapes the route would have claimed.
            const char * rdir = std::getenv("GGML_XDNA_B1_DUMP_REPACK");
            if (rdir != nullptr && rdir[0] != '\0' &&
                op->src[0]->data != nullptr &&
                ggml_xdna_b1_weight_type_ok(op->src[0]->type)) {
                static std::set<std::string> dumped;
                const char * nm = op->src[0]->name != nullptr ? op->src[0]->name : "unnamed";
                if (dumped.insert(nm).second) {
                    const size_t bytes = ggml_nbytes(op->src[0]);
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/%s.bin", rdir, nm);
                    std::ofstream f(path, std::ios::binary | std::ios::trunc);
                    f.write(static_cast<const char *>(op->src[0]->data),
                            static_cast<std::streamsize>(bytes));
                    std::snprintf(path, sizeof(path), "%s/%s.txt", rdir, nm);
                    std::ofstream m(path, std::ios::trunc);
                    m << "name " << nm << "\ntype " << (int) op->src[0]->type
                      << "\nne0 " << (long long) op->src[0]->ne[0]
                      << "\nne1 " << (long long) op->src[0]->ne[1]
                      << "\nbytes " << bytes
                      << "\nbuft " << (op->src[0]->buffer != nullptr
                                       ? ggml_backend_buffer_name(op->src[0]->buffer) : "(none)")
                      << "\n";
                    std::fprintf(stderr, "XDNA_B1_DUMP_REPACK %s %zu B (%s)\n", nm, bytes,
                                 op->src[0]->buffer != nullptr
                                     ? ggml_backend_buffer_name(op->src[0]->buffer) : "(none)");
                }
            }
            }
        }
    }
    if (ggml_backend_xdna_bo_buft_enabled()) {
        // Only the matmul is claimed. The old code claimed 19 ops because the BO
        // buffer type is not host-visible, and ggml-backend aborts when a node is
        // placed on a backend that cannot run it with a non-host buffer. That
        // premise no longer holds when the weights stay in host CPU buffers
        // (GGML_CPU_REPACK=OFF gives src_host=1), and claiming the rest is now
        // actively wrong: ggml_backend_xdna_graph_compute_single_node accepts only
        // GGML_OP_MUL_MAT and returns GGML_STATUS_FAILED on anything else, so every
        // ADD/RMS_NORM/ROPE it claimed killed the graph with error -1.
        switch (op->op) {
            case GGML_OP_MUL_MAT: {
                // graph_compute_single_node rejects src1->ne[1] != 1 unless the
                // per-column prefill loop is armed, and that rejection returns
                // GGML_STATUS_FAILED leaving the output tensor uninitialised --
                // it does not fall back. Claiming every MUL_MAT here is what made
                // any -ub > 1 produce garbage instead of an error.
                const struct ggml_tensor * rhs = op->src[1];
                if (rhs == nullptr) {
                    return false;
                }
                return rhs->ne[1] == 1 ||
                       (rhs->ne[1] > 1 && std::getenv("GGML_XDNA_NPU_PREFILL") != nullptr);
            }
            // No execution, but the loader pre-allocates tensors in this buffer,
            // and ggml_backend_sched_backend_id_from_cur aborts on a pre-allocated
            // tensor whose backend rejects the op. These must stay claimed.
            case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW:
            case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE: case GGML_OP_CONT:
            // GGML_OP_SCALE is not metadata, but it is not ours either: the loader
            // asks for it on cache_r_l0, the recurrent DeltaNet state, once that
            // tensor sits in an AIE2_XRT buffer. compute_single_node rejects it and
            // the CPU delegate at graph_compute runs it in place on the same mapped
            case GGML_OP_SCALE:
            // CPY is the loader copying into the same pre-allocated state tensor.
            // compute_single_node rejects it and the CPU delegate runs it in place
            // on the mapped BO, so it is routed, not orphaned.
            case GGML_OP_CPY:
            // Row reads and writes of the recurrent caches. Same routing: the kernel
            // has no handler, the CPU delegate executes them on the mapped BO.
            case GGML_OP_SET_ROWS: case GGML_OP_GET_ROWS:
                return true;
            case GGML_OP_GATED_DELTA_NET:
                // Keep llama.cpp's fused GDN on the layer's backend via the CPU delegate.
                return device_ctx->cpu_internal && ggml_backend_supports_op(device_ctx->cpu_internal.get(), op);
            default:
                break;
        }
    }

    // Our kernel: Q8_0 x Q8_G64 at the shape blk.32's gate and up have. Admitted only
    // when the role is loaded, so an unarmed backend keeps falling back to the CPU.
    if (op->op == GGML_OP_MUL_MAT && op->src[0] != nullptr && op->src[1] != nullptr &&
        op->src[0]->type == GGML_TYPE_Q8_0 &&
        op->src[0]->ne[0] == 2560 && op->src[0]->ne[1] == 9216 &&
        op->src[1]->ne[0] == 2560 && op->src[1]->ne[1] == 1 &&
        op->type == GGML_TYPE_F32) {
        // Deliberately not gated on role.available: init_kernel runs after the scheduler's
        // first supports_op query, so requiring it made every query answer false and the
        // node was never placed. The dispatch branch handles a missing role explicitly.
        (void) dev;
        return true;
    }
    if (op->op != GGML_OP_MUL_MAT || op->src[0] == nullptr || op->src[1] == nullptr) return false;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

#define trace_candidate(reason) ((void) 0)
    switch (device_ctx->active_profile) {
        case ggml_backend_xdna_kernel_profile::none:
            // Plain-path/direct-probe mode intentionally does not
            // advertise operations to the scheduler.
            return false;

        case ggml_backend_xdna_kernel_profile::i16_256: {
            if (src0->type != GGML_TYPE_I16 ||
                src1->type != GGML_TYPE_I16 ||
                op->type != GGML_TYPE_F32) {
                return false;
            }

            constexpr int64_t size = 256;

            if (src0->ne[0] != size ||
                src0->ne[1] != size ||
                src0->ne[2] != 1 ||
                src0->ne[3] != 1 ||
                src1->ne[0] != size ||
                src1->ne[1] != size ||
                src1->ne[2] != 1 ||
                src1->ne[3] != 1 ||
                op->ne[0] != size ||
                op->ne[1] != size ||
                op->ne[2] != 1 ||
                op->ne[3] != 1) {
                return false;
            }

            return ggml_is_contiguous(src0) &&
                   ggml_is_contiguous(src1) &&
                   ggml_is_contiguous(op);
        }

        case ggml_backend_xdna_kernel_profile::q4k_q8k_k2560: {
            constexpr int64_t k = 2560;
            constexpr size_t q4_native_row_bytes = 10 * sizeof(block_q4_K);
            constexpr size_t f32_activation_bytes = static_cast<size_t>(k) * sizeof(float);
            const int64_t m = src0->ne[1];
            const bool artifact_available =
                m == 9216 ? device_ctx->q4_m9216_available :
                m == 1024 ? device_ctx->q4_m1024_available :
                m == 4096 ? device_ctx->q4_m4096_available :
                m == 8192 ? device_ctx->q4_m8192_available : false;
            // The batched profile carries up to eight tokens per element, so a
            // multi-column RHS is the normal case there, not a shape error. Every
            // other profile still requires one column and keeps R06.
            const bool batched_rhs_ok =
                ggml_xdna::q4_is_batched(device_ctx->active_q4_artifact_profile) &&
                src1->ne[1] >= 1 && src1->ne[1] <= 8;
            const char * reason = nullptr;
            if (src0->type != GGML_TYPE_Q4_K) {
                reason = "R02_SRC0_NOT_Q4_K";
            } else if (src1->type != GGML_TYPE_F32) {
                reason = "R03_SRC1_NOT_F32";
            } else if (op->type != GGML_TYPE_F32) {
                reason = "R04_DST_NOT_F32";
            } else if (src0->ne[0] != k) {
                reason = "R05_K_NOT_2560";
            } else if (src1->ne[1] != 1 && !batched_rhs_ok) {
                reason = "R06_RHS_COLS_NOT_1";
            } else if (m == 9216 && device_ctx->active_q4_artifact_profile != ggml_xdna::q4_artifact_profile::a8_16_batch_cache) {
                reason = "R13_FFN_SUBGRAPH_REQUIRES_ATOMIC_SCHEDULER_OWNERSHIP";
            } else if (!artifact_available || (m != 9216 && !ggml_xdna_ffn::scheduler_allows_q4_matvec(m))) {
                reason = "R07_M_NOT_WHITELISTED";
            } else if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[0] != k || src1->ne[2] != 1 || src1->ne[3] != 1 || op->ne[0] != m || op->ne[1] != src1->ne[1] || op->ne[2] != 1 || op->ne[3] != 1) {
                reason = "R12_OTHER_SHAPE";
            } else if (!ggml_is_contiguous(src0)) {
                reason = "R08_SRC0_LAYOUT_NOT_NATIVE";
            } else if (!ggml_is_contiguous(src1)) {
                reason = "R10_SRC1_NOT_CONTIGUOUS";
            } else if (!ggml_is_contiguous(op)) {
                reason = "R11_DST_NOT_CONTIGUOUS";
            } else if (src0->nb[1] != q4_native_row_bytes) {
                reason = "R08_SRC0_LAYOUT_NOT_NATIVE";
            } else if (src1->nb[1] != f32_activation_bytes) {
                reason = "R10_SRC1_NOT_CONTIGUOUS";
            } else if (op->nb[0] != sizeof(float)) {
                reason = "R11_DST_NOT_CONTIGUOUS";
            } else if (ggml_nbytes(src0) != static_cast<size_t>(m) * q4_native_row_bytes ||
                       ggml_nbytes(src1) != f32_activation_bytes * static_cast<size_t>(src1->ne[1]) ||
                       ggml_nbytes(op) != static_cast<size_t>(m) * static_cast<size_t>(src1->ne[1]) * sizeof(float)) {
                reason = "R12_OTHER_SIZE";
            }
            if (reason != nullptr) {
                trace_candidate(reason);
                return false;
            }
            trace_candidate("ACCEPT");
            return true;
        }

        case ggml_backend_xdna_kernel_profile::q4k_q8k_w2in_256:
            // Dedicated W2IN block profile (W2IN block profile).
            // The proven block ABI (q8 292 B + compact 32 B -> 32 x i32) has no
            // scheduler-advertised GEMM geometry; it is driven exclusively by
            // the explicit block probe on this profile, so the scheduler must
            // never route an operation here. The K=2560 profiles are untouched.
            return false;
    }

    return false;
}
#undef trace_candidate

// Permanent XDNA scheduler-offload policy: allow the scheduler to offload
// host-resident operations to XDNA only when they satisfy the same
// constraints enforced by supports_op(). supports_op() is the single source
// of truth for XDNA offload eligibility, so the invariant is
//
//     OFFLOADABLE(op) <=> SUPPORTED(op)
//
// An unsupported operation stays on the CPU/general backend; a supported one
// may be selected by the scheduler. This is the normal accelerator-offload
// policy for host-resident operations, not a CPU bypass.
static bool ggml_backend_xdna_device_offload_op(
        ggml_backend_dev_t dev,
        const struct ggml_tensor * op) {
    const bool supported = ggml_backend_xdna_device_supports_op(dev, op);
    return supported;
}

static bool ggml_backend_xdna_device_supports_buft(
        ggml_backend_dev_t dev,
        ggml_backend_buffer_type_t buft) {
    (void) dev;

    if (buft == nullptr) return false;
    // Host memory is accepted because those tensors are placed here too, and our own BO-backed
    // type must be accepted or the scheduler aborts on the buft it just assigned to this device.
    if (ggml_backend_buft_is_host(buft)) return true;
    return buft == ggml_backend_xdna_device_get_buffer_type(dev);
}

static const struct ggml_backend_device_i ggml_backend_xdna_device_i = {
    /* .get_name             = */ ggml_backend_xdna_device_get_name,
    /* .get_description      = */ ggml_backend_xdna_device_get_description,
    /* .get_memory           = */ ggml_backend_xdna_device_get_memory,
    /* .get_type             = */ ggml_backend_xdna_device_get_type,
    /* .get_props            = */ ggml_backend_xdna_device_get_props,
    /* .init_backend         = */ ggml_backend_xdna_device_init,
    /* .get_buffer_type      = */ ggml_backend_xdna_device_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ ggml_backend_xdna_device_buffer_from_host_ptr,
    /* .supports_op          = */ ggml_backend_xdna_device_supports_op,
    /* .supports_buft        = */ ggml_backend_xdna_device_supports_buft,
    /* .offload_op           = */ ggml_backend_xdna_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static const char * ggml_backend_xdna_reg_get_name(ggml_backend_reg_t reg) {
    (void) reg;
    return GGML_XDNA_NAME;
}

static size_t ggml_backend_xdna_reg_get_device_count(ggml_backend_reg_t reg) {
    const auto * device =
        static_cast<ggml_backend_device *>(reg->context);

    if (device == nullptr || device->context == nullptr) {
        return 0;
    }

    const auto * ctx =
        static_cast<ggml_backend_xdna_context *>(device->context);

    if (ctx->xrt_session == nullptr) return 0;
    return 1;
}

static ggml_backend_dev_t ggml_backend_xdna_reg_get_device(
        ggml_backend_reg_t reg,
        size_t index) {
    if (index != 0 || ggml_backend_xdna_reg_get_device_count(reg) == 0) {
        return nullptr;
    }

    return static_cast<ggml_backend_device *>(reg->context);
}

#if defined(GGML_XDNA_TASK352_ONE_SHOT)
static bool ggml_backend_xdna_task352_authorize_once(ggml_backend_reg_t reg, const char * claim_sha256) {
    if (reg == nullptr || reg->context == nullptr || claim_sha256 == nullptr || std::strlen(claim_sha256) != 64) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = claim_sha256[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    ggml_backend_xdna_atomic_ffn_config config;
    if (ctx == nullptr || ctx->xrt_session == nullptr || ctx->task352_authorization_consumed ||
        !ggml_backend_xdna_atomic_ffn_preflight(ctx, &config)) return false;
    ctx->xrt_session->submission_limit = 1;
    ctx->task352_claim_sha256 = claim_sha256;
    ctx->task352_authorization_consumed = true;
    ctx->task352_authorized = true;
    return true;
}
#endif
#if defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
static bool ggml_backend_xdna_task370_authorize_once(ggml_backend_reg_t reg, const char * claim_sha256) {
    if (reg == nullptr || reg->context == nullptr || claim_sha256 == nullptr || std::strlen(claim_sha256) != 64) return false;
    for (size_t i = 0; i < 64; ++i) {
        const char c = claim_sha256[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    ggml_backend_xdna_atomic_ffn_config config;
    if (ctx == nullptr || ctx->xrt_session == nullptr || ctx->task370_authorization_consumed ||
        ctx->active_backend_count != 0 || ctx->xrt_session->device_open_attempts.load() != 0 ||
        ctx->xrt_session->submissions.load() != 0 || !ggml_backend_xdna_atomic_ffn_preflight(ctx, &config) ||
        !ctx->xrt_session->configure_submission_limit(16)) return false;
    ctx->task370_claim_sha256 = claim_sha256;
    ctx->task370_authorization_consumed = true;
    ctx->task370_authorized = true;
    return true;
}
#if defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
static bool ggml_backend_xdna_task370_authorize_q6_once(ggml_backend_reg_t reg, const char * claim_sha256, const ggml_tensor * atomic_node) {
    if (reg == nullptr || reg->context == nullptr || claim_sha256 == nullptr || std::strlen(claim_sha256) != 64 || atomic_node == nullptr) return false;
    for (size_t i = 0; i < 64; ++i) { const char c = claim_sha256[i]; if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false; }
    ggml_xdna_ffn::graph_match match;
    if (!ggml_xdna_ffn::atomic_node_info(atomic_node, &match) || match.selected != ggml_xdna_ffn::mode::q6 || atomic_node->ne[0] != 2560 || atomic_node->ne[1] != 1) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    ggml_backend_xdna_atomic_ffn_config config;
    if (ctx == nullptr || ctx->xrt_session == nullptr || ctx->task370_authorization_consumed || ctx->active_backend_count != 0 ||
        ctx->xrt_session->device_open_attempts.load() != 0 || ctx->xrt_session->submissions.load() != 0 ||
        !ggml_backend_xdna_atomic_ffn_preflight(ctx, &config) || !ctx->xrt_session->configure_submission_limit(1)) return false;
    ctx->task370_claim_sha256 = claim_sha256; ctx->task370_authorization_consumed = true; ctx->task370_authorized = true; ctx->task370_q6_profile = true;
    return true;
}
#endif

static bool ggml_backend_xdna_task370_session_stats(ggml_backend_reg_t reg, uint32_t * opens, uint32_t * submissions,
        uint32_t * limit, uint32_t * completed, uint32_t * failed, int * last_ert_state, uint64_t * submit_wait_ns) {
    if (reg == nullptr || reg->context == nullptr || !opens || !submissions || !limit || !completed || !failed || !last_ert_state || !submit_wait_ns) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    if (ctx == nullptr || ctx->xrt_session == nullptr) return false;
    auto * session = ctx->xrt_session.get();
    *opens = session->device_open_attempts.load(std::memory_order_relaxed);
    *submissions = session->submissions.load(std::memory_order_relaxed);
    *limit = session->submission_limit.load(std::memory_order_relaxed);
    *completed = session->completed_runs.load(std::memory_order_relaxed);
    *failed = session->failed_runs.load(std::memory_order_relaxed);
    *last_ert_state = session->last_ert_state.load(std::memory_order_relaxed);
    *submit_wait_ns = session->submit_wait_ns_total.load(std::memory_order_relaxed);
    return true;
}
#if defined(GGML_XDNA_TASK370_HOST_TEST)
static bool ggml_backend_xdna_task370_host_test_claim_submission(ggml_backend_reg_t reg) {
    if (reg == nullptr || reg->context == nullptr) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    return ctx != nullptr && ctx->task370_authorized && ctx->xrt_session != nullptr &&
        ctx->xrt_session->device_open_attempts.load(std::memory_order_relaxed) == 0 &&
        ctx->xrt_session->claim_submission();
}
#endif
#endif
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
static bool ggml_backend_xdna_task352_session_counts(ggml_backend_reg_t reg, uint32_t * opens, uint32_t * submits) {
    if (reg == nullptr || reg->context == nullptr || opens == nullptr || submits == nullptr) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    if (ctx == nullptr || ctx->xrt_session == nullptr) return false;
    *opens = ctx->xrt_session->device_open_attempts.load(std::memory_order_relaxed);
    *submits = ctx->xrt_session->submissions.load(std::memory_order_relaxed);
    return true;
}
#endif

static const char * ggml_backend_xdna_ffn_scheduler_reason(ggml_backend_reg_t reg, const ggml_tensor * node) {
    // The atomic FFN route was removed from this backend: it had no working execution path in
    // llama.cpp and its node type can no longer be created (the graph hook is gone). Kept as a
    // stub because the scheduler-trace and submission-budget selftests still call it.
    (void) reg;
    (void) node;
    return "atomic_route_removed";
}

static bool ggml_backend_xdna_configure_submission_limit(ggml_backend_reg_t reg, uint32_t limit) {
    if (reg == nullptr || reg->context == nullptr) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    return ctx != nullptr && ctx->xrt_session != nullptr && ctx->active_backend_count > 0 &&
        ctx->active_profile == ggml_backend_xdna_kernel_profile::q4k_q8k_k2560 &&
        ctx->q4_m9216_available && ctx->xrt_session->configure_submission_limit(limit);
}
static bool ggml_backend_xdna_scheduler_preflight_state(
        ggml_backend_reg_t reg, uint32_t * opens, uint32_t * submissions, uint32_t * limit) {
    if (reg == nullptr || reg->context == nullptr || opens == nullptr || submissions == nullptr || limit == nullptr) return false;
    auto * device = static_cast<ggml_backend_device *>(reg->context);
    auto * ctx = device == nullptr ? nullptr : static_cast<ggml_backend_xdna_context *>(device->context);
    if (ctx == nullptr || ctx->xrt_session == nullptr) return false;
    *opens = ctx->xrt_session->device_open_attempts.load(std::memory_order_relaxed);
    *submissions = ctx->xrt_session->submissions.load(std::memory_order_relaxed);
    *limit = ctx->xrt_session->submission_limit.load(std::memory_order_relaxed);
    return ctx->task369_offline_scheduler_preflight;
}


static void * ggml_backend_xdna_reg_get_proc_address(
        ggml_backend_reg_t reg,
        const char * name) {
    (void) reg;

#if defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task370_authorize_once") == 0) {
        return (void *) ggml_backend_xdna_task370_authorize_once;
    }
#endif
#if defined(GGML_XDNA_TASK370_HOST_TEST)
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task370_host_test_claim_submission") == 0) {
        return (void *) ggml_backend_xdna_task370_host_test_claim_submission;
    }
#endif
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task352_authorize_once") == 0) {
        return (void *) ggml_backend_xdna_task352_authorize_once;
    }
#endif
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task352_session_counts") == 0) {
        return (void *) ggml_backend_xdna_task352_session_counts;
    }
#endif
    if (name != nullptr &&
        std::strcmp(name, "ggml_backend_xdna_run_i16_f32_matmul") == 0) {
        return (void *) ggml_backend_xdna_run_i16_f32_matmul;
    }

    if (name != nullptr &&
        std::strcmp(name, "ggml_backend_xdna_run_q4k_q8k_k2560") == 0) {
        return (void *) ggml_backend_xdna_run_q4k_q8k_k2560;
    }
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_configure_submission_limit") == 0) {
        return (void *) ggml_backend_xdna_configure_submission_limit;
    }
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_ffn_scheduler_reason") == 0) {
        return (void *) ggml_backend_xdna_ffn_scheduler_reason;
    }
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_configure_submission_limit") == 0) {
        return (void *) ggml_backend_xdna_configure_submission_limit;
    }
#if defined(GGML_XDNA_TASK370_PHYSICAL_AUTH)
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task370_authorize_q6_once") == 0) {
        return (void *) ggml_backend_xdna_task370_authorize_q6_once;
    }
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_task370_session_stats") == 0) {
        return (void *) ggml_backend_xdna_task370_session_stats;
    }
#endif
    if (name != nullptr && std::strcmp(name, "ggml_backend_xdna_scheduler_preflight_state") == 0) {
        return (void *) ggml_backend_xdna_scheduler_preflight_state;
    }
    return nullptr;
}

static const struct ggml_backend_reg_i ggml_backend_xdna_reg_i = {
    /* .get_name         = */ ggml_backend_xdna_reg_get_name,
    /* .get_device_count = */ ggml_backend_xdna_reg_get_device_count,
    /* .get_device       = */ ggml_backend_xdna_reg_get_device,
    /* .get_proc_address = */ ggml_backend_xdna_reg_get_proc_address,

};
#if defined(GGML_XDNA_FFN_HOST_TEST)
ggml_backend_t ggml_backend_xdna_test_backend_create(
        ggml_xdna_ffn::runtime * runtime, bool preflight_valid, bool authorized) {
    if (runtime == nullptr) return nullptr;
    auto * owner = new ggml_backend_xdna_ffn_test_owner();
    owner->device_context.active_profile = ggml_backend_xdna_kernel_profile::q4k_q8k_k2560;
    owner->device_context.active_backend_count = 1;
    owner->device_context.atomic_ffn_test_preflight_valid = preflight_valid;
    owner->device_context.atomic_ffn_test_authorized = authorized;
    owner->device.iface = ggml_backend_xdna_device_i;
    owner->device.reg = &owner->reg;
    owner->device.context = &owner->device_context;
    owner->reg.api_version = GGML_BACKEND_API_VERSION;
    owner->reg.iface = ggml_backend_xdna_reg_i;
    owner->reg.context = &owner->device;
    auto * backend_ctx = new ggml_backend_xdna_backend_context();
    backend_ctx->device_context = &owner->device_context;
    backend_ctx->atomic_ffn_test_runtime = runtime;
    backend_ctx->atomic_ffn_test_owner = owner;
    return new ggml_backend{ggml_backend_xdna_guid(), ggml_backend_xdna_i, &owner->device, backend_ctx};
}
#endif

ggml_backend_reg_t ggml_backend_xdna_reg(void) {
    static ggml_backend_xdna_context context =
        ggml_backend_xdna_create_context();

    static ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_xdna_reg_i,
        /* .context     = */ nullptr,
    };

    static ggml_backend_device device = {
        /* .iface   = */ ggml_backend_xdna_device_i,
        /* .reg     = */ &reg,
        /* .context = */ &context,
    };

    reg.context = &device;
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_xdna_reg)

// Moved here from ggml-xdna-ffn-xrt.cpp: the FFN atomic runtime that shared that file was
// removed, but the backend context still instantiates ggml_backend_xdna_xrt_session, so its
// four member definitions have to live somewhere.
bool ggml_backend_xdna_xrt_session::open_device(std::string * error) {
    std::lock_guard<std::mutex> lock(mutex);
    const bool opened = ggml_xdna_ffn::open_device_with_error([&]() {
        if (!device) { device_open_attempts.fetch_add(1, std::memory_order_relaxed); device = std::make_unique<xrt::device>(0); }
    }, error);
    if (!opened && error) {
        const char * root = std::getenv("XILINX_XRT");
        *error += " xrt_core_candidate=";
        *error += ggml_xdna_ffn::xrt_core_candidate_path(root);
    }
    if (std::getenv("GGML_XDNA_TASK370_TRACE") != nullptr)
        std::fprintf(stderr, "TASK370_XRT_OPEN attempts=%u status=%s%s%s\n",
            device_open_attempts.load(std::memory_order_relaxed), opened ? "PASS" : "FAIL",
            error != nullptr && !error->empty() ? " error=" : "", error != nullptr ? error->c_str() : "");
    return opened;
}

bool ggml_backend_xdna_xrt_session::configure_submission_limit(uint32_t limit) {
    return ggml_xdna_ffn::configure_submission_budget(submissions, submission_limit, limit);
}

bool ggml_backend_xdna_xrt_session::claim_submission() {
    return ggml_xdna_ffn::claim_limited_submission(submissions, submission_limit.load(std::memory_order_acquire));
}

ggml_backend_xdna_xrt_session::~ggml_backend_xdna_xrt_session() {
    ffn_output.reset(); ffn_down.reset(); ffn_gateup.reset(); ffn_instruction.reset();
    ffn_kernel.reset(); ffn_context.reset(); ffn_xclbin.reset(); device.reset();
}
