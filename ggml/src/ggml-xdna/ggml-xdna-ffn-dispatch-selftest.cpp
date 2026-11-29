#include "ggml-xdna-ffn-dispatch.h"
#include "ggml-xdna-device-open.h"
#include "ggml-quants.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdlib>
#include <thread>

namespace {
void set_task403_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value == nullptr ? "" : value);
#else
    if (value == nullptr) unsetenv(name); else setenv(name, value, 1);
#endif
}
int failures = 0;
void check(bool ok, const char * what) { if (!ok) { std::fprintf(stderr, "FFN_SELFTEST_FAIL %s\n", what); ++failures; } }

struct fixture {
    ggml_context * ctx = nullptr;
    ggml_tensor * gate_w = nullptr, * up_w = nullptr, * down_w = nullptr, * input = nullptr;
    ggml_tensor * gate = nullptr, * up = nullptr, * silu = nullptr, * product = nullptr, * out = nullptr;
    ggml_cgraph * graph = nullptr;
    explicit fixture(ggml_type type) {
        ggml_init_params params{}; params.mem_size = 160ull * 1024 * 1024;
        ctx = ggml_init(params);
        gate_w = ggml_new_tensor_2d(ctx, type, 2560, 9216);
        up_w = ggml_new_tensor_2d(ctx, type, 2560, 9216);
        down_w = ggml_new_tensor_2d(ctx, type, 9216, 2560);
        input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2560);
        gate = ggml_mul_mat(ctx, gate_w, input);
        up = ggml_mul_mat(ctx, up_w, input);
        silu = ggml_silu(ctx, gate);
        product = ggml_mul(ctx, silu, up);
        out = ggml_mul_mat(ctx, down_w, product);
        graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        std::memset(gate_w->data, 0, ggml_nbytes(gate_w));
        std::memset(up_w->data, 0, ggml_nbytes(up_w));
        std::memset(down_w->data, 0, ggml_nbytes(down_w));
        std::memset(input->data, 0, ggml_nbytes(input));
    }
    ~fixture() { ggml_free(ctx); }
};

struct mock_runtime final : ggml_xdna_ffn::runtime {
    std::vector<std::string> calls;
    std::string fail_at;
    
    size_t upload_requested_bytes = 0;
    bool open(const char *, const char * sha, std::string * error) override {
        calls.emplace_back("open");
        if (!sha || std::strlen(sha) != 64) { if (error) *error = "open-fail"; return false; }
        if (fail_at == "open") return ggml_xdna_ffn::open_device_with_error([]() {
            throw std::system_error(std::error_code(5, std::system_category()), "injected device open failure");
        }, error);
        return true;
    }
    bool allocate(size_t i, size_t g, size_t d, size_t o, std::string * error) override {
        calls.emplace_back("allocate");
        if (i != 347720 || g != 39582720 || d != 19353600 || o != 10240 || fail_at == "allocate") { if (error) *error = "allocate-fail"; return false; }
        return true;
    }
    bool upload(const ggml_xdna_ffn::invocation & p, std::string * error) override {
        calls.emplace_back(p.selected == ggml_xdna_ffn::mode::q4 ? "upload-q4" : "upload-q6");
        
        upload_requested_bytes = p.instructions.size() + p.gateup.size() + p.down.size();
        if (p.instructions.size() != 347720 || fail_at == "upload") { if (error) *error = "upload-fail"; return false; }
        return true;
    }
    bool submit_and_wait(std::string * error) override {
        calls.emplace_back("submit-wait");
        if (fail_at == "submit") { if (error) *error = "submit-fail"; return false; }
        return true;
    }
    bool download(float * output, size_t elements, std::string * error) override {
        calls.emplace_back("download");
        if (elements != 2560 || fail_at == "download") { if (error) *error = "download-fail"; return false; }
        for (size_t i = 0; i < elements; ++i) output[i] = 1.0f;
        return true;
    }
    void close() noexcept override { calls.emplace_back("close"); }
};

bool make_instructions(const std::filesystem::path & path) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    std::vector<char> bytes(347720, '\0');
    return f.write(bytes.data(), static_cast<std::streamsize>(bytes.size())).good();
}
}

int main() {
    using namespace ggml_xdna_ffn;
    check(xrt_core_candidate_path("C:\\Xilinx\\XRT") == "C:\\Xilinx\\XRT\\bin\\xrt_core.dll",
          "xrt-core-candidate-uses-XILINX_XRT-bin");
    check(xrt_core_candidate_path(nullptr) == "<XILINX_XRT unset>" &&
          xrt_core_candidate_path("") == "<XILINX_XRT unset>", "xrt-core-candidate-unset");
    {
        std::string error = "stale";
        int calls = 0;
        check(open_device_with_error([&]() { ++calls; }, &error) && error.empty() && calls == 1,
              "device-open-success-clears-error");
        const std::system_error original(std::error_code(5, std::system_category()), "injected device open failure");
        check(!open_device_with_error([&]() { throw original; }, &error) &&
              error == std::string("xrt_device_open_failed phase=xrt::device(0): ") + original.what() +
                  " code=5 category=" + original.code().category().name(),
              "device-open-preserves-system-message-phase-and-code");
        check(!open_device_with_error([]() { throw std::runtime_error("original XRT message code=0x80070005"); }, &error) &&
              error == "xrt_device_open_failed phase=xrt::device(0): original XRT message code=0x80070005",
              "device-open-preserves-plain-exception-message");
        check(!open_device_with_error([]() { throw 42; }, &error) &&
              error == "xrt_device_open_failed phase=xrt::device(0): unknown_xrt_device_open_failure",
              "device-open-unknown-exception");
        check(open_device_with_error([]() {}, nullptr), "device-open-null-error-success");
        check(!open_device_with_error([&]() { throw original; }, nullptr), "device-open-null-error-system-failure");
        check(!open_device_with_error([]() { throw std::runtime_error("failure"); }, nullptr),
              "device-open-null-error-plain-failure");
        check(!open_device_with_error([]() { throw 42; }, nullptr), "device-open-null-error-unknown-failure");
    }
    check(!scheduler_ffn_dispatch_enabled, "scheduler-dispatch-remains-disabled-until-atomic-contract");
    check(!scheduler_allows_q4_matvec(9216) && scheduler_allows_q4_matvec(4096) &&
          !scheduler_allows_q4_matvec(2048), "scheduler-q4-full-ffn-fallback-policy");
    check(valid_memory_groups({0x00020001, 0x00020000, 0x00020000, 0x00020000}) &&
          !valid_memory_groups({0x00020000, 0x00020000, 0x00020000, 0x00020000}) &&
          !valid_memory_groups({0x00020001, 0x00030000, 0x00020000, 0x00020000}),
          "xrt-static-memory-group-contract");
    {
        fixture f(GGML_TYPE_Q4_K);
        ggml_set_name(f.gate_w, "blk.4.ffn_gate.weight");
        ggml_set_name(f.up_w, "blk.4.ffn_up.weight");
        ggml_set_name(f.down_w, "blk.4.ffn_down.weight");
        graph_match match{};
        int64_t layer = -1;
        ggml_set_name(f.out, "ffn_out-4");
        check(recognize(f.graph, &match, nullptr) && validate_capture_identity(match, &layer) && layer == 4,
              "task379-real-ffn-out-layer4-name-matches-weight-graph");
        graph_match wrong_type = match;
        wrong_type.selected = mode::q6;
        check(!validate_capture_identity(wrong_type, &layer), "task379-mode-weight-type-mismatch-rejected");
        ggml_set_name(f.out, "ffn_atomic-4");
        check(recognize(f.graph, &match, nullptr) && validate_capture_identity(match, &layer) && layer == 4,
              "task379-atomic-alias-layer4");
        ggml_set_name(f.out, "unknown_ffn-4");
        check(recognize(f.graph, &match, nullptr) && !validate_capture_identity(match, &layer),
              "task379-unknown-node-rejected");
        ggml_set_name(f.out, "ffn_out-4x");
        check(recognize(f.graph, &match, nullptr) && !validate_capture_identity(match, &layer),
              "task379-malformed-layer-rejected");
        ggml_set_name(f.out, "ffn_out-33");
        check(recognize(f.graph, &match, nullptr) && !validate_capture_identity(match, &layer),
              "task379-out-of-range-layer-rejected");
        ggml_set_name(f.out, "ffn_out-5");
        check(recognize(f.graph, &match, nullptr) && !validate_capture_identity(match, &layer),
              "task379-layer-weight-association-mismatch-rejected");
        ggml_set_name(f.out, "ffn_out-4");
        match.output = f.gate;
        check(!validate_capture_identity(match, &layer), "task379-ambiguous-graph-output-rejected");
    }
    {
        fixture q4(GGML_TYPE_Q4_K); graph_match match; std::string why;
        check(recognize(q4.graph, &match, &why) && match.selected == mode::q4, "valid-q4-subgraph");
    }
    {
        fixture q6(GGML_TYPE_Q6_K); graph_match match; std::string why;
        check(recognize(q6.graph, &match, &why) && match.selected == mode::q6, "valid-q6-subgraph");
    }
    {
        fixture incomplete(GGML_TYPE_Q4_K); ggml_cgraph * graph = ggml_new_graph(incomplete.ctx);
        ggml_build_forward_expand(graph, incomplete.gate); graph_match match; std::string why;
        check(!recognize(graph, &match, &why), "incomplete-subgraph-rejected");
    }
    {
        fixture wrong_shape(GGML_TYPE_Q4_K); wrong_shape.gate_w->ne[1] = 9215; graph_match match; std::string why;
        check(!recognize(wrong_shape.graph, &match, &why), "wrong-shape-rejected");
    }
    {
        fixture wrong_stride(GGML_TYPE_Q6_K); wrong_stride.up_w->nb[1] += 1; graph_match match; std::string why;
        check(!recognize(wrong_stride.graph, &match, &why), "wrong-stride-rejected");
    }
    {
        fixture extra(GGML_TYPE_Q4_K); ggml_tensor * bias = ggml_new_tensor_1d(extra.ctx, GGML_TYPE_F32, 2560);
        ggml_tensor * added = ggml_add(extra.ctx, extra.out, bias); ggml_cgraph * graph = ggml_new_graph(extra.ctx);
        ggml_build_forward_expand(graph, added); graph_match match; std::string why;
        check(!recognize(graph, &match, &why), "extra-operation-or-bias-rejected");
    }
    {
        fixture f(GGML_TYPE_Q4_K); graph_match match; std::string why;
        auto * first_q4 = static_cast<block_q4_K *>(f.gate_w->data);
        first_q4->d = ggml_fp32_to_fp16(1.0f); first_q4->dmin = ggml_fp32_to_fp16(2.0f);
        check(recognize(f.graph, &match, &why), "packer-fixture-match");
        invocation packed; timings t;
        std::vector<uint8_t> test_instructions(347720, 0);
        check(pack_weights(match, test_instructions, &packed, &why, &t), "q4-packing");
        check(packed.selected == mode::q4 && packed.instructions.size() == 347720 &&
              packed.gateup.size() == 39582720 && packed.down.size() == 19353600 && t.packing_ns > 0,
              "q4-packer-mode-and-bo-extents");
        float scale = 0, minimum = 0;
        std::memcpy(&scale, packed.gateup.data() + 144, sizeof(scale));
        std::memcpy(&minimum, packed.gateup.data() + 148, sizeof(minimum));
        check(scale == 1.0f && minimum == 2.0f && packed.gateup[16800] == 0 &&
              packed.gateup[33600] == 0 && packed.down[5472] == 0, "q4_packer_scale_offsets_padding_and_q8");
        mock_runtime xrt; float output[2560]{};
        const int task403_failures_before = failures;
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE", "0");
        q4_weight_cache disabled_cache;
        invocation disabled_result;
        check(pack_weights(match, test_instructions, &disabled_result, &why, nullptr, &disabled_cache) &&
              disabled_result.gateup == packed.gateup && disabled_result.down == packed.down &&
              !disabled_cache.snapshot().enabled, "task403-cache-off-byte-identical");

        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE", "1");
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", "536870912");
        q4_weight_cache cache;
        invocation miss, uncached_dynamic, hit;
        check(pack_weights(match, test_instructions, &miss, &why, nullptr, &cache) &&
              miss.gateup == packed.gateup && miss.down == packed.down, "task403-first-miss-byte-identical");
        static_cast<float *>(f.input->data)[0] = 0.5f;
        check(pack_weights(match, test_instructions, &uncached_dynamic, &why) &&
              pack_weights(match, test_instructions, &hit, &why, nullptr, &cache) &&
              hit.gateup == uncached_dynamic.gateup && hit.down == uncached_dynamic.down &&
              hit.gateup != miss.gateup, "task403-hit-refreshes-dynamic-q8");
        static_cast<float *>(f.input->data)[0] = 0.0f;
        static_cast<block_q4_K *>(f.gate_w->data)->qs[0] ^= 1;
        invocation mutated_uncached, mutated_cached;
        check(pack_weights(match, test_instructions, &mutated_uncached, &why) &&
              pack_weights(match, test_instructions, &mutated_cached, &why, nullptr, &cache) &&
              mutated_cached.gateup == mutated_uncached.gateup && mutated_cached.down == mutated_uncached.down,
              "task403-same-pointer-mutation-invalidates");
        std::vector<uint8_t> concurrent_a, concurrent_b;
        bool thread_a_ok = false, thread_b_ok = false;
        std::thread thread_a([&] { invocation out; thread_a_ok = pack_weights(match, test_instructions, &out, nullptr, nullptr, &cache); concurrent_a = std::move(out.gateup); });
        std::thread thread_b([&] { invocation out; thread_b_ok = pack_weights(match, test_instructions, &out, nullptr, nullptr, &cache); concurrent_b = std::move(out.gateup); });
        thread_a.join(); thread_b.join();
        const int64_t saved_rows = f.gate_w->ne[1];
        f.gate_w->ne[1] = saved_rows - 1;
        invocation shape_rejected;
        check(!pack_weights(match, test_instructions, &shape_rejected, &why, nullptr, &cache), "task403-shape-change-rejected");
        f.gate_w->ne[1] = saved_rows;
        mock_runtime cache_runtime; float cache_output[2560]{};
        check(execute(cache_runtime, "mock.xclbin", hit, cache_output, 2560, nullptr, &why) &&
              cache_runtime.upload_requested_bytes == 347720 + 39582720 + 19353600,
              "task403-mock-retains-full-existing-sync-payload");
        
        check(thread_a_ok && thread_b_ok && concurrent_a == concurrent_b, "task403-concurrent-cache-access");
        const auto cache_stats = cache.snapshot();
        check(cache_stats.enabled && cache_stats.hits >= 3 && cache_stats.misses == 2 &&
              cache_stats.invalidations == 2 && cache_stats.static_bytes_reused > 0 &&
              cache_stats.h2d_requested == 5ull * (347720 + 39582720 + 19353600 + 10240) &&
              cache_stats.h2d_avoided == 0, "task403-cache-counters-and-no-h2d-claim");
        std::fprintf(stderr, "TASK403_CACHE_METRICS hits=%llu misses=%llu invalidations=%llu evictions=%llu fallbacks=%llu native_bytes_packed=%llu static_bytes_reused=%llu bytes=%zu peak_bytes=%zu limit_bytes=%zu h2d_requested_unchanged=%llu h2d_avoided=0\n",
            static_cast<unsigned long long>(cache_stats.hits), static_cast<unsigned long long>(cache_stats.misses),
            static_cast<unsigned long long>(cache_stats.invalidations), static_cast<unsigned long long>(cache_stats.evictions),
            static_cast<unsigned long long>(cache_stats.fallbacks), static_cast<unsigned long long>(cache_stats.native_bytes_packed),
            static_cast<unsigned long long>(cache_stats.static_bytes_reused), cache_stats.bytes, cache_stats.peak_bytes,
            cache_stats.limit_bytes, static_cast<unsigned long long>(cache_stats.h2d_requested));

        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", "1");
        q4_weight_cache capped_cache;
        invocation capped;
        check(pack_weights(match, test_instructions, &capped, &why, nullptr, &capped_cache) &&
              capped.gateup == mutated_uncached.gateup && capped.down == mutated_uncached.down &&
              capped_cache.snapshot().fallbacks == 1 && capped_cache.snapshot().bytes == 0,
              "task403-cap-fallback-byte-identical");
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", "536870912");
        q4_weight_cache allocation_failure_cache;
        set_task403_env("GGML_XDNA_FFN_TEST_FAIL_CACHE_ALLOC", "1");
        invocation allocation_fallback;
        const bool allocation_fallback_ok = pack_weights(match, test_instructions, &allocation_fallback, &why, nullptr, &allocation_failure_cache);
        set_task403_env("GGML_XDNA_FFN_TEST_FAIL_CACHE_ALLOC", nullptr);
        check(allocation_fallback_ok && allocation_fallback.gateup == mutated_uncached.gateup &&
              allocation_fallback.down == mutated_uncached.down && allocation_failure_cache.snapshot().fallbacks == 1 &&
              allocation_failure_cache.snapshot().bytes == 0, "task403-allocation-failure-fallback-byte-identical");
        for (invocation * item : {&disabled_result, &miss, &uncached_dynamic, &hit, &mutated_uncached, &mutated_cached, &capped, &allocation_fallback}) {
            std::vector<uint8_t>().swap(item->instructions);
            std::vector<uint8_t>().swap(item->gateup);
            std::vector<uint8_t>().swap(item->down);
        }
        std::vector<uint8_t>().swap(concurrent_a); std::vector<uint8_t>().swap(concurrent_b);

        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", "110000000");
        q4_weight_cache lru_cache;
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", nullptr);
        ggml_set_name(f.gate_w, "blk.4.ffn_gate.weight");
        ggml_set_name(f.up_w, "blk.4.ffn_up.weight");
        ggml_set_name(f.down_w, "blk.4.ffn_down.weight");
        invocation layer4, layer5;
        check(pack_weights(match, test_instructions, &layer4, &why, nullptr, &lru_cache), "task403-lru-first-layer");
        ggml_set_name(f.gate_w, "blk.5.ffn_gate.weight");
        ggml_set_name(f.up_w, "blk.5.ffn_up.weight");
        ggml_set_name(f.down_w, "blk.5.ffn_down.weight");
        check(pack_weights(match, test_instructions, &layer5, &why, nullptr, &lru_cache) &&
              layer5.gateup == layer4.gateup && layer5.down == layer4.down &&
              lru_cache.snapshot().evictions == 1 && lru_cache.snapshot().bytes <= lru_cache.snapshot().limit_bytes,
              "task403-deterministic-eviction-layer-alternation");
        std::fprintf(stderr, "TASK403_HOST_CACHE_SELFTEST=%s\n", failures == task403_failures_before ? "PASS" : "FAIL");
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE", "0");
        set_task403_env("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES", nullptr);
        check(execute(xrt, "mock.xclbin", packed, output, 2560, &t, &why), "q4_pack_dispatch_mock_chain");
        check(xrt.calls.size() == 6 && xrt.calls[2] == "upload-q4", "q4_mock_dispatch_selected");
        const auto wrong_stream = std::filesystem::temp_directory_path() / "ggml-xdna-task347-invalid-insts.bin";
        check(make_instructions(wrong_stream), "invalid-instruction-fixture-write");
        invocation rejected;
        check(!pack(match, wrong_stream.string().c_str(), wrong_stream.string().c_str(), &rejected, &why),
              "nonbaseline_instruction_stream_rejected");
        std::filesystem::remove(wrong_stream);
    }
    {
        fixture f(GGML_TYPE_Q6_K); graph_match match; std::string why;
        std::memset(f.gate_w->data, 0x31, ggml_nbytes(f.gate_w));
        std::memset(f.up_w->data, 0x42, ggml_nbytes(f.up_w));
        std::memset(f.down_w->data, 0x53, ggml_nbytes(f.down_w));
        check(recognize(f.graph, &match, &why) && match.selected == mode::q6, "q6-packer-fixture-match");
        invocation packed; timings t;
        std::vector<uint8_t> test_instructions(347720, 0);
        check(pack_weights(match, test_instructions, &packed, &why, &t), "q6-packing");
        check(packed.selected == mode::q6 && packed.instructions.size() == 347720 &&
              packed.gateup.size() == 39582720 && packed.down.size() == 19353600 && t.packing_ns > 0,
              "q6-packer-mode-and-bo-extents");
        // Start of the up matrix: one full gate matrix of the G64 transport
        // (144 chunks: segment 0 carries the 3040-byte activation record).
        const size_t up_offset = 19791360;
        check(packed.gateup[0] == 0x31 && packed.gateup[33600] == 0 &&
              packed.gateup[up_offset] == 0x42 && packed.down[0] == 0x53,
              "q6_packer_gate_q8_up_and_down_order");
        mock_runtime xrt; float output[2560]{};
        check(execute(xrt, "mock.xclbin", packed, output, 2560, &t, &why), "q6_pack_dispatch_mock_chain");
        check(xrt.calls.size() == 6 && xrt.calls[2] == "upload-q6", "q6_mock_dispatch_selected");
    }
    {
        invocation packed; packed.selected = mode::q6; packed.instructions.resize(347720);
        packed.gateup.resize(39582720); packed.down.resize(19353600);
        mock_runtime xrt; timings t; float output[2560]{}; std::string error;
        check(execute(xrt, "mock.xclbin", packed, output, 2560, &t, &error), "mock-q6-execution");
        const std::vector<std::string> expected{"open", "allocate", "upload-q6", "submit-wait", "download", "close"};
        check(xrt.calls == expected && output[2559] == 1.0f && t.total_ns >= t.submit_wait_ns,
              "mock-call-order-output-and-timers");
    }
    for (const char * failure : {"open", "allocate", "upload", "submit", "download"}) {
        invocation packed; packed.instructions.resize(347720); packed.gateup.resize(39582720); packed.down.resize(19353600);
        mock_runtime xrt; xrt.fail_at = failure; float output[2560]{}; std::string error;
        check(!execute(xrt, "mock.xclbin", packed, output, 2560, nullptr, &error), "injected-failure-propagated");
        check(!xrt.calls.empty() && xrt.calls.back() == "close", "failure-cleanup");
        if (xrt.fail_at == "open") {
            const std::system_error original(std::error_code(5, std::system_category()), "injected device open failure");
            check(error == std::string("xrt_device_open_failed phase=xrt::device(0): ") + original.what() +
                      " code=5 category=" + original.code().category().name(),
                  "device-open-diagnostic-survives-execute-and-cleanup");
            check(xrt.calls == std::vector<std::string>{"open", "close"}, "device-open-failure-stops-before-allocation");
        }
    }
    if (failures) return 1;
    std::puts("GGML_XDNA_FFN_DISPATCH_SELFTEST=PASS scheduler_dispatch=DISABLED hardware_calls=0");
    return 0;
}
