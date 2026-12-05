#pragma once

// Private XDNA backend/diagnostic implementation boundary. Not installed and
// not part of ggml-backend.h or a stable ABI. Q4 shares its registered XCLBIN
#include "ggml-xdna-profile.h"
// and hardware context at device scope; kernels and BOs remain backend-owned.
#include "ggml-backend.h"
#include "ggml-xdna-sha256.h"
namespace ggml_xdna_ffn { class runtime; class q4_weight_cache; }
#include "ggml-xdna-q4-profile.h"
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#include <cstddef>
#include <cstdint>
#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <set>
#include <unordered_map>
#include <vector>

void ggml_backend_xdna_format_sha256(const unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE], char out[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1]);
bool ggml_backend_xdna_hash_file_sha256(const std::string & path, unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE]);
void ggml_backend_xdna_sync_host_written_bo(xrt::bo & bo, const char * what);

struct ggml_backend_xdna_backend_context;

// Share the validated Q4 image and optional Gate/Up BF16 image across backend instances.
struct ggml_backend_xdna_q4_shared_resources {
    std::mutex state_mutex;
    std::mutex resource_mutex;
    std::string xclbin_path;
    std::string xclbin_sha256;
    std::string xclbin_uuid;
    std::string registered_uuid;
    std::string failure_message;
    bool failure_latched = false;
    size_t xclbin_registration_count = 0;
    std::shared_ptr<xrt::xclbin> xclbin;
    std::string gate_up_bf16_path;
    std::string gate_up_bf16_sha256;
    std::string gate_up_bf16_uuid;
    std::string gate_up_bf16_registered_uuid;
    std::string gate_up_bf16_failure_message;
    bool gate_up_bf16_failure_latched = false;
    size_t gate_up_bf16_registration_count = 0;
    std::shared_ptr<xrt::xclbin> gate_up_bf16_xclbin;
    std::shared_ptr<xrt::hw_context> gate_up_bf16_hw_context;
    std::shared_ptr<xrt::hw_context> hw_context;
};
// One registry-owned XRT session. The executor borrows these resources; it never opens a second device.
struct ggml_backend_xdna_xrt_session {
    std::mutex mutex;
    std::unique_ptr<xrt::device> device;
    std::shared_ptr<xrt::xclbin> ffn_xclbin;
    std::shared_ptr<xrt::hw_context> ffn_context;
    std::unique_ptr<xrt::kernel> ffn_kernel;
    std::unique_ptr<xrt::bo> ffn_instruction, ffn_gateup, ffn_down, ffn_output;
    
    std::atomic<uint32_t> submissions{0};
    std::atomic<uint32_t> device_open_attempts{0};
    std::atomic<uint32_t> submission_limit{UINT32_MAX};
    std::string ffn_xclbin_sha256;
    std::atomic<uint32_t> completed_runs{0}, failed_runs{0};
    std::atomic<int> last_ert_state{-1};
    std::atomic<uint64_t> submit_wait_ns_total{0};
    bool configure_submission_limit(uint32_t limit);
    bool open_device(std::string * error);
    bool claim_submission();
    ~ggml_backend_xdna_xrt_session();
};

struct ggml_backend_xdna_context {
    std::shared_ptr<ggml_backend_xdna_xrt_session> xrt_session =
        std::make_shared<ggml_backend_xdna_xrt_session>();
    xrt::device * xrt_device = nullptr; // non-owning alias into xrt_session

    // Published by init_kernel, which llama.cpp calls when it creates the backend, i.e. before
    // it allocates the model buffers. The buffer allocator needs both and get_buffer_type()
    // only receives a device handle, so they are stored here.
    std::shared_ptr<xrt::hw_context> shared_ctx;
    uint32_t shared_group = 0;

    // One delegate per device, not per backend: two backends are instantiated per run, and two
    // CPU thread pools would contend for the same cores. Delegates every node that is not a
    // MUL_MAT; ggml-xdna cannot link the CPU backend (cycle xdna -> ggml -> backends -> xdna),
    // so it is resolved at runtime.
    // Owned through a shared_ptr with a custom deleter, so the struct stays trivially copyable
    // and the delegate is freed exactly once, whatever copies exist. ggml_backend_free is not
    // exported from ggml.dll either, hence iface.free in the deleter.
    std::shared_ptr<ggml_backend> cpu_internal;
    std::shared_ptr<ggml_backend_xdna_q4_shared_resources> q4_shared =
        std::make_shared<ggml_backend_xdna_q4_shared_resources>();
    std::string description = "AMD XDNA NPU (XRT device 0)";
    std::string device_id;

    // supports_op() is a device-level callback, therefore every live
    // backend instance sharing this device must expose the same profile.
    ggml_backend_xdna_kernel_profile active_profile =
        ggml_backend_xdna_kernel_profile::none;
    size_t active_backend_count = 0;
    ggml_xdna::q4_artifact_profile active_q4_artifact_profile =
        ggml_xdna::q4_artifact_profile::a8_16;
    bool q4_m9216_available = false;
    std::shared_ptr<std::mutex> atomic_ffn_preflight_mutex = std::make_shared<std::mutex>();
    bool atomic_ffn_preflight_checked = false;
    bool atomic_ffn_preflight_valid = false;
    std::string atomic_ffn_xclbin_path;
    bool task369_offline_scheduler_preflight = false;
    bool task370_authorization_consumed = false;
    bool task370_authorized = false;
    bool task370_q6_profile = false;
    std::string task370_claim_sha256;
    std::string atomic_ffn_q4_instructions_path;
    std::string atomic_ffn_q6_instructions_path;
#if defined(GGML_XDNA_TASK352_ONE_SHOT)
    bool task352_authorization_consumed = false;
    bool task352_authorized = false;
    std::string task352_claim_sha256;
#endif
#if defined(GGML_XDNA_FFN_HOST_TEST)
    bool atomic_ffn_test_preflight_valid = false;
    bool atomic_ffn_test_authorized = false;
#endif
    bool q4_m1024_available = false;
    bool q4_m2560_available = false;
    bool q4_m4096_available = false;
    bool q4_m8192_available = false;
};

struct ggml_backend_xdna_q4_cache_entry {
    size_t m = 0;
    size_t native_bytes = 0;
    size_t transport_bytes = 0;
    std::vector<uint8_t> transport;
};

enum class ggml_backend_xdna_q4_shape {
    m9216,
    m4096,
    m8192,
    m1024,
};

struct ggml_backend_xdna_q4_transport_cache {
    bool enabled = false;
    bool env_checked = false;

    std::unordered_map<const void *, ggml_backend_xdna_q4_cache_entry> entries;

};


struct ggml_backend_xdna_batched_state {
    size_t rows = 0;
    std::string xclbin_path;
    std::vector<uint32_t> instructions;
    std::shared_ptr<xrt::xclbin> xclbin;
    std::shared_ptr<xrt::hw_context> hw_context;
    std::unique_ptr<xrt::kernel> kernel;
    std::unique_ptr<xrt::bo> bo_instr, bo_q4, bo_q8, bo_out;
    uint32_t group_instr = 0, group_q4 = 0, group_q8 = 0, group_out = 0;
    void * buf_instr = nullptr, * buf_q4 = nullptr, * buf_q8 = nullptr;
    float * buf_out = nullptr;
    uint32_t instruction_count = 0;
    bool bos_initialized = false;
    bool available = false;
};

struct ggml_backend_xdna_backend_context {
    std::unordered_map<const ggml_tensor *, std::unique_ptr<xrt::bo>> b1_weight_bos;
    uint64_t b1_completed = 0;
    size_t b1_weight_bytes = 0;
    std::shared_ptr<ggml_backend> b1_replay_cpu;
    double b1_weight_ms = 0;
    double b1_activation_ms = 0;
    double b1_input_ms = 0;
    double b1_submit_wait_ms = 0;
    double b1_output_ms = 0;
    ggml_backend_xdna_context * device_context = nullptr;

    // Shapes already verified numerically by this backend instance. Per instance, not per
    // process: a reloaded model must be verified again, and a static set would hide that.
    std::set<int64_t> spotchecked_m;
    uint64_t backend_instance_id = 0;

#if defined(GGML_XDNA_BUILD_DIAGNOSTICS)
    // Perf counters that are actually compiled. The 88 GGML_XDNA_DIAG_ONLY sites in
    // ggml-xdna.cpp reference ctx->timers and 24 other fields that have never been
    // declared: the macro is #define'd to ((void)0), so none of that code has ever
    // been compiled. These three are real on purpose -- they answer whether the
    // 24x slowdown lives in the weight sync or in the kernel wait.
    double hot_q4_sync_ms = 0.0;
    // Time to construct and enqueue the xrt::run object itself, outside the wait.
    double hot_submit_construct_ms = 0.0;
    double hot_q8_sync_ms = 0.0;
    double hot_out_sync_ms = 0.0;
    unsigned long long hot_q4_to_device = 0;
    double hot_submit_wait_ms = 0.0;
    unsigned long long hot_run_count = 0;
    double hot_q4_cache_ms = 0.0;
    double hot_q8_quant_ms = 0.0;
#endif

    ggml_backend_xdna_kernel_profile kernel_profile =
        ggml_backend_xdna_kernel_profile::none;
    ggml_xdna::q4_artifact_profile q4_artifact_profile =
        ggml_xdna::q4_artifact_profile::a8_16;

    bool device_profile_registered = false;
    bool task369_offline_scheduler_preflight = false;
#if defined(GGML_XDNA_FFN_HOST_TEST)
    ggml_xdna_ffn::runtime * atomic_ffn_test_runtime = nullptr;
    void * atomic_ffn_test_owner = nullptr;
#endif
    std::mutex atomic_ffn_q4_cache_mutex;
    std::unique_ptr<ggml_xdna_ffn::q4_weight_cache> atomic_ffn_q4_cache;

    std::string xclbin_path;
    std::string instructions_path;
    std::vector<uint32_t> instructions;

    std::string kernel_name = "MLIR_AIE";

    std::shared_ptr<xrt::xclbin> xclbin;
    std::shared_ptr<xrt::hw_context> hw_context;
    std::unique_ptr<xrt::kernel> kernel;

    // Persistent Q4_K K=2560 BOs remain private to this backend instance.
    std::unique_ptr<xrt::bo> q4_bo_instr;
    std::unique_ptr<xrt::bo> q4_bo_q4;
    std::unique_ptr<xrt::bo> q4_bo_q8;
    std::unique_ptr<xrt::bo> q4_bo_out;

    void * q4_buf_instr = nullptr;
    void * q4_buf_q4 = nullptr;
    void * q4_buf_q8 = nullptr;
    float * q4_buf_out = nullptr;

    uint32_t q4_instruction_count = 0;
    bool q4_bos_initialized = false;

    // Our kernel: Q8_0 x Q8_G64. Two roles, two XCLBINs, two contexts. The canonical
    // profile fits in one image; this one cannot, and loading both roles into one slot
    // would let the second acquisition overwrite the first, so the down dispatch would
    // run the gate kernel: wrong numbers, no crash.
    struct q8_role {
        std::string xclbin_path;
        std::string instructions_path;
        std::vector<uint32_t> instructions;
        std::shared_ptr<xrt::xclbin> xclbin;
        std::shared_ptr<xrt::hw_context> hw_context;
        std::unique_ptr<xrt::kernel> kernel;
        uint32_t group_instr = 0, group_weights = 0, group_activation = 0, group_out = 0;
        bool available = false;
    };
    q8_role q8_gate_up;   // M=9216, K=2560, row 2880, activation 3040
    q8_role q8_down;      // M=2560, K=9216, row 10368, activation 10944
    q8_role q4_g64_m9216; // Q4_K x Q8_G64, M=9216 single matrix (A8-16 v2)

    // Optional full-shape Q4_K x Q8_K K=2560 M=9216 fast path.
    // This is a secondary artifact belonging to the same
    // q4k_q8k_k2560 backend profile. The existing per-row kernel
    // remains the fallback for every other M.
    std::string q4_m9216_xclbin_path;
    std::string q4_m9216_instructions_path;
    std::vector<uint32_t> q4_m9216_instructions;

    std::shared_ptr<xrt::xclbin> q4_m9216_xclbin;
    std::shared_ptr<xrt::hw_context> q4_m9216_hw_context;
    std::unique_ptr<xrt::kernel> q4_m9216_kernel;

    std::unique_ptr<xrt::bo> q4_m9216_bo_instr;
    std::unique_ptr<xrt::bo> q4_m9216_bo_q4;
    std::unique_ptr<xrt::bo> q4_m9216_bo_q8;
    std::unique_ptr<xrt::bo> q4_m9216_bo_out;
    uint32_t q4_m9216_group_instr = 0, q4_m9216_group_q4 = 0;
    uint32_t q4_m9216_group_q8 = 0, q4_m9216_group_out = 0;

    void * q4_m9216_buf_instr = nullptr;
    void * q4_m9216_buf_q4 = nullptr;
    void * q4_m9216_buf_q8 = nullptr;
    float * q4_m9216_buf_out = nullptr;

    uint32_t q4_m9216_instruction_count = 0;
    bool q4_m9216_bos_initialized = false;
    bool q4_m9216_available = false;

    // The default Gate/Up path reuses M9216; explicit BF16 owns a dedicated image/context.
    ggml_xdna::gate_up_variant gate_up_selected_variant = ggml_xdna::gate_up_variant::fp32;
    std::string gate_up_bf16_xclbin_path;
    std::string gate_up_bf16_xclbin_sha256;
    std::shared_ptr<xrt::xclbin> gate_up_bf16_xclbin;
    std::shared_ptr<xrt::hw_context> gate_up_bf16_hw_context;
    std::unique_ptr<xrt::kernel> gate_up_bf16_kernel;
    std::unique_ptr<xrt::bo> gate_up_bo_instr, gate_up_bo_q8, gate_up_bo_out;
    std::vector<uint32_t> gate_up_instructions;
    void * gate_up_buf_q8 = nullptr;
    float * gate_up_buf_out = nullptr;
    uint32_t gate_up_group_instr = 0, gate_up_group_q4 = 0, gate_up_group_q8 = 0, gate_up_group_out = 0;
    bool gate_up_runtime_initialized = false;
    bool gate_up_runtime_attempted = false;
    struct gate_up_weight_entry { const void * up_rows = nullptr; std::unique_ptr<xrt::bo> bo; };
    std::unordered_map<const void *, gate_up_weight_entry> gate_up_weight_bos;
    size_t gate_up_weight_bo_bytes = 0;
    uint64_t gate_up_pairs_fused = 0;
    uint64_t gate_up_submissions = 0;
    bool exact_history_replay_failed = false;
    uint64_t replay_records_total = 0, replay_historical_records = 0, replay_target_records = 0;
    uint64_t replay_kernels_submitted = 0, replay_waits_completed = 0, replay_outputs_validated = 0;
    bool replay_prefix_probe_mode = false;
    uint64_t replay_prefix_planned = 0, replay_prefix_completed = 0, replay_prefix_outputs_validated = 0;
    uint64_t replay_probe_submitted = 0, replay_probe_wait_completed = 0, replay_probe_output_validated = 0;
    bool replay_post_recreate_control_mode = false;
    uint64_t replay_post_recreate_control_submitted = 0, replay_post_recreate_control_wait_completed = 0;
    uint64_t replay_post_recreate_control_output_validated = 0;
    bool replay_post_recreate_transition_mode = false;
    bool replay_post_recreate_same_shape_id7_mode = false;
    bool replay_post_recreate_context_recreate_id8_mode = false;
    bool replay_post_id8_context_recreate_only_mode = false;
    bool replay_post_recreate_no_readback_mode = false;
    bool replay_post_recreate_program_only_mode = false;
    uint64_t replay_program_only_stages = 0;
    uint64_t replay_transition_m4096_submitted = 0, replay_transition_m4096_wait_completed = 0, replay_transition_m4096_output_validated = 0;
    uint64_t replay_transition_id8_submitted = 0, replay_transition_id8_wait_completed = 0, replay_transition_id8_output_validated = 0;

    // persistent Q4_K weights: per-weight-tensor persistent Q4
    // transport BOs for the M=9216 path. Keyed by the q4 source tensor data
    // pointer, which is stable for the lifetime of an immutable weight tensor.
    // Each BO is created, filled and synced exactly once; every later token
    // reuses it with no repack and no full-weight host memcpy. The shared
    // q4_m9216_bo_q4 above remains the fallback whenever this path is
    // disabled, unavailable or over budget.
    struct q4_m9216_weight_bo_entry {
        std::unique_ptr<xrt::bo> bo;
        size_t mapped_bytes = 0;
    };

    std::unordered_map<const void *, q4_m9216_weight_bo_entry> q4_m9216_weight_bos;
    bool   q4_weight_bo_enabled = true;
    bool   q4_weight_bo_env_checked = false;
    size_t q4_weight_bo_bytes = 0;

    ggml_backend_xdna_batched_state q4_m1024;
    ggml_backend_xdna_batched_state q4_m2560;
    ggml_backend_xdna_batched_state q4_m4096;
    ggml_backend_xdna_batched_state q4_m8192;

    // Persistent Q4_K transport cache (experimental, off by default).
    // See GGML_XDNA_Q4K_TRANSPORT_CACHE. Owned by the backend/model-
    // context lifetime, matching q4_m9216_* and q4_m{1024,4096,8192} BOs.
    ggml_backend_xdna_q4_transport_cache q4_cache;
    ~ggml_backend_xdna_backend_context();
};
const char * ggml_backend_xdna_kernel_profile_name(ggml_backend_xdna_kernel_profile profile);
void ggml_backend_xdna_format_sha256(const unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE], char out[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1]);
void ggml_backend_xdna_sync_host_written_bo(xrt::bo & bo, const char * what);


