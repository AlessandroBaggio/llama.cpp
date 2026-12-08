// The working AOT dispatch, as a callable piece instead of a main().
//
// Extracted from b1_xrt_dispatch.cpp unchanged in behaviour, so that the backend adopts the
// code that already produces rel rmse 7,6e-07 rather than a rewrite of it. Header-only on
// purpose: one definition compiled into each binary, no new build target to keep in sync.
//
// The shape of the API follows what the backend needs and the runner did not:
//   weights are uploaded ONCE and stay resident   (45 MB re-sent per dispatch would erase the gain)
//   B and C are per-call and belong to the caller  (the backend's dst is dst[token*M + row])
//
// Not in this file, and deliberately: the (N == 512, shape) decision. That lives in
// b1_shapes.h and must be answered before open() is even reached, so refusal cannot drift.

#ifndef B1_DISPATCH_H
#define B1_DISPATCH_H

#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

#include "b1_shapes.h"
#include <string>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>

namespace b1 {

constexpr uint32_t k_opcode = 3;   // the IP starts with this and reads the BOs positionally

struct engine {
    xrt::device      device;
    xrt::hw_context  context;
    xrt::kernel      kernel;
    std::vector<char> insts;
    std::unique_ptr<xrt::bo> mid_bo_i;
    uint32_t mid_words = 0;
    bool mid_active = false;
    std::unique_ptr<xrt::bo> low_bo_i;
    uint32_t low_words = 0;
    bool low_active = false;
    uint32_t         words = 0;
    size_t           a_bytes = 0;
    std::unique_ptr<xrt::bo> bo_i;
    std::unique_ptr<xrt::bo> bo_a;
    // B and C are reused rather than reallocated per call: a fresh BO costs ~1.4 ms of the
    // dispatch on ffn_gate (16,135 against 14,679), paid in device time, not in allocation
    std::unique_ptr<xrt::bo> bo_b;
    std::unique_ptr<xrt::bo> bo_c;
    size_t           b_bytes = 0;
    size_t           c_bytes = 0;
    uint64_t         dispatched = 0;   // successful dispatches with output copied
};

inline std::vector<char> slurp(const char * path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    const auto n = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<char> v(n);
    if (!f.read(v.data(), static_cast<std::streamsize>(n))) throw std::runtime_error("short read");
    return v;
}

// Registers the xclbin and builds the kernel. Throws on a malformed artifact.
inline engine * open(const char * xclbin_path, const char * insts_path, const char * mid_path = nullptr, const char * low_path = nullptr) {
    // verify both files against the pinned fingerprints BEFORE XRT is asked to trust them: an
    // artifact that is wrong here either fails late (an incomplete command) or not at all (a
    // plausible command computing the wrong product), and the second is the one that looks like a pass
    bool paired_down = false;
    auto verify = [mid_path, low_path, &paired_down](const char * path, int64_t n, bool image = false) {
        // separate "unknown artifact" from "wrong bytes": with one file name per rung, the hash is
        // the only thing that tells the right artifact from a plausible one
        if (!b1_fingerprint_named(path)) {
            throw std::runtime_error(std::string("artifact not pinned in the manifest: ") + path);
        }
        const auto bytes = slurp(path);
        const auto hash = b1_fnv1a(bytes.data(), bytes.size());
        if (image && low_path) {
            // Select the stream family from the pinned image, not the stream size (which is identical).
            paired_down = b1_shared_fingerprint_matches(path, bytes.size(), hash, n, true, true);
        }
        if (mid_path ? !b1_shared_fingerprint_matches(path, bytes.size(), hash, n, low_path != nullptr, paired_down)
                     : !b1_fingerprint_matches(path, bytes.size(), hash)) {
            throw std::runtime_error(std::string("artifact fingerprint mismatch: ") + path +
                                     " is " + std::to_string(bytes.size()) + " B");
        }
        return bytes;
        };
    const auto xclbin_bytes = verify(xclbin_path, B1_N, true);

    auto e = std::make_unique<engine>();
    e->insts = verify(insts_path, B1_N);
    const auto mid_insts = mid_path ? verify(mid_path, B1_N_MID) : std::vector<char>{};
    const auto low_insts = low_path ? verify(low_path, B1_N_LOW) : std::vector<char>{};
    if (low_path && (!mid_path || low_insts.empty() || low_insts.size() % 4)) {
        throw std::runtime_error("invalid shared N=128 instruction stream");
    }
    if (mid_path && b1_name_matches("ffn_gate.xclbin", b1_basename(xclbin_path))) {
        // Both geometries are pinned, but their instruction streams are not interchangeable.
        const bool m64 = xclbin_bytes.size() == 72814;
        if ((e->insts.size() == 129040) != m64 || (mid_insts.size() == 81808) != m64) {
            throw std::runtime_error("mixed ffn_gate shared artifact geometries");
        }
    }
    if (mid_path && (mid_insts.empty() || mid_insts.size() % 4)) {
        throw std::runtime_error("invalid shared N=256 instruction size");
    }
    if (e->insts.size() % 4) {
        throw std::runtime_error("insts not word aligned");
    }
    e->words = static_cast<uint32_t>(e->insts.size() / 4);

    e->device = xrt::device(0);
    auto xclbin = std::make_shared<xrt::xclbin>(xclbin_bytes);
    const xrt::uuid id = e->device.register_xclbin(*xclbin);
    e->context = xrt::hw_context(e->device, id, xrt::hw_context::access_mode::exclusive);
    e->kernel  = xrt::kernel(e->context, "MLIR_AIE");   // the name the pre-flight dump showed

    // every BO takes its group from group_id() for its own argument, never from a constant:
    // all four return the same number on these artifacts, and that is an observation, not a contract
    e->bo_i = std::make_unique<xrt::bo>(e->device, e->insts.size(),
                                        xrt::bo::flags::cacheable, e->kernel.group_id(1));
    std::memcpy(e->bo_i->map<void *>(), e->insts.data(), e->insts.size());
    e->bo_i->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if (mid_path) {
        e->mid_bo_i = std::make_unique<xrt::bo>(e->device, mid_insts.size(),
                                              xrt::bo::flags::cacheable, e->kernel.group_id(1));
        std::memcpy(e->mid_bo_i->map<void *>(), mid_insts.data(), mid_insts.size());
        e->mid_bo_i->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        e->mid_words = static_cast<uint32_t>(mid_insts.size() / 4);
    }
    if (low_path) {
        e->low_bo_i = std::make_unique<xrt::bo>(e->device, low_insts.size(),
                                              xrt::bo::flags::cacheable, e->kernel.group_id(1));
        std::memcpy(e->low_bo_i->map<void *>(), low_insts.data(), low_insts.size());
        e->low_bo_i->sync(XCL_BO_SYNC_BO_TO_DEVICE);
        e->low_words = static_cast<uint32_t>(low_insts.size() / 4);
    }
    return e.release();
}


// uploads A once; repeated calls replace it
inline void upload_weights(engine * e, const void * a, size_t bytes) {
    if (e->bo_a && e->a_bytes == bytes) {
        std::memcpy(e->bo_a->map<void *>(), a, bytes);
    } else {
        e->bo_a = std::make_unique<xrt::bo>(e->device, bytes,
                                            xrt::bo::flags::host_only, e->kernel.group_id(3));
        e->a_bytes = bytes;
        std::memcpy(e->bo_a->map<void *>(), a, bytes);
    }
    e->bo_a->sync(XCL_BO_SYNC_BO_TO_DEVICE);
}

// allocates the A BO. The caller fills it -- dequantising rows straight into the mapped pointer,
// or copying a prepared tensor -- so this header does not need to know about quant types. The
// backend will get its BO from a per-tensor cache instead of calling this.
inline xrt::bo alloc_a(engine * e, size_t bytes) {
    return xrt::bo(e->device, bytes, xrt::bo::flags::host_only, e->kernel.group_id(3));
}

// one dispatch on an A BO the caller owns; returns the device time in ms.
// Launch, XRT state check, C copy and the counter increment all live HERE, in one place, so that
// no caller can dispatch without the counter seeing it. That was the point of moving the
// signature: a bench that called the kernel directly reported dispatched=0 while doing the work.
// transfer_times: the caller's own measurement of the two host/device copies, which the backend
// reports separately from the kernel time. Reinstated here after an accidental overwrite.
struct transfer_times {
    double input_ms = 0.0;    // B: memcpy into the BO plus its sync
    double output_ms = 0.0;   // C: sync back plus memcpy out
};

inline double run(engine * e, xrt::bo & a, const void * b, size_t b_bytes,
                  float * c, size_t c_bytes, transfer_times * times = nullptr) {
    if (!e->bo_b || e->b_bytes != b_bytes) {
        e->bo_b = std::make_unique<xrt::bo>(e->device, b_bytes,
                                            xrt::bo::flags::host_only, e->kernel.group_id(4));
        e->b_bytes = b_bytes;
    }
    if (!e->bo_c || e->c_bytes != c_bytes) {
        e->bo_c = std::make_unique<xrt::bo>(e->device, c_bytes,
                                            xrt::bo::flags::host_only, e->kernel.group_id(5));
        e->c_bytes = c_bytes;
    }

    const auto t_in0 = std::chrono::steady_clock::now();
    std::memcpy(e->bo_b->map<void *>(), b, b_bytes);
    e->bo_b->sync(XCL_BO_SYNC_BO_TO_DEVICE);
    if (times) {
        times->input_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_in0).count();
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto & instructions = e->low_active ? *e->low_bo_i : e->mid_active ? *e->mid_bo_i : *e->bo_i;
    const uint32_t words = e->low_active ? e->low_words : e->mid_active ? e->mid_words : e->words;
    auto handle = e->kernel(k_opcode, instructions, words, a, *e->bo_b, *e->bo_c);
    if (handle.wait() != ERT_CMD_STATE_COMPLETED) {
        throw std::runtime_error("B1 XRT dispatch did not complete successfully");
    }
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    const auto t_out0 = std::chrono::steady_clock::now();
    e->bo_c->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    std::memcpy(c, e->bo_c->map<float *>(), c_bytes);
    if (times) {
        times->output_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_out0).count();
    }
    ++e->dispatched;
    return ms;
}

// convenience for callers that use the engine's resident A, as the AOT driver does
inline double run(engine * e, const void * b, size_t b_bytes, float * c, size_t c_bytes) {
    return run(e, *e->bo_a, b, b_bytes, c, c_bytes);
}

inline void close(engine * e) {
    delete e;
}

} // namespace b1

#endif // B1_DISPATCH_H
