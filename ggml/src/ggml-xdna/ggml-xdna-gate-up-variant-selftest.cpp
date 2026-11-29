#include "ggml-xdna-q4-profile.h"

#include <xrt/experimental/xrt_xclbin.h>

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static std::vector<char> read_file(const char * path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return {};
    const std::streamoff size = file.tellg();
    if (size <= 0) return {};
    std::vector<char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(size))) return {};
    return bytes;
}

static bool same_gate_up_abi(const xrt::xclbin::kernel & lhs, const xrt::xclbin::kernel & rhs) {
    if (lhs.get_name() != rhs.get_name() || lhs.get_num_args() != rhs.get_num_args()) return false;
    const auto left_args = lhs.get_args();
    const auto right_args = rhs.get_args();
    if (left_args.size() != right_args.size()) return false;
    for (size_t i = 0; i < left_args.size(); ++i) {
        const auto & left = left_args[i];
        const auto & right = right_args[i];
        if (left.get_index() != right.get_index() || left.get_name() != right.get_name() ||
            left.get_size() != right.get_size() || left.get_offset() != right.get_offset() ||
            left.get_host_type() != right.get_host_type() || left.get_port() != right.get_port()) return false;
        auto left_mems = left.get_mems();
        auto right_mems = right.get_mems();
        std::vector<int32_t> left_ids, right_ids;
        for (const auto & mem : left_mems) left_ids.push_back(mem.get_index());
        for (const auto & mem : right_mems) right_ids.push_back(mem.get_index());
        std::sort(left_ids.begin(), left_ids.end());
        std::sort(right_ids.begin(), right_ids.end());
        if (left_ids != right_ids) return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;

    ggml_xdna::gate_up_variant variant{};
    const char * error = nullptr;
    if (!ggml_xdna::resolve_gate_up_variant(nullptr, nullptr,
            ggml_xdna::q4_artifact_profile::prefetch_r2_gate_up, &variant, &error) ||
        variant != ggml_xdna::gate_up_variant::fp32) return 1;
    if (!ggml_xdna::resolve_gate_up_variant("bf16", argv[1],
            ggml_xdna::q4_artifact_profile::prefetch_r2_gate_up, &variant, &error) ||
        variant != ggml_xdna::gate_up_variant::bf16) return 1;
    if (ggml_xdna::resolve_gate_up_variant("bf16", nullptr,
            ggml_xdna::q4_artifact_profile::prefetch_r2_gate_up, &variant, &error) || error == nullptr) return 1;
    if (ggml_xdna::resolve_gate_up_variant("bf16", argv[1],
            ggml_xdna::q4_artifact_profile::canonical, &variant, &error) || error == nullptr) return 1;
    if (ggml_xdna::resolve_gate_up_variant("unknown", argv[1],
            ggml_xdna::q4_artifact_profile::prefetch_r2_gate_up, &variant, &error) || error == nullptr) return 1;

    std::vector<char> bf16_bytes;
    if (!ggml_xdna::read_verified_bf16_gate_up_xclbin(argv[1], &bf16_bytes, &error) ||
        bf16_bytes.size() != ggml_xdna::BF16_GATE_UP_XCLBIN_BYTES) return 1;
    const auto verified_bf16_bytes = bf16_bytes;
    if (ggml_xdna::read_verified_bf16_gate_up_xclbin(argv[2], &bf16_bytes, &error) || error == nullptr) return 1;
    if (ggml_xdna::read_verified_bf16_gate_up_xclbin("missing-bf16-gate-up.xclbin", &bf16_bytes, &error) || error == nullptr) return 1;

    try {
        const auto fp32_bytes = read_file(argv[2]);
        if (fp32_bytes.empty()) return 1;
        const xrt::xclbin bf16(verified_bf16_bytes);
        const xrt::xclbin fp32(fp32_bytes);
        const auto bf16_kernels = bf16.get_kernels();
        const auto fp32_kernels = fp32.get_kernels();
        const auto find_kernel = [](const std::vector<xrt::xclbin::kernel> & kernels) {
            return std::find_if(kernels.begin(), kernels.end(), [](const xrt::xclbin::kernel & kernel) {
                return kernel.get_name().rfind("MLIR_AIE", 0) == 0;
            });
        };
        const auto bf16_kernel = find_kernel(bf16_kernels);
        const auto fp32_kernel = find_kernel(fp32_kernels);
        if (bf16_kernel == bf16_kernels.end() || fp32_kernel == fp32_kernels.end() ||
            !same_gate_up_abi(*bf16_kernel, *fp32_kernel)) return 1;
        std::printf("XDNA_GATE_UP_ABI_SELFTEST=PASS args=%zu\n", bf16_kernel->get_num_args());
    } catch (...) {
        return 1;
    }

    std::puts("XDNA_GATE_UP_VARIANT_SELFTEST=PASS");
    return 0;
}
