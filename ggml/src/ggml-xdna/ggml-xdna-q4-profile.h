#pragma once

#include <cstring>
#include "ggml-xdna-sha256.h"
#include <cstdio>
#include <cstddef>
#include <fstream>
#include <string>
#include <vector>


namespace ggml_xdna {

enum class q4_artifact_profile { canonical, prefetch_r2, prefetch_r2_gate_up };

struct q4_profile_artifacts {
    const char * name;
    const char * xclbin_sha256;
    const char * instruction_sha256[5]; // M=1024, 4096, 8192, 9216, Gate/Up M=9216
};

inline const q4_profile_artifacts * q4_artifacts(q4_artifact_profile profile) {
    static constexpr q4_profile_artifacts canonical = {
        "canonical",
        "9a743ff724463aa68d2dd62911c73eeeccad414788097ba90fd0bbff3b682d27",
        {"b9504aa178b3412d7adbdb4cdc641892acae90940095a5a6b1357021209a65b8",
         "9b89a2a63ee7c0c26273a6d25ac6511582769734b48bb9486b56281e1dd78c03",
         "e093f613fcb230dd12e0674a308d42dde248307e106dbcbc4ff20ba470ceb480",
         "d8e42a47f2b9e063a77edb513bd15ccc992204bd6e3cf28a519a821f97feee97",
         nullptr}
    };
    static constexpr q4_profile_artifacts prefetch_r2 = {
        "prefetch_r2",
        "c1865938f56ea6cf537cd983d38d32070466a319166d3cb66a3f3faa79857b8f",
        {"3420f1d0f84c8ab5ef648da43d1808a7f183cb7a0c793ccdc97b052bfc91adef",
         "9b9a258c15c18f7e84f344501b136f5e1f049f23726a349d29b11ff7f2bc88e7",
         "2acb5b2681947fdf029aa33089ff6323b457410748a68d6702d9eb272bf64563",
         "ed5eb57b3b0ed8823c1d64890c50de91a4f0f99a9a797e18a9454fc40b78cf44",
         nullptr}
    };
    static constexpr q4_profile_artifacts prefetch_r2_gate_up = {
        "prefetch_r2_gate_up",
        "6c8d80d654a981afeea2457d0974086c92b423c1b58a612dc506b62af3f15766",
        {"3420f1d0f84c8ab5ef648da43d1808a7f183cb7a0c793ccdc97b052bfc91adef",
         "9b9a258c15c18f7e84f344501b136f5e1f049f23726a349d29b11ff7f2bc88e7",
         "2acb5b2681947fdf029aa33089ff6323b457410748a68d6702d9eb272bf64563",
         "ed5eb57b3b0ed8823c1d64890c50de91a4f0f99a9a797e18a9454fc40b78cf44",
         "0eb1a652b48c4951a30804e975a0788081402b965db828a874969bbfd159705c"}
    };
    switch (profile) {
        case q4_artifact_profile::canonical: return &canonical;
        case q4_artifact_profile::prefetch_r2: return &prefetch_r2;
        case q4_artifact_profile::prefetch_r2_gate_up: return &prefetch_r2_gate_up;
    }
    return nullptr;
}

inline bool parse_q4_artifact_profile(const char * value, q4_artifact_profile * result) {
    if (result == nullptr) return false;
    if (value == nullptr || std::strcmp(value, "canonical") == 0) {
        *result = q4_artifact_profile::canonical;
        return true;
    }
    if (std::strcmp(value, "prefetch_r2") == 0) {
        *result = q4_artifact_profile::prefetch_r2;
        return true;
    }
    if (std::strcmp(value, "prefetch_r2_gate_up") == 0) {
        *result = q4_artifact_profile::prefetch_r2_gate_up;
        return true;
    }
    return false;
}

inline bool q4_profiles_compatible(q4_artifact_profile active, q4_artifact_profile requested) {
    return active == requested;
}

enum class gate_up_variant { fp32, bf16 };

inline constexpr char BF16_GATE_UP_XCLBIN_SHA256[] = "8d0113d76c3f43979dfc19c45f84858c1e86e5c8223aa2ef73fb5c4ef33a6e93";
inline constexpr size_t BF16_GATE_UP_XCLBIN_BYTES = 31848;

inline const char * gate_up_variant_name(gate_up_variant variant) {
    return variant == gate_up_variant::bf16 ? "bf16" : "fp32";
}

inline bool parse_gate_up_variant(const char * value, gate_up_variant * result) {
    if (result == nullptr) return false;
    if (value == nullptr || value[0] == '\0' || std::strcmp(value, "fp32") == 0) {
        *result = gate_up_variant::fp32;
        return true;
    }
    if (std::strcmp(value, "bf16") == 0) {
        *result = gate_up_variant::bf16;
        return true;
    }
    return false;
}

inline bool resolve_gate_up_variant(
        const char * value, const char * bf16_xclbin_path,
        q4_artifact_profile profile, gate_up_variant * result, const char ** error) {
    if (error != nullptr) *error = nullptr;
    if (!parse_gate_up_variant(value, result)) {
        if (error != nullptr) *error = "GGML_XDNA_GATE_UP_VARIANT must be fp32 or bf16";
        return false;
    }
    if (*result == gate_up_variant::bf16 && profile != q4_artifact_profile::prefetch_r2_gate_up) {
        if (error != nullptr) *error = "BF16 Gate/Up requires GGML_XDNA_Q4_PROFILE=prefetch_r2_gate_up";
        return false;
    }
    if (*result == gate_up_variant::bf16 && (bf16_xclbin_path == nullptr || bf16_xclbin_path[0] == '\0')) {
        if (error != nullptr) *error = "GGML_XDNA_GATE_UP_BF16_XCLBIN is required for explicit BF16 selection";
        return false;
    }
    return true;
}

inline bool read_verified_bf16_gate_up_xclbin(
        const std::string & path, std::vector<char> * bytes, const char ** error) {
    if (error != nullptr) *error = nullptr;
    if (bytes == nullptr) {
        if (error != nullptr) *error = "BF16 XCLBIN output buffer is missing";
        return false;
    }
    bytes->clear();
    if (path.empty()) {
        if (error != nullptr) *error = "BF16 XCLBIN path is missing";
        return false;
    }
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        if (error != nullptr) *error = "BF16 XCLBIN is missing or unreadable";
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size != static_cast<std::streamoff>(BF16_GATE_UP_XCLBIN_BYTES)) {
        if (error != nullptr) *error = "BF16 XCLBIN size mismatch";
        return false;
    }
    std::vector<char> loaded(static_cast<size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(loaded.data(), static_cast<std::streamsize>(size))) {
        if (error != nullptr) *error = "BF16 XCLBIN read failed";
        return false;
    }
    unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
    char actual[GGML_XDNA_SHA256_DIGEST_SIZE * 2 + 1];
    ggml_xdna_sha256_hash(digest, reinterpret_cast<const unsigned char *>(loaded.data()), loaded.size());
    for (size_t i = 0; i < GGML_XDNA_SHA256_DIGEST_SIZE; ++i) {
        std::snprintf(actual + 2 * i, 3, "%02x", digest[i]);
    }
    if (std::strcmp(actual, BF16_GATE_UP_XCLBIN_SHA256) != 0) {
        if (error != nullptr) *error = "BF16 XCLBIN SHA-256 mismatch";
        return false;
    }
    bytes->swap(loaded);
    return true;
}

} // namespace ggml_xdna
