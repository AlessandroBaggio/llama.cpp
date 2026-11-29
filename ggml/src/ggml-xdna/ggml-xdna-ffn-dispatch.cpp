#include "ggml-xdna-ffn-dispatch.h"
#include "ggml-quants.h"
#include "ggml-xdna-sha256.h"
#include "ggml-xdna-q8-g64.h"


#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <atomic>
#include <mutex>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <new>
#include <cctype>

namespace ggml_xdna_ffn {
namespace {
constexpr int64_t k_input = 2560;
constexpr int64_t k_hidden = 9216;
constexpr int64_t k_rows_per_record = 16;
constexpr int64_t k_records_per_segment = 144;
constexpr size_t k_q4_row = 1520, k_q6_row = 2100, k_q8_row = 3040;   // Q8_G64: 10 x 304
constexpr size_t k_q4_down_row = 5472, k_q6_down_row = 7560;
constexpr size_t k_instruction_bytes = 347720, k_gateup_bytes = 39582720;
constexpr size_t k_down_bytes = 19353600, k_output_bytes = 10240;
// Q8_0 (blk.32): 288 records per segment of 8 rows, 2 children of 4 rows each.
// gateup = 2 x (288 x (2 x 11520 + 3040) + 3 x 288 x 2 x 11520) = 54,835,200,
// which is the layout rule that reproduces the pinned 39,582,720 for q4/q6.
constexpr size_t k_q8_gateup_bytes = 54835200, k_q8_down_bytes = 26542080;
constexpr char k_xclbin_sha256[] = "b10ed26b16c4c238dd2c48ad64745ac56de163c33410cfe80c96d074b144c5ff";
using clock_type = std::chrono::steady_clock;

bool fail(std::string * out, const char * reason) {
    if (out) *out = reason;
    return false;
}
bool valid_mode(mode selected) {
    return selected == mode::q4 || selected == mode::q6 || selected == mode::mix;
}


bool shape(const ggml_tensor * t, int64_t n0, int64_t n1, ggml_type type) {
    return t && t->type == type && t->ne[0] == n0 && t->ne[1] == n1 &&
        t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t) &&
        t->nb[0] == ggml_type_size(type) && t->nb[1] == ggml_row_size(type, n0) &&
        t->nb[2] == t->nb[1] * static_cast<size_t>(n1) && t->nb[3] == t->nb[2];
}

bool vector_f32(const ggml_tensor * t, int64_t n) {
    return shape(t, n, 1, GGML_TYPE_F32) && t->nb[0] == sizeof(float);
}


std::string sha256_hex(const void * data, size_t bytes) {
    unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
    ggml_xdna_sha256_hash(digest, static_cast<const unsigned char *>(data), bytes);
    static constexpr char hex[] = "0123456789abcdef";
    std::string result(64, '0');
    for (size_t i = 0; i < sizeof(digest); ++i) {
        result[2 * i] = hex[digest[i] >> 4];
        result[2 * i + 1] = hex[digest[i] & 15];
    }
    return result;
}

bool write_capture_payload(const std::filesystem::path & path, const void * data, size_t bytes,
                           std::string * digest) {
    if (data == nullptr || bytes == 0) return false;
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    if (!out || !out.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes))) return false;
    out.flush();
    if (!out.good()) return false;
    out.close();
    std::error_code ec;
    if (std::filesystem::file_size(path, ec) != bytes || ec) return false;
    *digest = sha256_hex(data, bytes);
    return true;
}

bool capture_identity(const graph_match & graph, int64_t * layer_index) {
    if (layer_index == nullptr || graph.output == nullptr || graph.gate == nullptr || graph.up == nullptr || graph.down == nullptr ||
        graph.input == nullptr || !valid_mode(graph.selected)) return false;
    const ggml_type gate_up_type = gate_up_mode(graph.selected) == mode::q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    const ggml_type down_type = down_mode(graph.selected) == mode::q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    if (graph.gate->type != gate_up_type || graph.up->type != gate_up_type || graph.down->type != down_type ||
        graph.output->type != GGML_TYPE_F32) return false;

    const char * name = ggml_get_name(graph.output);
    if (name == nullptr) return false;
    int64_t named_layer = -1;
    bool has_named_layer = false;
    const bool original_name = std::strncmp(name, "ffn_out-", 8) == 0 || std::strncmp(name, "ffn_atomic-", 11) == 0;
    if (original_name) {
        const char * digits = std::strchr(name, '-') + 1;
        if (*digits == '\0') return false;
        for (const char * p = digits; *p; ++p) if (*p < '0' || *p > '9') return false;
        char * end = nullptr;
        const long parsed = std::strtol(digits, &end, 10);
        if (end == digits || *end != '\0' || parsed < 0 || parsed > 32 || std::to_string(parsed) != digits) return false;
        named_layer = parsed; has_named_layer = true;
    }

    const bool original_graph = graph.output->op == GGML_OP_MUL_MAT && graph.output->src[0] == graph.down && original_name;
    const bool atomic_graph = graph.output->op == GGML_OP_CUSTOM &&
        graph.output->src[0] == graph.gate && graph.output->src[1] == graph.up &&
        graph.output->src[2] == graph.down && graph.output->src[3] == graph.input &&
        graph.output->src[4] == nullptr &&
        (original_name || std::strcmp(name, atomic_node_name(graph.selected)) == 0);
    if (!original_graph && !atomic_graph) return false;

    const char * gate_name = ggml_get_name(graph.gate);
    const char * up_name = ggml_get_name(graph.up);
    const char * down_name = ggml_get_name(graph.down);
    if (gate_name == nullptr || up_name == nullptr || down_name == nullptr) return false;
    auto layer_of = [](const char * tensor_name, const char * suffix, int64_t * layer) {
        if (tensor_name == nullptr || layer == nullptr || std::strncmp(tensor_name, "blk.", 4) != 0) return false;
        const char * digits = tensor_name + 4;
        char * end = nullptr;
        const long parsed = std::strtol(digits, &end, 10);
        if (end == digits || *end != '.' || parsed < 0 || parsed > 32 || std::to_string(parsed) != std::string(digits, static_cast<size_t>(end - digits))) return false;
        if (std::strcmp(end + 1, suffix) != 0) return false;
        *layer = parsed;
        return true;
    };
    int64_t gate_layer = -1, up_layer = -1, down_layer = -1;
    if (!layer_of(gate_name, "ffn_gate.weight", &gate_layer) ||
        !layer_of(up_name, "ffn_up.weight", &up_layer) ||
        !layer_of(down_name, "ffn_down.weight", &down_layer) ||
        gate_layer != up_layer || gate_layer != down_layer ||
        (has_named_layer && named_layer != gate_layer)) return false;

    *layer_index = gate_layer;
    return true;
}

bool capture_prepared(const graph_match & graph, invocation * packed, const uint8_t * q8,
                      size_t q8_bytes, std::string * error) {
    const char * root = std::getenv("GGML_XDNA_TASK377_CAPTURE_DIR");
    if (root == nullptr) return true;
    if (root[0] == '\0' || packed == nullptr || q8 == nullptr || q8_bytes != k_q8_row || graph.output == nullptr) {
        return fail(error, "TASK377_capture_configuration_or_input_invalid");
    }
    static std::atomic<uint64_t> sequence{0};
    const uint64_t id = sequence.fetch_add(1, std::memory_order_relaxed) + 1;
    if (id > 16) return fail(error, "TASK377_capture_submission_limit_exceeded");
    const char * node_name = ggml_get_name(graph.output);
    int64_t layer_index = -1;
    if (node_name == nullptr || node_name[0] == '\0') return fail(error, "TASK377_capture_node_name_missing");
    if (!capture_identity(graph, &layer_index)) return fail(error, "TASK377_capture_node_layer_association_invalid");
    std::ostringstream dirname;
    dirname << std::setw(2) << std::setfill('0') << id << '-' << node_name;
    const std::filesystem::path directory = std::filesystem::path(root) / dirname.str();
    std::error_code ec;
    std::filesystem::create_directories(root, ec);
    if (ec || !std::filesystem::create_directory(directory, ec) || ec)
        return fail(error, "TASK377_capture_directory_create_failed");
    packed->diagnostic_sequence = id;
    packed->diagnostic_directory = directory.string();
    packed->diagnostic_q8.assign(q8, q8 + q8_bytes);
    std::ofstream manifest(directory / "manifest.tsv", std::ios::binary | std::ios::out);
    if (!manifest) return fail(error, "TASK377_capture_manifest_create_failed");
    manifest << "schema\tTASK377_FFN_CAPTURE_V1\nsequence\t" << id << "\nnode\t" << node_name
             << "\nlayer_index\t" << layer_index << "\nmode\t" << mode_name(graph.selected) << '\n';
    const ggml_tensor * tensors[] = {graph.input, graph.gate, graph.up, graph.down, graph.output};
    const char * labels[] = {"input", "gate", "up", "down", "output"};
    for (size_t i = 0; i < 5; ++i) {
        const ggml_tensor * tensor = tensors[i];
        manifest << labels[i] << "_name\t" << ggml_get_name(tensor)
                 << "\n" << labels[i] << "_type\t" << ggml_type_name(tensor->type)
                 << "\n" << labels[i] << "_ne\t" << tensor->ne[0] << ',' << tensor->ne[1] << ',' << tensor->ne[2] << ',' << tensor->ne[3]
                 << "\n" << labels[i] << "_nb\t" << tensor->nb[0] << ',' << tensor->nb[1] << ',' << tensor->nb[2] << ',' << tensor->nb[3] << '\n';
    }
    std::string digest;
    const auto save = [&](const char * filename, const void * data, size_t bytes, const char * key) {
        if (!write_capture_payload(directory / filename, data, bytes, &digest)) return false;
        manifest << key << "_file\t" << filename << "\n" << key << "_bytes\t" << bytes
                 << "\n" << key << "_sha256\t" << digest << '\n';
        return true;
    };
    if (graph.input->type == GGML_TYPE_F32 &&
        !save("input-f32.bin", graph.input->data, ggml_nbytes(graph.input), "input_f32"))
        return fail(error, "TASK377_capture_input_f32_write_failed");
    if (!save("input-q8k.bin", q8, q8_bytes, "input_q8k") ||
        !save("gate-native.bin", graph.gate->data, ggml_nbytes(graph.gate), "gate_native") ||
        !save("up-native.bin", graph.up->data, ggml_nbytes(graph.up), "up_native") ||
        !save("down-native.bin", graph.down->data, ggml_nbytes(graph.down), "down_native") ||
        !save("gateup-packed.bin", packed->gateup.data(), packed->gateup.size(), "gateup_packed") ||
        !save("down-packed.bin", packed->down.data(), packed->down.size(), "down_packed"))
        return fail(error, "TASK377_capture_payload_write_failed");
    manifest.flush();
    if (!manifest.good()) return fail(error, "TASK377_capture_manifest_write_failed");
    return true;
}

bool capture_output(const invocation & packed, const float * output, size_t elements, std::string * error) {
    if (packed.diagnostic_sequence == 0) return true;
    std::string digest;
    const std::filesystem::path directory(packed.diagnostic_directory);
    if (!write_capture_payload(directory / "xdna-output.f32", output, elements * sizeof(float), &digest))
        return fail(error, "TASK377_capture_output_write_failed");
    std::ofstream manifest(directory / "manifest.tsv", std::ios::binary | std::ios::out | std::ios::app);
    if (!manifest) return fail(error, "TASK377_capture_manifest_append_failed");
    manifest << "xdna_output_file\txdna-output.f32\nxdna_output_bytes\t" << elements * sizeof(float)
             << "\nxdna_output_sha256\t" << digest << '\n';
    manifest.flush();
    return manifest.good() ? true : fail(error, "TASK377_capture_manifest_append_failed");
}


bool read_instructions(const char * path, mode selected, std::vector<uint8_t> * bytes) {
    if (!path || !*path) return false;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || f.tellg() != static_cast<std::streamoff>(k_instruction_bytes)) return false;
    bytes->resize(k_instruction_bytes);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(bytes->data()), static_cast<std::streamsize>(k_instruction_bytes))) return false;
    unsigned char digest[GGML_XDNA_SHA256_DIGEST_SIZE];
    ggml_xdna_sha256_hash(digest, bytes->data(), bytes->size());
    static constexpr char hex[] = "0123456789abcdef";
    char actual[65];
    for (size_t i = 0; i < sizeof(digest); ++i) { actual[2 * i] = hex[digest[i] >> 4]; actual[2 * i + 1] = hex[digest[i] & 15]; }
    actual[64] = 0;
    const char * expected = selected == mode::q4
        ? "0981064688994cda248343a0f3739bf5e59a8b54a023a43b1dc0bee06064da53"
        : selected == mode::q6
        ? "6d818381e9adc86fdf0d3a2c91d58d318d9834be1d7e235117bd38fe8cb1655c"
        : "55ff968b80d344e2faf9a6b332b6716dc9a3e76eb4f36e998acd6a1a83be0ce9";
    return std::strcmp(actual, expected) == 0;
}

void q4_row_to_transport(const uint8_t * src, uint8_t * dst, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b) {
        block_q4_K q4;
        std::memcpy(&q4, src + b * sizeof(block_q4_K), sizeof(q4));
        uint8_t * out = dst + b * 152;
        std::memcpy(out, &q4, sizeof(q4));
        const float d = ggml_fp16_to_fp32(q4.d), dmin = ggml_fp16_to_fp32(q4.dmin);
        std::memcpy(out + sizeof(q4), &d, sizeof(d));
        std::memcpy(out + sizeof(q4) + sizeof(d), &dmin, sizeof(dmin));
    }
}

bool pack_gateup(const ggml_tensor * gate, const ggml_tensor * up, const uint8_t * q8,
                 mode selected, std::vector<uint8_t> * out) {
    // Gap: the Q8_0 packer is not written yet. 288 records of 8 rows, 2 children of
    // 4 rows (11,520 B) and the activation on segment 0 only. Returning false keeps a
    // Q8_0 layer out of the dispatch instead of packing it with the Q4_K layout.
    if (selected == mode::q8) return false;
    const size_t row_bytes = selected == mode::q4 ? 1440 : k_q6_row;
    const size_t transport_row = selected == mode::q4 ? k_q4_row : k_q6_row;
    out->assign(k_gateup_bytes, 0);
    size_t dst = 0;
    for (const ggml_tensor * matrix : {gate, up}) {
        const auto * src = static_cast<const uint8_t *>(matrix->data);
        if (!src) return false;
        for (int64_t segment = 0; segment < 4; ++segment) {
            for (int64_t record = 0; record < k_records_per_segment; ++record) {
                const int64_t first_row = segment * k_records_per_segment * k_rows_per_record + record * k_rows_per_record;
                if (selected == mode::q4) {
                    for (int64_t r = 0; r < 8; ++r) q4_row_to_transport(src + static_cast<size_t>(first_row + r) * row_bytes, out->data() + dst + static_cast<size_t>(r) * transport_row, 10);
                    for (int64_t r = 0; r < 8; ++r) q4_row_to_transport(src + static_cast<size_t>(first_row + 8 + r) * row_bytes, out->data() + dst + 16800 + static_cast<size_t>(r) * transport_row, 10);
                    dst += 33600;
                } else {
                    for (int64_t r = 0; r < k_rows_per_record; ++r)
                        std::memcpy(out->data() + dst + static_cast<size_t>(r) * transport_row,
                                    src + static_cast<size_t>(first_row + r) * row_bytes, transport_row);
                    dst += 33600;
                }
                if (segment == 0) {
                    std::memcpy(out->data() + dst, q8, k_q8_row);
                    dst += k_q8_row;
                }
            }
        }
    }
    return dst == out->size();
}

bool pack_down(const ggml_tensor * tensor, mode selected, std::vector<uint8_t> * out) {
    if (selected == mode::q8) return false;   // same gap as pack_gateup
    const size_t native_row = selected == mode::q4 ? 5184 : k_q6_down_row;
    const size_t transport_row = selected == mode::q4 ? k_q4_down_row : k_q6_down_row;
    out->assign(k_down_bytes, 0);
    const auto * src = static_cast<const uint8_t *>(tensor->data);
    if (!src) return false;
    for (int64_t r = 0; r < k_input; ++r) {
        uint8_t * dst = out->data() + static_cast<size_t>(r) * k_q6_down_row;
        const uint8_t * in = src + static_cast<size_t>(r) * native_row;
        if (selected == mode::q4) {
            q4_row_to_transport(in, dst, 36);
            std::memset(dst + transport_row, 0, k_q6_down_row - transport_row);
        } else {
            std::memcpy(dst, in, transport_row);
        }
    }
    return true;
}

} // namespace

struct q4_weight_cache::impl {
    struct entry {
        std::string key, identity;
        std::vector<uint8_t> gate_native, up_native, down_native;
        std::vector<uint8_t> gateup, down;
        size_t charge = 0;
        uint64_t last_use = 0;
    };
    mutable std::mutex mutex;
    std::vector<entry> entries;
    uint64_t clock = 0;
    stats counts;
    impl() {
        const char * enabled = std::getenv("GGML_XDNA_FFN_Q4_WEIGHT_CACHE");
        counts.enabled = enabled != nullptr && std::strcmp(enabled, "1") == 0;
        counts.limit_bytes = 512ull * 1024 * 1024;
        if (const char * limit = std::getenv("GGML_XDNA_FFN_Q4_WEIGHT_CACHE_BYTES")) {
            char * end = nullptr;
            const unsigned long long parsed = std::strtoull(limit, &end, 10);
            if (end != limit && *end == '\0' && parsed <= 2ull * 1024 * 1024 * 1024)
                counts.limit_bytes = static_cast<size_t>(parsed);
            else
                counts.limit_bytes = 0;
        }
    }
};

q4_weight_cache::q4_weight_cache() : p_(new impl) {}
q4_weight_cache::~q4_weight_cache() = default;
q4_weight_cache::stats q4_weight_cache::snapshot() const {
    std::lock_guard<std::mutex> lock(p_->mutex);
    return p_->counts;
}
void q4_weight_cache::invalidate(const graph_match & graph) noexcept {
    if (!p_ || !p_->counts.enabled || graph.gate == nullptr || graph.up == nullptr || graph.down == nullptr) return;
    try {
        const char * gate = ggml_get_name(graph.gate), * up = ggml_get_name(graph.up), * down = ggml_get_name(graph.down);
        if (gate == nullptr || up == nullptr || down == nullptr) return;
        const std::string identity = std::string(gate) + "\n" + up + "\n" + down;
        std::lock_guard<std::mutex> lock(p_->mutex);
        for (auto it = p_->entries.begin(); it != p_->entries.end();) {
            if (it->identity == identity) {
                p_->counts.bytes -= it->charge;
                it = p_->entries.erase(it);
                ++p_->counts.invalidations;
            } else ++it;
        }
    } catch (...) {}
}

bool validate_capture_identity(const graph_match & graph, int64_t * layer_index) {
    return capture_identity(graph, layer_index);
}
bool verify_instruction_file(mode selected, const char * path) {
    std::vector<uint8_t> bytes;
    return valid_mode(selected) && read_instructions(path, selected, &bytes);
}

const char * task335_xclbin_sha256() noexcept { return k_xclbin_sha256; }


bool recognize(const ggml_cgraph * graph, graph_match * match, std::string * reason) {
    if (match) *match = {};
    if (!graph || !match) return fail(reason, "missing_graph_or_output");
    const int n = ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph));
    if (n != 5) return fail(reason, "graph_must_contain_exactly_five_compute_nodes");
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * down = ggml_graph_node(const_cast<ggml_cgraph *>(graph), i);
        if (!down || down->op != GGML_OP_MUL_MAT || !down->src[0] || !down->src[1]) continue;
        const ggml_tensor * down_w = down->src[0];
        const ggml_tensor * product = down->src[1];
        if (product->op != GGML_OP_MUL || !product->src[0] || !product->src[1]) continue;
        const ggml_tensor * silu = product->src[0]->op == GGML_OP_UNARY && ggml_get_unary_op(product->src[0]) == GGML_UNARY_OP_SILU ? product->src[0] : product->src[1];
        const ggml_tensor * up = silu == product->src[0] ? product->src[1] : product->src[0];
        if (!silu || (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) || !silu->src[0] || !up || up->op != GGML_OP_MUL_MAT) continue;
        const ggml_tensor * gate = silu->src[0];
        if (gate->op != GGML_OP_MUL_MAT || !gate->src[0] || !gate->src[1] || !up->src[0] || !up->src[1]) continue;
        const ggml_tensor * input = gate->src[1];
        if (up->src[1] != input || gate->src[2] || up->src[2] || down->src[2] ||
            product->src[2] || silu->src[1]) continue;
        if (gate->src[0]->type != up->src[0]->type) continue;
        mode selected{};
        if (!mode_from_types(gate->src[0]->type, down_w->type, &selected)) continue;
        const ggml_type gup = gate->src[0]->type;
        const ggml_type dn = down_w->type;
        const bool valid = shape(gate->src[0], k_input, k_hidden, gup) &&
            shape(up->src[0], k_input, k_hidden, gup) && shape(down_w, k_hidden, k_input, dn) &&
            vector_f32(input, k_input) && vector_f32(gate, k_hidden) && vector_f32(up, k_hidden) &&
            vector_f32(silu, k_hidden) && vector_f32(product, k_hidden) && vector_f32(down, k_input);
        if (!valid) return fail(reason, "ffn_tensor_type_shape_or_layout_mismatch");
        const ggml_tensor * expected[5] = {gate, up, silu, product, down};
        bool found[5] = {};
        for (int j = 0; j < n; ++j) {
            const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(graph), j);
            const auto it = std::find(std::begin(expected), std::end(expected), node);
            if (it == std::end(expected)) return fail(reason, "graph_contains_extra_operation_or_bias");
            const size_t index = static_cast<size_t>(it - std::begin(expected));
            if (found[index]) return fail(reason, "duplicate_ffn_operation_node");
            found[index] = true;
        }
        if (std::find(std::begin(found), std::end(found), false) != std::end(found))
            return fail(reason, "ffn_subgraph_node_missing_from_graph");
        if (match) *match = {gate->src[0], up->src[0], down_w, input, down,
                             selected};
        if (reason) reason->clear();
        return true;
    }
    return fail(reason, "no_exact_gate_up_silu_mul_down_subgraph");
}

bool pack_weights(const graph_match & graph, const std::vector<uint8_t> & instructions,
                  invocation * result, std::string * error, timings * elapsed,
                  q4_weight_cache * cache) {
    if (elapsed) *elapsed = {};
    // Two independent roles: gate/up and down may carry different quantisations.
    const ggml_type gate_up_type =
        gate_up_mode(graph.selected) == mode::q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    const ggml_type down_type =
        down_mode(graph.selected) == mode::q4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    if (!valid_mode(graph.selected) || !result || instructions.size() != k_instruction_bytes ||
        !shape(graph.gate, k_input, k_hidden, gate_up_type) || !shape(graph.up, k_input, k_hidden, gate_up_type) ||
        !shape(graph.down, k_hidden, k_input, down_type) || !vector_f32(graph.input, k_input) ||
        !graph.gate->data || !graph.up->data || !graph.down->data || !graph.input->data) {
        if (cache != nullptr) cache->invalidate(graph);
        return fail(error, "matched_tensor_or_instruction_contract_mismatch");
    }
    const auto start = clock_type::now();
    invocation packed;
    packed.selected = graph.selected;
    packed.instructions = instructions;
    // Q8_G64 quantises from F32 directly. A Q8_K input is rejected by the contract
    // above rather than dequantised and requantised, which would add a second
    // quantisation exactly where the format change removes error.
    std::vector<uint8_t> q8(k_q8_row);
    ggml_xdna::quantize_row_q8_g64(static_cast<const float *>(graph.input->data), q8.data(), k_input);
    const auto pack_uncached = [&]() {
        return pack_gateup(graph.gate, graph.up, q8.data(), gate_up_mode(graph.selected), &packed.gateup) &&
            pack_down(graph.down, down_mode(graph.selected), &packed.down);
    };

    if (graph.selected != mode::q4 && cache != nullptr) cache->invalidate(graph);
    if (graph.selected == mode::q4 && cache != nullptr && cache->p_->counts.enabled) {
        {
            std::lock_guard<std::mutex> lock(cache->p_->mutex);
            cache->p_->counts.h2d_requested += k_instruction_bytes + k_gateup_bytes + k_down_bytes + k_output_bytes;
        }
        try {
            auto & state = *cache->p_;
            std::lock_guard<std::mutex> lock(state.mutex);
            auto tensor_identity = [](const ggml_tensor * tensor) {
                const char * name = ggml_get_name(tensor);
                return name == nullptr ? std::string() : std::string(name);
            };
            const std::string identity = tensor_identity(graph.gate) + "\n" + tensor_identity(graph.up) + "\n" + tensor_identity(graph.down);
            std::ostringstream key_stream;
            key_stream << "Q4K-transport-v1|" << identity;
            const ggml_tensor * tensors[] = {graph.gate, graph.up, graph.down};
            for (const ggml_tensor * tensor : tensors) {
                key_stream << '|' << tensor->type;
                for (int i = 0; i < GGML_MAX_DIMS; ++i) key_stream << ',' << tensor->ne[i] << ',' << tensor->nb[i];
            }
            const std::string key = key_stream.str();
            const size_t native_sizes[] = {ggml_nbytes(graph.gate), ggml_nbytes(graph.up), ggml_nbytes(graph.down)};
            const void * native_data[] = {graph.gate->data, graph.up->data, graph.down->data};
            auto exact_snapshot = [&](const q4_weight_cache::impl::entry & entry) {
                const std::vector<uint8_t> * snapshots[] = {&entry.gate_native, &entry.up_native, &entry.down_native};
                for (size_t i = 0; i < 3; ++i)
                    if (snapshots[i]->size() != native_sizes[i] || std::memcmp(snapshots[i]->data(), native_data[i], native_sizes[i]) != 0) return false;
                return true;
            };
            for (auto it = state.entries.begin(); it != state.entries.end();) {
                if (it->identity == identity && it->key != key) {
                    state.counts.bytes -= it->charge;
                    it = state.entries.erase(it);
                    ++state.counts.invalidations;
                } else ++it;
            }
            size_t offset = 0;
            auto found = std::find_if(state.entries.begin(), state.entries.end(), [&](const auto & entry) { return entry.key == key; });
            if (found != state.entries.end() && exact_snapshot(*found)) {
                packed.gateup = found->gateup;
                packed.down = found->down;
                offset = 0;
                for (int matrix = 0; matrix < 2; ++matrix) {
                    for (int segment = 0; segment < 4; ++segment) {
                        for (int record = 0; record < k_records_per_segment; ++record) {
                            offset += 33600;
                            if (segment == 0) {
                                std::memcpy(packed.gateup.data() + offset, q8.data(), q8.size());
                                offset += q8.size();
                            }
                        }
                    }
                }
                found->last_use = ++state.clock;
                ++state.counts.hits;
                state.counts.static_bytes_reused += packed.gateup.size() + packed.down.size() -
                    static_cast<uint64_t>(2 * k_records_per_segment * k_q8_row);
            } else {
                if (found != state.entries.end()) {
                    state.counts.bytes -= found->charge;
                    state.entries.erase(found);
                    ++state.counts.invalidations;
                }
                ++state.counts.misses;
                state.counts.native_bytes_packed += native_sizes[0] + native_sizes[1] + native_sizes[2];
                if (!pack_uncached()) return fail(error, "tensor_data_missing_or_packer_extent_mismatch");
#if defined(GGML_XDNA_FFN_TEST_ALLOC_FAILURE)
                if (std::getenv("GGML_XDNA_FFN_TEST_FAIL_CACHE_ALLOC") != nullptr)
                    throw std::bad_alloc();
#endif
                q4_weight_cache::impl::entry entry;
                entry.key = key;
                entry.identity = identity;
                entry.gate_native.assign(static_cast<const uint8_t *>(native_data[0]), static_cast<const uint8_t *>(native_data[0]) + native_sizes[0]);
                entry.up_native.assign(static_cast<const uint8_t *>(native_data[1]), static_cast<const uint8_t *>(native_data[1]) + native_sizes[1]);
                entry.down_native.assign(static_cast<const uint8_t *>(native_data[2]), static_cast<const uint8_t *>(native_data[2]) + native_sizes[2]);
                entry.gateup = packed.gateup;
                entry.down = packed.down;
                offset = 0;
                for (int matrix = 0; matrix < 2; ++matrix) {
                    for (int segment = 0; segment < 4; ++segment) {
                        for (int record = 0; record < k_records_per_segment; ++record) {
                            offset += 33600;
                            if (segment == 0) {
                                std::memset(entry.gateup.data() + offset, 0, k_q8_row);
                                offset += k_q8_row;
                            }
                        }
                    }
                }
                entry.charge = entry.gate_native.capacity() + entry.up_native.capacity() + entry.down_native.capacity() +
                    entry.gateup.capacity() + entry.down.capacity() + entry.key.capacity() + entry.identity.capacity() + sizeof(entry);
                if (entry.charge <= state.counts.limit_bytes) {
                    while (state.counts.bytes + entry.charge > state.counts.limit_bytes && !state.entries.empty()) {
                        const auto victim = std::min_element(state.entries.begin(), state.entries.end(),
                            [](const auto & a, const auto & b) { return a.last_use < b.last_use; });
                        state.counts.bytes -= victim->charge;
                        state.entries.erase(victim);
                        ++state.counts.evictions;
                    }
                    entry.last_use = ++state.clock;
                    state.entries.push_back(std::move(entry));
                    state.counts.bytes += state.entries.back().charge;
                    state.counts.peak_bytes = std::max(state.counts.peak_bytes, state.counts.bytes);
                } else {
                    ++state.counts.fallbacks;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(cache->p_->mutex);
            ++cache->p_->counts.fallbacks;
            if (packed.gateup.size() != k_gateup_bytes || packed.down.size() != k_down_bytes)
                if (!pack_uncached()) return fail(error, "tensor_data_missing_or_packer_extent_mismatch");
        }
    } else if (!pack_uncached()) {
        return fail(error, "tensor_data_missing_or_packer_extent_mismatch");
    }
    if (!capture_prepared(graph, &packed, q8.data(), q8.size(), error)) return false;
    if (elapsed) elapsed->packing_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - start).count());
    *result = std::move(packed);
    if (error) error->clear();
    return true;
}

bool pack(const graph_match & graph, const char * q4_instructions, const char * q6_instructions,
          invocation * result, std::string * error, timings * elapsed, q4_weight_cache * cache,
          const char * mix_instructions) {
    if (elapsed) *elapsed = {};
    const char * path = graph.selected == mode::q4 ? q4_instructions
                      : graph.selected == mode::q6 ? q6_instructions
                      : mix_instructions;
    // Fail closed: a mixed dispatch must not silently borrow another mode's stream.
    if (path == nullptr || *path == '\0') return fail(error, "mixed_mode_instruction_stream_not_configured");
    std::vector<uint8_t> instructions;
    if (!read_instructions(path, graph.selected, &instructions)) return fail(error, "frozen_instruction_file_invalid_or_sha256_mismatch");
    return pack_weights(graph, instructions, result, error, elapsed, cache);
}
bool execute_graph(const ggml_cgraph * graph, const char * q4_instructions, const char * q6_instructions,
                   const char * xclbin_path, runtime & xrt, float * output, size_t output_elements,
                   timings * elapsed, std::string * error, const char * mix_instructions) {
    if (elapsed) *elapsed = {};
    graph_match match;
    std::string local;
    if (!recognize(graph, &match, &local)) return fail(error, local.c_str());
    invocation input;
    timings packed_timing;
    if (!pack(match, q4_instructions, q6_instructions, &input, &local, &packed_timing))
        return fail(error, local.c_str());
    if (elapsed) *elapsed = packed_timing;
    return execute(xrt, xclbin_path, input, output, output_elements, elapsed, error);
}


bool execute(runtime & xrt, const char * xclbin_path, const invocation & input,
             float * output, size_t output_elements, timings * elapsed, std::string * error) {
    const uint64_t packing_ns = elapsed ? elapsed->packing_ns : 0;
    if (elapsed) { *elapsed = {}; elapsed->packing_ns = packing_ns; }
    if (!valid_mode(input.selected) || !xclbin_path || !*xclbin_path || !output || output_elements != 2560 ||
        input.instructions.size() != k_instruction_bytes || input.gateup.size() != k_gateup_bytes || input.down.size() != k_down_bytes)
        return fail(error, "invocation_or_output_extent_mismatch");
    const auto begin = clock_type::now();
    bool opened = false;
    auto close = [&]() noexcept { if (opened) { xrt.close(); opened = false; } };
    auto timed = [&](uint64_t * ns, auto && fn) {
        const auto t = clock_type::now();
        const bool ok = fn();
        if (ns) *ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - t).count());
        return ok;
    };
    std::string local;
    try {
        opened = true;
        if (!xrt.open(xclbin_path, k_xclbin_sha256, &local)) { close(); return fail(error, local.c_str()); }
        if (!xrt.allocate(input.instructions.size(), input.gateup.size(), input.down.size(), k_output_bytes, &local) ||
            !timed(elapsed ? &elapsed->upload_sync_ns : nullptr, [&] { return xrt.upload(input, &local); }) ||
            !timed(elapsed ? &elapsed->submit_wait_ns : nullptr, [&] { return xrt.submit_and_wait(&local); }) ||
            !timed(elapsed ? &elapsed->download_sync_ns : nullptr, [&] { return xrt.download(output, output_elements, &local); })) {
            close(); return fail(error, local.empty() ? "runtime_phase_failed" : local.c_str());
        }
        close();
    } catch (...) {
        close();
        return fail(error, "runtime_exception");
    }
    if (elapsed) elapsed->total_ns = packing_ns + static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(clock_type::now() - begin).count());
    if (!capture_output(input, output, output_elements, error)) return false;
    if (error) error->clear();
    return true;
}
} // namespace ggml_xdna_ffn
