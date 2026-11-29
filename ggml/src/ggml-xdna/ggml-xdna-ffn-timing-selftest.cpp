#include "ggml-xdna-ffn-timing.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <cstdlib>
static void env(const char * v) { _putenv_s("GGML_XDNA_FFN_TIMING", v ? v : ""); }
#else
static void env(const char * v) { if(v) setenv("GGML_XDNA_FFN_TIMING", v, 1); else unsetenv("GGML_XDNA_FFN_TIMING"); }
#endif
int main() {
    using namespace ggml_xdna_ffn;
    int calls = 0;
    std::vector<unsigned char> payload{1,2,3,4}, before = payload;
    env(nullptr);
    if (timing_probe_enabled()) return 1;
    timing_probe_phase(1, "mock", payload.size(), [&] { ++calls; });
    if (calls != 1 || payload != before) return 2;
    env("1");
    if (!timing_probe_enabled()) return 3;
    const auto line = timing_probe_line(7, "sync_h2d", 12, 64, "ok");
    if (line != "XDNA_TIMING dispatch=7 phase=sync_h2d duration_ns=12 bytes=64 status=ok") return 4;
    if (timing_probe_line(7, "wait", 0, 0, "timeout") != "XDNA_TIMING dispatch=7 phase=wait duration_ns=0 bytes=0 status=timeout") return 7;
    timing_probe_phase(7, "mock", payload.size(), [&] { ++calls; });
    if (calls != 2 || payload != before) return 5;
    bool caught = false;
    try { timing_probe_phase(7, "mock_throw", 0, [] { throw std::runtime_error("mock"); }); }
    catch (const std::runtime_error &) { caught = true; }
    env(nullptr);
    if (!caught || calls != 2) return 6;
    std::puts("XDNA_TIMING_SELFTEST=PASS xrt_calls=0 payload_unchanged=1");
    return 0;
}
