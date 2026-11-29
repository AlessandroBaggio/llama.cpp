#pragma once

#include <exception>
#include <string>
#include <system_error>


namespace ggml_xdna_ffn {
inline std::string xrt_core_candidate_path(const char * root) {
    return root && *root ? std::string(root) + "\\bin\\xrt_core.dll" : "<XILINX_XRT unset>";
}
// Keep device-open diagnostics testable without loading XRT or opening a device.
template <typename Open>
bool open_device_with_error(Open && open, std::string * error) {
    try {
        open();
        if (error) error->clear();
        return true;
    } catch (const std::system_error & e) {
        if (error) *error = std::string("xrt_device_open_failed phase=xrt::device(0): ") + e.what() +
            " code=" + std::to_string(e.code().value()) + " category=" + e.code().category().name();
    } catch (const std::exception & e) {
        if (error) *error = std::string("xrt_device_open_failed phase=xrt::device(0): ") + e.what();
    } catch (...) {
        if (error) *error = "xrt_device_open_failed phase=xrt::device(0): unknown_xrt_device_open_failure";
    }
    return false;
}
} // namespace ggml_xdna_ffn
