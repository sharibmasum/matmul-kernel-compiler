#pragma once

#include <memory>

#include "compiler/runtime/executor.hpp"

namespace mkc::runtime {

// Probe for an available OpenCL GPU/device and construct an OpenClExecutor.
// Returns nullptr if OpenCL support was not compiled in (MKC_HAS_OPENCL) or no device is found.
std::unique_ptr<DeviceExecutor> create_opencl_executor();

}  // namespace mkc::runtime
