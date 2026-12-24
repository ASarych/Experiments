// SPDX-License-Identifier: MIT
#pragma once
#include <cuda_runtime.h>
#include "contracts.h"
#include "nvfp4_target.h"

static inline cudaError_t check_nvfp4_device() {
    int device = 0, major = 0, minor = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
    if (e != cudaSuccess) return e;
    e = cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
    if (e != cudaSuccess) return e;
    return ptq_contract::sm120_family_device(major, minor) ?
        cudaSuccess : cudaErrorNotSupported;
}
