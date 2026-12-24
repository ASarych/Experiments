// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <limits>

// Shared host-side launch checks. CUDA buffer lengths and aliasing remain
// caller-owned: an asynchronous raw-pointer interface cannot infer them.
namespace ptq_contract {
constexpr bool finite_positive(float scale) noexcept {
    return scale > 0.f && scale <= std::numeric_limits<float>::max();
}
constexpr unsigned tiles(int count, unsigned width) noexcept {
    return unsigned(count) / width + (unsigned(count) % width != 0);
}
constexpr bool matrix(int m, int n, int k, int k_multiple, unsigned n_tile) noexcept {
    return m > 0 && n > 0 && k > 0 && k % k_multiple == 0 &&
           tiles(n, n_tile) <= 65535u;
}
constexpr bool quant(int k, int n) noexcept {
    return k > 0 && k % 16 == 0 && n > 0 &&
        std::size_t(k) * std::size_t(n) <= std::size_t(std::numeric_limits<int>::max());
}
constexpr bool sm120_family_device(int major, int minor) noexcept {
    return major == 12 && (minor == 0 || minor == 1);
}
// The fused kernel's original signed row*nb expression overflowed before
// conversion to a pointer offset. Convert before multiplying.
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::size_t block_index(int row, int nb, int kb) noexcept {
    return std::size_t(row)*std::size_t(nb)+std::size_t(kb);
}
static_assert(sizeof(std::size_t) >= 8, "64-bit indices required");
}
