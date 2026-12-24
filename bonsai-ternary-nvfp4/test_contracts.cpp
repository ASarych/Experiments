// SPDX-License-Identifier: MIT
// All checks are compile-time; no CUDA toolkit, GPU or test executable required.
#include "contracts.h"
#include <cstdint>
using namespace ptq_contract;
constexpr uint32_t lut[256] = {
#include "trit_lut.inc"
};
constexpr bool check_lut() {
    // Independent closed-form decoder (no repeated multiplication of the
    // residue). Check exact contents of the table used by the CUDA module.
    constexpr unsigned pow3[] = {1,3,9,27,81};
    for (unsigned b=0;b<256;++b)
        for (unsigned t=0;t<5;++t)
            if (((lut[b]>>(2*t))&3u) != ((((b*pow3[t])&255u)*3u)>>8))
                return false;
    // Canonical byte for five zero weights: all digits must decode as one.
    return lut[128] == 0x155u;
}
static_assert(check_lut(), "compile-time LUT differs from reference");
static_assert(finite_positive(1.f));
static_assert(finite_positive(std::numeric_limits<float>::max()));
static_assert(finite_positive(std::numeric_limits<float>::denorm_min()));
static_assert(!finite_positive(-1.f));
static_assert(!finite_positive(0.f) && !finite_positive(-0.f));
static_assert(!finite_positive(std::numeric_limits<float>::infinity()));
static_assert(!finite_positive(-std::numeric_limits<float>::infinity()));
static_assert(!finite_positive(std::numeric_limits<float>::quiet_NaN()));
static_assert(matrix(1,1,128,128,8));
static_assert(matrix(17,9,256,128,8));
static_assert(!matrix(0,1,128,128,8));
static_assert(!matrix(1,-1,128,128,8));
static_assert(!matrix(1,1,127,128,8));
static_assert(matrix(1,524280,64,64,8));
static_assert(!matrix(1,524281,64,64,8));
static_assert(matrix(1,65535,128,128,1));
static_assert(!matrix(1,65536,128,128,1));
static_assert(tiles(std::numeric_limits<int>::max(),4)==536870912u);
static_assert(tiles(std::numeric_limits<int>::max(),16)==134217728u);
static_assert(quant(16,1) && quant(16,134217727));
static_assert(!quant(16,134217728) && !quant(15,1) && !quant(16,0));
static_assert(block_index(65536,32768,0)==2147483648ull);
static_assert(block_index(65536,32768,32767)==2147516415ull);
static_assert(sm120_family_device(12,0) && sm120_family_device(12,1));
static_assert(!sm120_family_device(8,9) && !sm120_family_device(10,0));
static_assert(!sm120_family_device(12,2) && !sm120_family_device(13,0));
