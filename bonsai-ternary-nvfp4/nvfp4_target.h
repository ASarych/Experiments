// SPDX-License-Identifier: MIT
#pragma once
// The block-scaled E2M1 MMA needs the architecture/family-specific target,
// not plain compute_120. Reject generic device passes instead of embedding
// a device function that traps (or silently does no work).
#if defined(__CUDA_ARCH__)
#if !(((__CUDA_ARCH__ == 1200) || (__CUDA_ARCH__ == 1210)) && \
      ((defined(__CUDA_ARCH_SPECIFIC__) && \
        ((__CUDA_ARCH_SPECIFIC__ == 1200) || (__CUDA_ARCH_SPECIFIC__ == 1210))) || \
       (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
        ((__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200) || (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1210))) || \
       defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)))
#error "NVFP4 MMA requires compute_120a/f or compute_121a/f device code; use explicit -gencode"
#endif
#endif
