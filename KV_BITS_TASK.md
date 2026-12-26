# Bonsai: KVBits mixed-precision codec
Status: PROPOSED — research specification, not implementation.
Reference: https://github.com/hashgrid-labs/kvbits

## Goal
Train a separate cross-layer KV codec for frozen Bonsai 2.5 weights, retaining the current intended K Q8_0 / V Q4_0 precision policy while reducing latent dimensionality. Verify exact model revision, architecture, active cache flags and baseline before training.

## Variants
1. Upstream-style shared INT4 latent.
2. Separate cross-layer K and V latents, Q8_0 and Q4_0 respectively.
3. Shared latent with learned mixed Q8_0/Q4_0 block allocation under a fixed byte budget.
4. BF16 latent control.
Train with quantization-aware simulation of actual block scales, rounding and packing. Freeze original model. Compare structural compression factors 2, 4, 8, 12, 18 where feasible; 18x is a hypothesis, not a Bonsai result.

## Runtime correctness
Audit upstream codec and causal availability of latents across layers: no future-layer or future-token leakage, no hidden full-cache retention. Define prefill and incremental decode separately. Handle RoPE and GQA explicitly; validate projected attention against explicit reconstructed KV. Keep recurrent states unchanged in first experiment. Preserve HTRC and elastic cache; test dense reference before sparse integration. Implement actual packed CUDA kernels after correctness gate; optional NVFP4 as separate follow-up.

## Evaluation
Compare against native BF16 and actual Q8_0/Q4_0 baseline with identical model, prompts, sampling and hardware. Measure attention error, logit KL, perplexity, long-context retrieval and task accuracy, prefill and decode throughput, peak VRAM, actual cache bytes including scales, residual tokens, codec weights and workspace. Test 8K/32K/128K/256K where supported, single and batch. Report training cost and quality/compression Pareto frontier. Proposed initial gate: at least 2x cache reduction versus current quantized baseline, <=1% relative perplexity degradation and <=1 percentage point retrieval loss; report uncertainty and failures. No production replacement without validation. RTX 5070 Ti 16GB target. No GPU run authorized by this specification.

## Deliverables
Reproducible training and evaluation configs, codec checkpoint, reference implementation, packed runtime kernels, tests, benchmark logs, exact commits and model hashes. Document causal design and actual memory accounting. First milestone: upstream audit and baseline verification.
