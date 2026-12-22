# Epistemic Routing — Can Frozen LLMs Gate *Use* of Knowledge Without Erasing It?

> **Status: Open Hypothesis / Pre-Registration.**
> No GPU runs, training, or empirical claims have been made yet. Kept on a dedicated branch separate from completed empirical reports on `main`.

## Core Question

Most hallucination and false-premise mitigations either **edit weights** (risking collateral damage to recall) or **filter outputs** (too late — downstream reasoning steps have already been poisoned).

**Epistemic Routing** asks a sharper mechanistic question:

> Inside a **frozen** language model, are **familiarity**, **factual status** (supported / false / uncertain), and **world scope** (factual vs. fictional / hypothetical) linearly separable enough to drive a **reversible, context-conditioned activation gate** — suppressing reliance on false premises during multi-step inference while leaving direct recall and fictional reasoning intact?

Candidate intervention (linear encoder `E`, bias-free linear decoder `D`, identity when `g = 1`):

```text
h_new = h + D((g - 1) * E(h))
```

Never suppress a feature solely because it correlates with falsehood.

## Falsifiable Hypotheses & Kill-Gates

| ID | Hypothesis | Required Control | Kill-Gate (Reject if…) |
| --- | --- | --- | --- |
| **H1** | Residual-stream / attention / MLP activations separate *familiarity* from *factual status* and *world scope* on **held-out entities**. | Entity-disjoint & template-disjoint splits; surface-cue / confidence baseline probe. | Probe fails to beat surface/confidence controls on disjoint entities & relations. |
| **H2** | Causal activation interventions reduce **false-premise propagation** in indirect/multi-hop inference without hurting direct recall. | Norm-matched random-direction steering + orthogonal control directions across a layer sweep. | Indirect error reduction matches random-direction noise, or direct recall drops significantly. |
| **H3** | A **context-conditioned** gate (`g = g(context)`) preserves **fictional / hypothetical reasoning** better than unconditional suppression. | Unconditional static suppression baseline vs. prompt-only instruction baseline. | Static suppression matches or beats conditional gating on fictional-scope tasks. |
| **H4** | Learned routing directions generalize across **relations and paraphrases** rather than memorizing prompt wording. | Held-out relation families and adversarial paraphrases. | Effect collapses under relation/paraphrase shift. |

## Minimal Execution Protocol

1. **Pin exact baselines:** `Qwen3.5-2B` (exact revision/tokenizer pinned) + `Gemma-2-2B` cross-family control.
2. **Matched benchmark & contamination audit:** construct disjoint factual / false-premise / uncertain / fictional-scope tuples with separate splits for **direct recall**, **indirect inference**, **fictional reasoning**, **general capability**, and **latency**.
3. **Probe & layer sweep:** capture residual-stream and attention/MLP activations; fit simple linear probes first (no sparse autoencoder until linear signal passes **H1**).
4. **Causal patching & norm-matched steering:** test **H2** and **H4** before building any router.
5. **Conditional gate prototype:** only if **H1–H2** pass; test `h_new = h + D((g - 1) * E(h))` against **H3** and report negative results openly.

## Tooling & Related Context

- Companion private design repo: [ASarych/Epistemic-Routing](https://github.com/ASarych/Epistemic-Routing)
- External-memory counterpart (non-model-specific, `Lemmalog` + provenance): `ASarych/LLMemory`
- Candidate intervention libraries: [`pyvene`](https://github.com/stanfordnlp/pyvene), [`steering-vectors`](https://github.com/steering-vectors/steering-vectors), [`EasyEdit`](https://github.com/zjunlp/EasyEdit)

## Why This Branch Is Worth Testing — and Its Main Risk

- **Why interesting:** It targets a genuinely distinct mechanism (*epistemic eligibility* vs. *knowledge erasure*), is cheap to falsify on 2B models, and even a clean negative result maps where linear truth/scope representations break down.
- **Main trap to guard against:** Linear probes routinely latch onto surface style, probability mass, or entity frequency instead of genuine truth or world scope — hence the strict entity-disjoint, random-direction, and fictional-scope controls above.
