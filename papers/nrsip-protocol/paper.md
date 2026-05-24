<!--
NRS Paper Master Draft
======================
This file is the SOURCE OF TRUTH for the paper. The .tex file is generated.
Every empirical/comparative claim sentence MUST end with a `[claim:<id>]`
marker (e.g. `[claim:C1]`) matching an entry in claims-evidence.yaml.
Run verify_claims.py before submit.
-->

# NRSIP: A Verifiable Hop-Chain Transport for Reasoning Agents

**Status**: draft · **Target venue**: ieee · **Submission deadline**: TBD
**Lead author**: Leighton Bingham <leighton@velariq.ai> · **Authors**: see `coauthors.yaml`

## Abstract

<!-- 200 words max. Every numeric claim carries a [claim:<id>] marker (e.g. [claim:C1]). -->

We introduce ... [claim:C1]. Across 3 benchmarks we observe ... [claim:C2].

## 1. Introduction

### 1.1 Contributions

1. **{{Contribution 1}}** — ...
2. **{{Contribution 2}}** — ...
3. **{{Contribution 3}}** — ...

### 1.2 Scope and non-goals

This paper does **not** claim ... .

## 2. Background

<!-- Pull from .cursor/skills/nrs-architecture-guide deep-dives where relevant. -->

## 3. Method

### 3.1 Notation

### 3.2 Architecture

### 3.3 Algorithm

```pseudocode
function MODE_ROUTE(query, policy):
    # ...
    return mode
```

## 4. Experiments

### 4.1 Setup

- **Datasets**: ...
- **Baselines**: ...
- **Hardware**: ... (matches repro pack `<manifest_hash>`)
- **Seeds**: ...
- **Runs per cell**: ...

### 4.2 Main results

We observe a {{X}}% improvement on {{benchmark}} relative to {{baseline}} [claim:C1].

### 4.3 Ablations

## 5. Discussion

### 5.1 Limitations

### 5.2 Failure modes

## 6. Related Work

## 7. Conclusion

## Reproducibility statement

Code, data, and a one-shot reproduction script are released under
`papers/nrsip-protocol/`. Repro pack manifest: `<manifest_hash>`. Wall-clock cost
to reproduce headline numbers on the recorded hardware profile: {{HOURS}} h.

## Ethics statement

See `papers/nrsip-protocol/supplementary/dual-use-statement.md`.

## AI-assistance disclosure

<!-- Disclose LLM use beyond grammar/code-completion. LLMs are not authors. -->

## Acknowledgements

<!-- Non-authoring contributors, funders, compute providers. -->

## References

<!-- Generated from references.bib via bibtex/biblatex at LaTeX build time. -->

## Appendix A — Proofs

## Appendix B — Extended results

## Appendix C — Patent cross-reference

| Paper section | Patent / Application | Claim |
|---------------|---------------------|-------|
| 3.4 | US-XX/XXX,XXX | 7 |
