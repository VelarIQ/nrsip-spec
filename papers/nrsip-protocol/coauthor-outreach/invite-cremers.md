To: cremers@cispa.de
Cc: leighton@velariq.ai
Subject: Co-author invitation — NRSIP protocol paper (USENIX Security / IEEE S&P)

Dear Prof. Cremers,

Congratulations on the 2026 IACR Levchin Prize. I'm writing because your Signal formal-analysis line and Tamarin are the natural foundation for the security analysis of a new protocol I'm submitting, and I'd value your name on the byline.

**The paper.** *NRSIP: A Hop-Chain Integrity Protocol for Inter-Agent Reasoning Transport.* It defines a protocol for routing reasoning queries between AI agents with: (a) a hop-chain integrity field preventing middle-hop forgery, (b) signed envelopes with TTL and replay protection, (c) tier-gated routing where envelope contents bind which downstream engines may legally execute the query. The proof obligations are: hop-chain integrity (analogous to your Signal session-handling work), replay-resistance, and tier-respecting forwarding. All three would be modelled in Tamarin.

**What I'm asking.** Senior co-author with **Conceptualization, Formal Analysis, Methodology, Writing - Review & Editing** (CRediT). Concretely: oversight of the Tamarin model construction (which Aurora Naska's session-handling work is structurally close to — see below); review of §3-4 (the protocol spec and threat model); editorial pass on §5 (the formal proofs). 15-20 hours over three weeks.

**Aurora Naska as junior co-author.** I'd like to invite Aurora as a junior co-author on this paper given the structural fit between her USENIX Security 2023 session-handling Tamarin model and our hop-chain integrity proof obligation. With your blessing I'd send her a separate invite through CISPA channels; or if you'd prefer to introduce her yourself, I'll defer to that.

**Process.** Open data + open code at submission; the NRS reference implementation itself remains proprietary, but every reviewable artefact (protocol spec, Tamarin model, test vectors) is open. CRediT, claims-evidence registry (every numeric claim wired to a manifest-hashed file), per-author sign-off against a commit SHA. NDA addendum on acceptance. Authorship-only; no comp.

**Deadline.** Targeting USENIX Security 2027 winter deadline (early September 2026). Initial yes/no by 2026-05-01.

**Linked**: `papers/nrsip-protocol/paper.md`, `papers/nrsip-protocol/claims-evidence.yaml`. PDF on request.

Best regards,
Leighton Bingham
Atherion Group / VelarIQ Inc.
leighton@velariq.ai
