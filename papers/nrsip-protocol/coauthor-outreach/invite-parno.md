To: parno@cmu.edu
Cc: leighton@velariq.ai
Subject: Co-author invitation — NRSIP protocol paper (USENIX Security / IEEE S&P)

Dear Prof. Parno,

Your "OwlC: Compiling Security Protocols to Verified, Secure, High-Performance Libraries" (USENIX Security 2025, Distinguished Artifact Award) is exactly the verified-implementation methodology I want to anchor the security analysis of an inter-agent reasoning transport protocol around, and I'd value your name on the byline.

**The paper.** *NRSIP: A Hop-Chain Integrity Protocol for Inter-Agent Reasoning Transport.* It defines a protocol for routing reasoning queries between AI agents (or between an agent and an inference backend) with: (a) a hop-chain integrity field that prevents middle-hop forgery, (b) signed envelopes with TTL and replay protection, (c) tier-gated routing where envelope contents bind which downstream engines may legally execute the query. The paper covers both the formal Tamarin proofs and the verified implementation — and the implementation half is where OwlC's methodology applies cleanly.

**What I'm asking.** Co-author with **Methodology, Formal Analysis, Writing - Review & Editing** (CRediT). Concretely: review of §5 (the verified implementation), methodological guidance on how to express the NRSIP envelope-handling code in the OwlC style, and editorial pass on the security claims in §3-4. 12-18 hours over three weeks.

**Sabbatical context.** I know you're on Amazon Scholar sabbatical; CMU email still primary. Please flag if AWS deliverables interfere; I can also frame your contribution as a focused advisory role rather than full co-authorship.

**Process.** Open data + open code at submission. CRediT, claims-evidence registry (every numeric claim wired to a manifest-hashed file), per-author sign-off against a commit SHA. NDA addendum on acceptance. Authorship-only; no comp.

**Deadline.** Targeting USENIX Security 2027 winter deadline (early September 2026); plenty of time for a thorough verification round. Initial yes/no by 2026-05-01.

**Linked**: `papers/nrsip-protocol/paper.md`, `papers/nrsip-protocol/claims-evidence.yaml`. PDF on request.

Best regards,
Leighton Bingham
Atherion Group / VelarIQ Inc.
leighton@velariq.ai
