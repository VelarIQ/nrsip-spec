# Co-author candidates — P05 `nrsip-protocol` (security)

**Paper**: *NRSIP: A Hop-Chain Integrity Protocol for Inter-Agent Reasoning Transport*
**Target**: IEEE S&P / USENIX Security / NDSS
**Curated**: 2026-04-20. Reverify each email on the candidate's homepage on the day you send.

> Security venues are conservative. Aim for 1 senior crypto-protocol formalist + 1 distributed-systems veteran + 1 PhD with Tamarin or applied-crypto chops.

---

## North America

### NA-1 · Bryan Parno — Carnegie Mellon University *(senior, Tier 1)*
- **Email**: parno@cmu.edu
- **Homepage**: https://www.andrew.cmu.edu/user/bparno/
- **Why him**: "OwlC: Compiling Security Protocols to Verified, Secure, High-Performance Libraries" (USENIX Security 2025, Distinguished Artifact Award) — exact verified-implementation methodology NRSIP needs to prove that envelope-signing and replay-protection code meets formal spec. Veritas verifies end-to-end distributed-system security.
- **Proposed CRediT**: Methodology, Formal Analysis, Writing - Review & Editing
- **Risk**: On Amazon Scholar sabbatical (March 2025); CMU still primary; AWS deliverables may compete.
- **Invite**: [invite-parno.md](invite-parno.md)

### NA-2 · Michael K. Reiter — Duke University *(senior, Tier 1)*
- **Email**: michael.reiter@duke.edu
- **Homepage**: https://reitermk.github.io/
- **Why him**: Seminal Byzantine fault-tolerant distributed systems work (BFT-SMaRt, Secure Ring Protocols); applied cryptography for networked systems — direct fit for NRSIP's hop-chain integrity and tier-gating threat model. ACM + IEEE Fellow.
- **Proposed CRediT**: Conceptualization, Formal Analysis, Writing - Review & Editing
- **Risk**: Joined Duke 2021 — still building research group; generally receptive.

### NA-3 · Dawn Song — UC Berkeley *(senior, Tier 1)*
- **Email**: dawnsong@cs.berkeley.edu
- **Homepage**: https://people.eecs.berkeley.edu/~dawnsong/
- **Why her**: NSF Center for Trustworthy ML; co-Director, Berkeley Center for Responsible Decentralized Intelligence — directly addresses NRSIP's threat model of replay attacks and hop-chain forgery in inter-agent reasoning. Most-cited scholar in computer security.
- **Proposed CRediT**: Conceptualization, Writing - Review & Editing, Supervision
- **Risk**: MacArthur Fellow; many commitments. Agentic-AI security is a 2025-26 focal theme. High volume — contact via lab manager.

---

## Europe

### EU-1 · Cas Cremers — CISPA Helmholtz Center (Germany) *(senior, Tier 1)*
- **Email**: cremers@cispa.de
- **Homepage**: https://people.cispa.io/cas.cremers/
- **Why him**: "A Formal Security Analysis of the Signal Messaging Protocol" (J. Cryptology 2020); TLS 1.3 formal analysis (IEEE S&P 2016) — direct proof template for NRSIP's hop-chain integrity and replay-protection. Tamarin prover is the most suitable existing tool for machine-verifying NRSIP's signed-envelope scheme. 2026 IACR Levchin Prize winner.
- **Proposed CRediT**: Conceptualization, Formal Analysis, Methodology, Writing - Review & Editing
- **Invite**: [invite-cremers.md](invite-cremers.md)

### EU-2 · Eyal Ronen — Tel Aviv University (Israel) *(mid, Tier 1)*
- **Email**: eyalronen@tauex.tau.ac.il
- **Homepage**: http://eyalro.net/
- **Why him**: "TokenWeaver: Privacy-Preserving and Post-Compromise Secure Attestation" (IEEE S&P 2024, with Cremers) — closest existing work to NRSIP's tier-gating and signed-envelope attestation model. IoT/embedded protocol-security background gives real-world deployment context.
- **Proposed CRediT**: Methodology, Formal Analysis, Writing - Review & Editing
- **Note**: Prior coauthorship with Cremers gives natural intro path.

### EU-3 · Aurora Naska — CISPA / Saarland (PhD) *(junior, Tier 1)*
- **Email**: aurora.naska@cispa.de
- **Homepage**: https://auroranaska.github.io/
- **Why her**: "Formal Analysis of Session-Handling in Secure Messaging" (USENIX Security 2023) — Tamarin model for Signal's Sesame layer, structurally analogous to NRSIP's hop-chain integrity challenge. Fastest path to machine-verified NRSIP proofs.
- **Risk**: Cremers' student; treat the two CISPA candidates as a team, transparently.

---

## GCC

### GCC-1 · Roberto Di Pietro — KAUST (Saudi Arabia) *(senior, Tier 1)*
- **Email**: roberto.dipietro@kaust.edu.sa
- **Homepage**: https://r-pietro.kaust.edu.sa/
- **Why him**: IEEE Fellow + ACM Distinguished Scientist; "Auth-AIS" (IEEE TDSC 2022); "PAST-AI: Physical-Layer Authentication of Satellite Transmitters via Deep Learning" (IEEE TIFS 2023) — direct precedents for hop-chain integrity and crypto-authentication design in NRSIP. Jean-Claude Laprie Award.
- **Proposed CRediT**: Conceptualization, Methodology, Formal Analysis, Writing - Review & Editing
- **Invite**: [invite-dipietro.md](invite-dipietro.md)

### GCC-2 · Issa Khalil — QCRI / HBKU (Qatar) *(senior, Tier 1)*
- **Email**: ikhalil@hbku.edu.qa
- **Homepage**: https://cs.qcri.org/
- **Why him**: 2025 "StructTransform: A Scalable Attack Surface for Safety-Aligned LLMs"; QCRI-CORE-000015 "AI Model Safety and Security" project — directly addresses adversarial corruption of LLM transport integrity, the precise threat class NRSIP defends against.
- **Proposed CRediT**: Conceptualization, Methodology, Writing - Review & Editing
- **Risk**: Research Director with large team and 12+ US patents; competing industry priorities. HBKU Research Excellence Award winner.

### GCC-3 · Nils Lukas — MBZUAI (UAE) *(junior, Tier 1)*
- **Email**: nils.lukas@mbzuai.ac.ae
- **Homepage**: https://mbzuai.ac.ae/study/faculty/nils-lukas/
- **Why him**: "Analyzing Leakage of Personally Identifiable Information in Language Models" (IEEE S&P 2023); "PTW: Pivotal Tuning Watermarking" (USENIX Security 2023) — verifiable integrity and replay-attack resistance for AI systems = exact NRSIP threat model.
- **Risk**: Low. Junior faculty actively building publication record; high response probability.

---

## APAC

### APAC-1 · Yang Liu — NTU Singapore *(senior, Tier 1)*
- **Email**: yangliu@ntu.edu.sg
- **Homepage**: https://personal.ntu.edu.sg/yangliu/
- **Why him**: Decade-long NTU AI security/trustworthiness program (DeepMutation, DeepHunter, DeepStellar; 10k+ citations); Cluster Director for Cybersecurity at NTU ERI — ideal co-author for formal security model and attack-surface analysis sections.
- **Proposed CRediT**: Conceptualization, Formal Analysis, Writing - Review & Editing
- **Risk**: Full prof + Univ. Leadership Forum Chair; formal MoU may be expected. Best via NTU institutional channels.
- **Invite**: [invite-yangliu.md](invite-yangliu.md)

### APAC-2 · Hwajeong Seo — Hansung University (Korea) *(mid, Tier 1)*
- **Email**: hwajeong@hansung.ac.kr
- **Homepage**: https://hansung.ac.kr/hansung/6329/subview.do
- **Why him**: ePrint 2025 CA-MCPQ — post-quantum extension of Model Context Protocol with mandatory hop-level KEM-derived session keys, authenticated sequencing, replay-attack prevention. Closest public-domain precursor to NRSIP's hop-chain integrity / signature / TTL requirements.
- **Risk**: Smaller institution; tight focus on PQ crypto. Frame around AI-agent-protocol angle.

---

## Recommended first-wave invites (one per region)

- **NA**: Bryan Parno (CMU; verified-implementation methodology = exactly what NRSIP needs)
- **EU**: Cas Cremers (CISPA; Tamarin tooling; gold-standard protocol-formalisation expertise)
- **GCC**: Roberto Di Pietro (KAUST; IEEE Fellow; AIS/PAST-AI authentication line)
- **APAC**: Yang Liu (NTU; cybersecurity cluster director; trustworthy ML systems gravitas)

Reserve list:
- NA-2 Michael Reiter (BFT distributed systems)
- EU-3 Aurora Naska (junior co-author; offer with Cremers package)
- GCC-3 Nils Lukas (MBZUAI; junior; high response likelihood)
- APAC-2 Hwajeong Seo (CA-MCPQ; post-quantum framing)
