# NRSIP: A Verifiable Hop-Chain Transport for Reasoning Agents

- **Slug**: `nrsip-protocol`
- **Target venue**: `ieee` (2026)
- **Deadline**: TBD
- **Lead / corresponding author**: Leighton Bingham <leighton@velariq.ai>
- **Status**: `draft`
- **Initialized**: 2026-04-20

## Phase tracker

- [ ] Phase 0: Scope agreed, co-authors confirmed, NDAs signed
- [ ] Phase 1: Outline + claim registry drafted
- [ ] Phase 2: Methods + experiments locked, repro packs built
- [ ] Phase 3: First full draft (paper.md)
- [ ] Phase 4: Internal peer review pass complete
- [ ] Phase 5: Patent/IP/ethics gate passed
- [ ] Phase 6: Co-author sign-off (every name in coauthors.yaml)
- [ ] Phase 7: Venue-specific LaTeX build clean
- [ ] Phase 8: claims-evidence.yaml verified
- [ ] Phase 9: Submission package assembled (anonymized if double-blind)
- [ ] Phase 10: Submitted

## Files of record

- `paper.md` — master draft (source of truth)
- `paper.tex` — LaTeX render (regenerate from paper.md)
- `references.bib`
- `coauthors.yaml` — author registry + CRediT roles
- `claims-evidence.yaml` — claim ↔ evidence registry
- `contributions-log.md` — append-only

## Skill commands

```
python .cursor/skills/scientific-paper-authoring/scripts/add_coauthor.py \
  --paper papers/nrsip-protocol --name "Dr. Jane Doe" --email jane@uni.edu \
  --orcid 0000-0000-0000-0000 --affiliation "MIT CSAIL" \
  --credit "Methodology,Writing - Review & Editing"

python .cursor/skills/scientific-paper-authoring/scripts/verify_claims.py \
  --paper papers/nrsip-protocol
```
