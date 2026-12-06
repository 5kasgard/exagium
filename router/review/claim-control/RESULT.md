# Q85 result (2026-12-04 22:40Z shift): the decider is not the bottleneck; the claims are

Rule: PLAN.md (written before the labels). Data: claims.json (250 claims, 74 runs since 2026-11-24), sample.json
(90 sampled + 6 planted controls, seed 85), labels.json (one blind Claude Haiku labeller). Grade: `python3 -I grade.py .`

- Controls: 6 of 6 right, so the labels are used.
- Labelled keep: 39 of 90 sampled claims (43%).
- Precision of decide_claims' p against the labels: t=0.5 0.774 (24/31, Wilson lower 0.60, recall 0.62);
  t=0.4 0.718 (28/39); t=0.3 0.698 (30/43, recall 0.77). **No threshold reaches 0.85: keep 0.5** (rule 1-2).
- Why claims fail (labeller's two parts): of 51 labelled drop, 46 are unfaithful (the claim says more than its quote:
  added scope, qualifier, name or conclusion) and 8 off-question (some both). In the no_claims runs: 22 of 29 sampled
  claims labelled drop, 20 of them unfaithful. Q85's hypothesis (the decider's instruction is miscalibrated and drops good
  claims) is not supported: lowering the bar adds mostly drop-labelled claims. The loss is upstream, in claim extraction:
  the script quote check confirms the quote exists, not that the claim stays inside it.
- Exploratory, not pre-registered (a lead for the follow-up, not a finding): the count of claim words (4+ letters) absent
  from the quote separates labelled faithful from unfaithful with AUC 0.79 on these 90 (<=2 extra words passes 15 of 44
  faithful and 2 of 46 unfaithful).

Limits: one labeller (borderline rows it named: n0 n3 n5 n14 n16 n31 n32 n34 n37 n85 n87 n88 n90 n94); 90 of 247 claims.
The second half of Q85 (K163/K174, run 47578717354, completed 2026-12-05T22:46Z): replaying `research_job.decide_claims` on the 90 sampled frozen claims across 54 unique runs with keep and drop controls appended.
- Probe results: 54 requests, drop_ok 54/54 (100%), keep_ok 46/54 (85.2%), 8 failed keep_ok, 0 errors.
- All 8 failed runs have n=1 real claim and keep-control `p_keep` in `[0.3264, 0.4694]`:
  - run `45304298974`: `[0.2166, 0.453, 0.0027]`
  - run `45388207354`: `[0.0522, 0.3264, 0.0021]`
  - run `45391899749`: `[0.0161, 0.4426, 0.0026]`
  - run `45393014414`: `[0.0823, 0.424, 0.0032]`
  - run `45522174049`: `[0.1786, 0.3821, 0.0018]`
  - run `45728699827`: `[0.0848, 0.4694, 0.0017]`
  - run `46085649455`: `[0.5512, 0.3364, 0.0017]`
  - run `46864288158`: `[0.0489, 0.4125, 0.0022]`
- Precision and recall on the 90 claims stayed at t=0.5 (precision 0.774, recall 0.615).
- Rule: adopt the controls only if they hold on every request; else record which failed. Verdict: **Do not adopt** — controls fail the keep check on 8 of 54 requests (all single-claim requests).

