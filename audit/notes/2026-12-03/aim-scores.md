<!-- recorded_by: Claude Opus 5.5 / scheduled shift 2026-12-04 08:40Z · kind: rule fixed before scoring + one gate applied by judgement -->
# P42 aim scores: step 1 (rule fixed before any scoring) and gate G1

## Rule, fixed 2026-12-04 before any kind is scored
Hypotheses (none privileged): H-broad (a library across many kinds), H-narrow (formal / SAT / C kernels, outside review
2026-12-03), H-fusion (closed-loop control, surrogates, noisy streams), and kinds not yet seeded. All pass the same steps.

Gates, pass/fail, cheapest first; a kind that fails one goes to watch (backlog.py wake: new outside evidence of a checker or split):
- **G1 evaluability**: per-item score from an exact checker or a verifier, no model judge and no reference-similarity
  or preference metric. Applied below (Claude judgement by checker type; controls: the 7 kinds with cards in tasks/ must
  pass, and they do: label accuracy for adult/drift/optdigits/text, verifiers for minif2f/minif2f_lean/sat).
- **G2 free compute** (by script once a card or a named dataset exists): a baseline trains and infers inside one 60-min
  free job (2-core runner; tests.yml/gate.yml timeout), checker <= 1 CPU-second per item, measured on 100 items.
- **G3 contamination**: a split that is procedurally generated, sealed in the ledger before use, or dated after the
  newest model used in the plan.

Score for kinds that pass all three = expected measured results per free-compute hour:
  E = h x p / (c_card + c_plan), where h = 1 if a research card names a published best-known result on the kind with
  its source and a verifiable gap (below the checker's ceiling, or a cost/size frontier), 0.5 if no card settles it,
  0 if the card shows none; p = (results beating the bar + 1) / (plans + 2) from runner/results and the ledger
  (Laplace prior for kinds never tried); c_card = median hours from first to last commit of the existing tasks/ cards
  (script, git log), c_plan = median runner-job hours of the kind's plans (default: the median over all plans).
Grow: the top 3 by E get a card or a next plan. Prune: 5 plans with no result beating the bar -> watch. Re-score monthly.
How the hypotheses are read off the ranking: none is adopted by argument; whichever kinds hold the top 3 are worked.

## G1 applied (68 kinds: 60 seeds from store/seeds.json + 8 named in P42): 45 pass, 23 fail
| kind | G1 | checker type |
|---|---|---|
| hf:text-classification | pass | label |
| hf:token-classification | pass | label per token |
| hf:table-question-answering | pass | exact answer |
| hf:question-answering | pass | exact match / span F1 |
| hf:zero-shot-classification | pass | label |
| hf:translation | fail | reference similarity (BLEU/chrF) |
| hf:summarization | fail | reference similarity (ROUGE) |
| hf:feature-extraction | fail | a component, no task of its own |
| hf:text-generation | fail | open-ended; verifier-scored code/math variants are scored as their own kinds |
| hf:fill-mask | pass | exact token |
| hf:sentence-similarity | pass | correlation with gold scores |
| hf:text-to-speech | fail | preference (MOS) |
| hf:text-to-audio | fail | preference / reference similarity |
| hf:automatic-speech-recognition | pass | WER against a transcript |
| hf:audio-to-audio | fail | reference similarity unless a denoising SI-SNR task is named |
| hf:audio-classification | pass | label |
| hf:audio-text-to-text | fail | open-ended |
| hf:voice-activity-detection | pass | frame labels |
| hf:depth-estimation | pass | numeric error against ground truth |
| hf:image-classification | pass | label |
| hf:object-detection | pass | IoU-matched boxes (mAP) |
| hf:image-segmentation | pass | IoU |
| hf:text-to-image | fail | FID/CLIP/preference |
| hf:image-to-text | fail | reference similarity (CIDEr) |
| hf:image-to-image | fail | reference similarity / preference |
| hf:image-to-video | fail | preference |
| hf:unconditional-image-generation | fail | FID |
| hf:video-classification | pass | label |
| hf:reinforcement-learning | pass | return in a deterministic simulator |
| hf:robotics | pass | return in a simulator only |
| hf:tabular-classification | pass | label |
| hf:tabular-regression | pass | numeric error |
| hf:text-ranking | pass | nDCG against labels |
| hf:time-series-forecasting | pass | numeric error |
| hf:text-to-video | fail | preference |
| hf:image-text-to-text | fail | open-ended (VQA scored as its own kind) |
| hf:image-text-to-image | fail | preference |
| hf:image-text-to-video | fail | preference |
| hf:visual-question-answering | pass | exact match to answer set |
| hf:document-question-answering | pass | ANLS against answers |
| hf:zero-shot-image-classification | pass | label |
| hf:graph-ml | pass | label / numeric |
| hf:mask-generation | pass | IoU |
| hf:zero-shot-object-detection | pass | IoU-matched boxes |
| hf:text-to-3d | fail | preference |
| hf:image-to-3d | fail | reference similarity |
| hf:image-feature-extraction | fail | a component, no task of its own |
| hf:video-text-to-text | fail | open-ended |
| hf:keypoint-detection | pass | numeric (OKS/PCK) |
| hf:visual-document-retrieval | pass | recall against labels |
| hf:any-to-any | fail | open-ended |
| hf:video-to-video | fail | preference |
| openml:1 | pass | supervised classification: label |
| openml:2 | pass | supervised regression: numeric error |
| openml:3 | pass | learning curve: label/numeric |
| openml:4 | pass | data-stream classification: label |
| openml:5 | pass | clustering: against labels |
| openml:6 | pass | ML challenge: hidden-label score |
| openml:7 | pass | survival analysis: C-index |
| openml:8 | pass | subgroup discovery: quality measure |
| extra:metamath | pass | verifier (tasks/minif2f) |
| extra:lean | pass | verifier (tasks/minif2f_lean) |
| extra:sat | pass | verifier (tasks/sat) |
| extra:c-kernels | pass | exact output + counted instructions |
| extra:swe-rebench | pass | repository tests pass |
| extra:closed-loop-control | pass | simulator stability/error |
| extra:pde-ode-surrogates | pass | numeric error against a solver |
| extra:noisy-stream-prediction | pass | label/numeric |

## Next (P42)
G2 by script needs a named dataset per surviving kind (hf/openml tags are task types, not datasets): for each of the
45 survivors without a card, one research card naming the most-used public dataset with an exact checker and its
size, then G2 timing on the existing runner. (d) p and c_card/c_plan are script work on runner/results, the ledger and git.
