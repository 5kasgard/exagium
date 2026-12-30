# Donor-statistic composition: weak effect on four known tasks
Follow-up to #876 and #878, fixed RULE before this run. Same four exact pinned training sets, same 20 held folds/regions as pooled_regional_evidence. No dev or test input, model calls, production changes. Donor counts aligned to recipient's classes and columns, convert to distributions and absorb fixed 16 pseudo-observations per feature/class into recipient likelihood. No runtime donor or extra table shape. Controls local (+1), uniform added mass, outside (all other regions), immediate sibling subtree, nearest/farthest by fit-prefix Hellinger. Recipient prior and classes unchanged; absent donor class uniform. Same frozen partition/feature grammar. No scalar rank claims beyond measured operators.

| Task | Local | Equal mass | Outside | Sibling | Near | Far |
|---|---:|---:|---:|---:|---:|---:|
| Adult | 85.7878% | 85.7993% | 85.8108% | 85.7993% | 85.8031% | 85.8070% |
| Digits | 83.6414% | 82.9787% | 83.8856% | 83.6066% | 83.7810% | 83.1880% |
| Text | 35.9000% | 35.7958% | 35.9375% | 35.8167% | 35.8500% | 35.8000% |
| Anomaly | 92.575% | 92.625% | 92.625% | 92.625% | 92.600% | 92.600% |

Outside-v-local +.0230pp (SE .0230; 21/15 wins/losses), +.2442pp (.3021; 41/34), +.0375pp (.0477; 70/61), +.0500pp (.0612; 4/2). Outside numerically beats both controls on three tasks, but outside-local gains <=~one descriptive SE: not robust evidence vs local. Digits/text outside vs equal-mass +.9069pp (SE .3414) and +.1417pp (.0456); donor shape recovers harm from added uniform smoothing more strongly than it improves local. Near-v-far digits +.5930pp (SE .3019), text +.0500pp (.0382), adult -0.0038pp (.0305), anomaly 0; no consistent near-donor advantage. Sibling generally not better than outside. No evidence for promoting fixed transfer.

Independent full replay: 4 exact card hashes/inputs, 20 folds, 320 regions, 341490 held predictions across 24 task/mode outputs, 48 paired contrasts. Reconstructed routing, bins, all region counts, donor support & Hellinger distances, IDs/ties, quantized scores, exact predictions, per-region/per-fold counters, class-score/payload accounting. Local ordered output hashes identical to prior pooled uniform. No blockers.

Known limitations: fixed arbitrary pseudo mass 16, fixed grammar, only four previously studied label tasks, prior evidence informed experiment, contiguous folds not independent, Adult upstream unlabeled covariate exposure, text overlapping contexts, descriptive paired SE no multiplicity adjustment. No instruction/time/energy measurement; same table sizes and class counts not guarantee same hardware behaviour. No claims that other composition methods fail.

Reproduce in scratch:
    python transfer.py /path/to/regional_composition /path/to/pooled_regional_evidence /path/to/Q104/measure
Native result.json.gz retains ordered outputs and all regions, supports, choices and fold counters. Manifest binds compressed and original bytes, not authenticated execution.
