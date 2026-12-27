# Q104 guarded development evidence — 2026-12-28

**Scope:** evaluation head `2c05ccabd6e91be9ae8512f47fa3269ec9aad982`; PR #845 remains a proposed paid-reference change, not an activation. Four guarded gate workflow dispatches succeeded with split dev, no plan override, majority/label-tree/label-linear, pure lane. The owner authorized the remaining two development evaluations. This separate evidence-only commit does not change cards, runner, paid scoring, or production references.

| Dataset | Run | Artifact SHA-256 |
|---|---|---|
| adult | [52163981712](https://github.com/5kasgard/exagium/actions/runs/52163981712) | `96df3db9f009a5f4aae89fb22844681b7c038d5a98b3fc2cba8874c40aa7e9cd` |
| anomaly | [52160340762](https://github.com/5kasgard/exagium/actions/runs/52160340762) | `5c3cc45d89169e3c574bfca7f686959a831a57ec4ab91f52b7f37d2af463f657` |
| optdigits | [52163912048](https://github.com/5kasgard/exagium/actions/runs/52163912048) | `e0ef0b193084cdbea757c0fb161a7b7614d68a954869ef11400b967f7e8bedda` |
| text | [52161405573](https://github.com/5kasgard/exagium/actions/runs/52161405573) | `dfcac70cffe141c2eb812e44eb464a0cd6592ce3175901f02c0980d594e8ac4c` |

## Measured results

Cells show correct/total, accuracy and marginal simulated instruction count (Ir) per item, i.e. (Ir(N)-Ir(0))/N. Guard/local is the tree's observed Ir divided by its earlier direct measurement.

| Task | N | Majority | Tree | Linear | Guard/local tree Ir |
|---|---:|---|---|---|---:|
| adult | 6513 | 4913/6513 (75.434%), 318.780 | 5582/6513 (85.706%), 262.619 | 5552/6513 (85.245%), 719.109 | 1.0352 |
| anomaly | 2000 | 1790/2000 (89.500%), 320.002 | 1826/2000 (91.300%), 684.658 | 1858/2000 (92.900%), 1920.254 | 1.0129 |
| optdigits | 956 | 89/956 (9.310%), 322.020 | 844/956 (88.285%), 251.749 | 919/956 (96.130%), 5058.639 | 1.0349 |
| text | 6000 | 944/6000 (15.733%), 318.826 | 2506/6000 (41.767%), 334.240 | 2025/6000 (33.750%), 7359.903 | 1.0274 |

All four tree points are non-dominated among named task-card baseline families for the Q104 criterion (accuracy >= and Ir <=). This is not a claim of universal dominance, wall-clock speed or energy efficiency. Adult tree/linear difference is 30 correct items; this evidence does not establish generalization. The anomaly tree actually has higher measured marginal wall-clock latency than linear in its run, despite ~2.8x lower Ir; instructions and latency are distinct objectives. The GitHub runners have different CPUs; compare candidates within tasks, not absolute times across tasks. Tree predictions and weight hashes agree with previous direct outputs on all four; linear predictions agree but most linear weights differ between environments. All candidates' training reproduced identical weight digests twice within each guarded run.

## Complementarity on the existing development data

| Task | Tree only correct | Linear only correct | Both wrong | Perfect two-way oracle upper bound |
|---|---:|---:|---:|---:|
| adult | 255 | 225 | 706 | 5807/6513 (89.16%) |
| anomaly | 14 | 46 | 128 | 1872/2000 (93.60%) |
| optdigits | 19 | 94 | 18 | 938/956 (98.12%) |
| text | 891 | 410 | 3084 | 2916/6000 (48.60%) |

The oracle uses known correctness and cannot be implemented as a selector at inference time. This is a motivation to evaluate predeclared cheap routing, cascade, or subproblem decomposition policies against each constituent and routing overhead, not a result for those policies. The shared development data is not fresh confirmation.

## Impact on the historical replay

The earlier local proxy replay pinned archive `f36ce9b4abd70b47ad1dc98ead4a10c3d14b00f6`, 9,254 records, 3,031 not scored including 2,804 no replies; 225 known incompatible anomaly signatures excluded, 406 unknown unsuccessful scored attempts retained (and removed in an explicit sensitivity). Tree accuracy is unchanged between direct and guarded runs, and guarded costs are 1.013–1.035 times the prior local costs, within the earlier 0.8–1.2 sensitivity envelope. The published tree-proxy scenario has identical hit histories at the endpoints in aggregate: adult 10→3, anomaly 10→10, optdigits 26→17, text 14→5; window 864→722, adult/text inactive, anomaly/optdigits active, CONTINUE with 2/4 arms. The known-anomaly-only sensitivity has the same active set. With the replay's fixed scores/reference sets and monotone coverage test, the interior guarded costs cannot introduce a different hit set for that pinned proxy (identical endpoint hit counts and nested sets). This is a conditional inference from the existing replay, **not** a new exact-scope replay, a current production verdict, or a whole-run board recomputation. Paid-reference changes require owner decision and a current scope-aware analysis. Do not retire arms based on this proxy.

## Integrity, isolation and reproducibility

The original ZIP bytes, task card metadata, independently fetched source hashes, direct-run metadata, independent verifier source and machine-readable reports are in [evidence.json](evidence.json). All four ZIPs were fetched from GitHub Actions and matched their published digests. Across four archives, 24 canonical counter records and 100 source/card/built digest entries reconcile; output, weight, score-count, SE, instruction calculations, record digests and within-run reproducibility checked. Candidate code checks and guard metadata identify bwrap, seccomp, compile jail, filtered counter. The dev inputs are pinned in runner records. The runner's trusted task builder materializes all splits for pinned digest validation, but candidate training/evaluation sees train/dev as applicable, not test records; no test split was scored. No test payloads or dev key bytes were fetched by the independent verifier. Scores are internally consistent with outputs and earlier direct runs, not independently checked against raw dev keys. Evidence is an audit of runner-produced records; it is not an independently executed counter or new held-out experiment.

Extract and verify without the original CI artifact service, from this directory (Python 3, stdlib only):

```sh
python - <<'PY'
import base64, hashlib, json, pathlib, subprocess, sys, tempfile
d = json.load(open("evidence.json"))
with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    (root / "verify.py").write_text(d["verifier"])
    (root / "meta.json").write_text(json.dumps(d["metadata"]))
    for task, item in d["artifacts"].items():
        raw = base64.b64decode(item["zip_base64"], validate=True)
        assert len(raw) == item["byte_length"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]
        (root / (task + ".zip")).write_bytes(raw)
        subprocess.run([sys.executable, str(root / "verify.py"), task, item["run_id"], item["sha256"]], check=True)
        assert json.loads((root / (task + "-verified.json")).read_text()) == item["verified"]
PY
```

Next: independent review of candidate admission and exact replay/paid scorer consequences before any activation; separately predeclare a fresh split, routing mechanism, feature/measurement budget and baseline comparison to investigate complementarity. Do not infer test performance or select the best retrospective policy using repeatedly inspected development examples.
