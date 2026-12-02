# P5d decision (plan: runner/proposals/confirm/PLAN-P5d.md; ledger plan entry {'seq': 5, 'sha256': '38f66bd3bfb6435771f6eb51efc7cbc2b907826572430fc4a5a2096316be5402'})

text / test, 5000 items, 3 rounds, host {'cpu': 'Intel(R) Xeon(R) 6975P-C', 'gcc': 'gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0', 'kernel': '7.0.0-1018-aws', 'machine': 'x86_64', 'numpy': '2.5.3', 'python': '3.12.3', 'valgrind': 'valgrind-3.22.0'}, jail {'compile_jailed': True, 'counter_filtered': True, 'disable_userns': True, 'limits': {'as_bytes': 8589934592, 'fsize': 1073741824, 'nofile': 256}, 'mode': 'bwrap', 'seccomp_on_candidates': True, 'tmpfs_size': 2147483648}

| candidate | accuracy | SE | Ir/item |
|---|---|---|---|
| label-kn | 0.4824 | 0.0071 | 80396 |
| label-ngram | 0.4600 | 0.0070 | 38966 |
| label-gbdt | 0.3674 | 0.0068 | 131154 |
| label-linear | 0.3282 | 0.0066 | 7360 |
| label-mlp16 | 0.3200 | 0.0066 | 10130 |
| majority | 0.1494 | 0.0050 | 319 |

## Rule 1: label-ngram above every family by more than 2 paired SE

- vs label-gbdt: +0.0926 ± 0.0059 (15.7 SE) -> yes
- vs label-mlp16: +0.1400 ± 0.0066 (21.3 SE) -> yes
- vs label-linear: +0.1318 ± 0.0065 (20.1 SE) -> yes

**Rule 1 holds.**

## Rule 2: label-ngram against label-kn

- d(ngram, kn) = -0.0224 ± 0.0051 (-4.4 SE)

**Rule 2: the reference is better.**

## Rule 3: accuracy-cost front, label-ngram against label-kn

- label-kn at least as accurate within 1 SE: True; cheaper in Ir/item: False (80396 vs 38966, 2.06x)
- **label-ngram advances over label-kn on the front.**
- the other way: label-kn advances over label-ngram unless ngram is at least as accurate within 1 SE and cheaper: yes.
