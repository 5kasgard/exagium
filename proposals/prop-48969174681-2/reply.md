```hypothesis
Family: label-fm (Factorization Machine of degree 2).
Why: Adult has 14 features (6 ordinal quantized to 255 bins, 8 categorical). A degree-2 FM captures pairwise interactions between all feature values with a low-rank embedding (K=8), which is expressive for tabular data but much smaller and faster than a GBDT or MLP. The model is a linear term plus a factorized interaction term, trained with Adam on log-loss. It should beat label-linear (0.8524) by modeling interactions while staying under 300 KiB weights and ~500 mul-adds/item.
Failure signal: If dev accuracy ≤ 0.8524 or inference cost > label-linear, the factorization adds no value here.
```

```python
"""label-fm: Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x464D3231, d, K, C
  float32 bias[C]
  float32 linear[C, d*256]
  float32 embed[C, d*256, K]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
K = 8
MAX_EPOCHS = 20
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters: bias[C], linear[C, d*256], embed[C, d*256, K]
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d * 256), np.float32)
    embed = (rng.normal(0, 0.01, (C, d * 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            scores = np.zeros((bsz, C), np.float32)
            sum_v = np.zeros((bsz, C, K), np.float32)
            sum_v2 = np.zeros((bsz, C, K), np.float32)
            for c in range(C):
                scores[:, c] = bias[c]
            for j in range(d):
                vals = xb[:, j]
                base = j * 256
                for c in range(C):
                    scores[:, c] += linear[c, base + vals]
                    ev = embed[c, base + vals]  # (bsz, K)
                    sum_v[:, c] += ev
                    sum_v2[:, c] += ev * ev
            for c in range(C):
                scores[:, c] += 0.5 * np.sum(sum_v[:, c] ** 2 - sum_v2[:, c], axis=1)

            # softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # gradient w.r.t scores

            # backward
            g_bias = probs.sum(axis=0)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            for c in range(C):
                g_bias_c = g_bias[c]
                bias_grad = g_bias_c
                # linear gradient
                for j in range(d):
                    base = j * 256
                    vals = xb[:, j]
                    for v in range(256):
                        mask = (vals == v)
                        if np.any(mask):
                            g_lin[c, base + v] += probs[mask, c].sum()
                # embed gradient: d/dV = g_c * (sum_v - v)
                for i in range(bsz):
                    g_c = probs[i, c]
                    if g_c == 0:
                        continue
                    for j in range(d):
                        base = j * 256
                        v_idx = base + xb[i, j]
                        g_emb[c, v_idx] += g_c * (sum_v[i, c] - embed[c, v_idx])

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9 ** t)
            v_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            m_hat = m_lin / (1 - 0.9 ** t)
            v_hat = v_lin / (1 - 0.999 ** t)
            linear -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * linear)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * g_emb
            v_emb = 0.999 * v_emb + 0.001 * g_emb * g_emb
            m_hat = m_emb / (1 - 0.9 ** t)
            v_hat = v_emb / (1 - 0.999 ** t)
            embed -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * embed)

    # write weights
    magic = 0x464D3231
    expected = 16 + 4 * (C + C * d * 256 + C * d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    assert len(out) == expected
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Factorization Machine degree 2. Input record = d bytes (d from header).
 * Output record = 1 byte (class index). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *lin  = bias + C;
    const float *emb  = lin + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                sum_v[c * K + kk] = 0.0f;
                sum_v2[c * K + kk] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            int base = j * 256;
            int val = xi[j];
            int idx = base + val;
            for (int c = 0; c < C; c++) {
                score[c] += lin[c * d * 256 + idx];
                const float *ev = emb + (c * d * 256 + idx) * K;
                for (int kk = 0; kk < K; kk++) {
                    float v = ev[kk];
                    sum_v[c * K + kk] += v;
                    sum_v2[c * K + kk] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                inter += 0.5f * (sv * sv - sum_v2[c * K + kk]);
            }
            score[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```