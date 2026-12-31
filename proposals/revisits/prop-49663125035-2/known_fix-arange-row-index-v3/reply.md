```hypothesis
Family: label-fm (Factorization Machine with per-feature-value embeddings).
Why: Adult has 14 features (6 ordinal quantile bins, 8 categorical) with known pairwise interactions (e.g., education×occupation, capital-gain×hours). A degree-2 FM captures all pairwise interactions via low-rank embeddings (k=8), adding only ~30k parameters over linear. It should exceed label-linear accuracy (0.8524) while keeping inference near 1k Ir/item (91 dot-products of length 8 per record). If dev accuracy ≤ 0.8524 or Ir/item > 2000, the family does not meet its goal.
```

```python
"""label-fm: Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes every column as 256-value categorical (ordinal bins + categories + unseen=255).
Learns: global bias w0, per-feature-value bias w[f,v], per-feature-value embedding v[f,v] (dim k).
Score = w0 + sum_f w[f,x_f] + sum_{f<g} <v[f,x_f], v[g,x_g]>.
Binary logistic loss, Adam (lr=0.01, L2=1e-4), batch=256, epochs=min(100, ceil(600000/n)).
Exports: magic 0x464D0001, d, k, C=2; float32 w0, w[d*256], v[d*256*k] (little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam moments
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            linear = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (bsz,)
            inter = np.zeros(bsz, dtype=np.float32)
            for f in range(d):
                vf = v[f, xb[:, f]]          # (bsz, K)
                for g in range(f + 1, d):
                    vg = v[g, xb[:, g]]
                    inter += np.sum(vf * vg, axis=1)
            logits = linear + inter
            # logistic loss gradient
            probs = 1.0 / (1.0 + np.exp(-logits))
            dlogits = (probs - yb).astype(np.float32)  # (bsz,)

            # gradients
            gw0 = dlogits.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            # linear bias gradients
            for f in range(d):
                vals = xb[:, f]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        gw[f, val] = dlogits[mask].sum()

            # embedding gradients
            for f in range(d):
                vf = v[f, xb[:, f]]          # (bsz, K)
                for g in range(f + 1, d):
                    vg = v[g, xb[:, g]]
                    # gradient for vf: dlogits * vg
                    gv_f = (dlogits[:, None] * vg).astype(np.float32)
                    gv[g, xb[:, g]] += (dlogits[:, None] * vf).astype(np.float32)
                    # accumulate for vf
                    for i, val in enumerate(xb[:, f]):
                        gv[f, val] += gv_f[i]
            # add L2
            gw += L2 * w
            gv += L2 * v
            gw0 += L2 * w0

            t += 1
            # Adam update
            def adam_step(param, grad, m, v):
                m *= BETA1; m += (1 - BETA1) * grad
                v *= BETA2; v += (1 - BETA2) * grad * grad
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            adam_step(w0, gw0, m_w0, v_w0)
            adam_step(w, gw, m_w, v_w)
            adam_step(v, gv, m_v, v_v)

    # write weights
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D0001, d, k, C; float32 w0, w[d*256], v[d*256*k].
 * Score = w0 + sum_f w[f, x_f] + sum_{f<g} dot(v[f,x_f], v[g,x_g]).
 * Class = 1 if score > 0 else 0. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        // linear part
        for (int f = 0; f < d; f++) {
            score += w[(long)f * 256 + xi[f]];
        }
        // pairwise interactions
        for (int f = 0; f < d; f++) {
            const float *vf = v + ((long)f * 256 + xi[f]) * K;
            for (int g = f + 1; g < d; g++) {
                const float *vg = v + ((long)g * 256 + xi[g]) * K;
                for (int kk = 0; kk < K; kk++) {
                    score += vf[kk] * vg[kk];
                }
            }
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```