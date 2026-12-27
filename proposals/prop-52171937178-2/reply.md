```hypothesis
Family: fm-table — a second-order factorization machine over the card's per-byte feature table (feature f = column*256 + byte; ordinal bytes are already quantile-binned by the card, so no re-encoding is needed). Each feature gets a linear weight w_f and an E-dim embedding v_f; logit z = w0 + sum_j w_f + 0.5*sum_e(S_e^2 - Q_e) with S/Q the sum/sum-of-squares of active embeddings (the standard FM trick). Trained with Adam on sigmoid cross-entropy, fixed seed, dense-table export.
Why it should do well: Adult's signal is largely low-order feature interactions (age x education, hours x occupation, etc.); FM captures pairwise interactions exactly while inference is only d*(1+E) table lookups (~14*9 = 126 adds), so it should land near label-gbdt accuracy (~0.86-0.87) at roughly linear-family cost (a few hundred Ir/item vs 7570), a new point on the accuracy-cost front. Failure signature: if dev accuracy stays below ~0.855 (no better than label-linear) or the quadratic term overfits (train >> dev), the interaction assumption is wrong for this encoding.
```
```python
"""FM table family for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: f = column*256 + byte (ordinal bytes are pre-binned by the card, 255 = unseen still gets a table row).
Second-order factorization machine: z = w0 + sum_j w_f + 0.5*sum_e(S_e^2 - Q_e), sigmoid loss, Adam.
Weights file: int32 magic 0x464D3131, d, E, C; float32 w0, w[d*256], V[d*256*E]."""
import json, math, struct, sys

import numpy as np

E = 8
SEED, LR, L2W, L2V, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-5, 1e-5, 64, 1000000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X.shape[0]
    K = d * 256
    idx = X + 256 * np.arange(d)[None, :]          # (n, d) feature ids
    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    w = np.zeros(K, np.float32)
    V = (rng.standard_normal(K * E) * (1.0 / math.sqrt(E))).astype(np.float32).reshape(K, E)
    mw, vw = np.zeros(K, np.float32), np.zeros(K, np.float32)
    mV, vV = np.zeros((K, E), np.float32), np.zeros((K, E), np.float32)
    m0 = v0 = np.float32(0.0)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            b = order[s:s + BATCH]
            nb = len(b)
            Vb = V[idx[b]]                          # (nb, d, E)
            lin = w[idx[b]].sum(1) + w0             # (nb,)
            S = Vb.sum(1)                           # (nb, E)
            Q = (Vb * Vb).sum(1)                    # (nb, E)
            z = lin + 0.5 * ((S * S).sum(1) - Q.sum(1))
            p = 1.0 / (1.0 + np.exp(-z.astype(np.float64)))
            g = ((p - y[b]) / nb).astype(np.float32)
            t += 1
            c1 = 1.0 - 0.9 ** t
            c2 = 1.0 - 0.999 ** t
            # w0
            g0 = g.sum()
            m0 = 0.9 * m0 + 0.1 * g0; v0 = 0.999 * v0 + 0.001 * g0 * g0
            w0 -= (LR * (m0 / c1) / (math.sqrt(v0 / c2) + 1e-8)).astype(np.float32)
            # w (sparse accumulate)
            gw = np.zeros(K, np.float32)
            np.add.at(gw, idx[b].ravel(), np.repeat(g, d))
            gw += L2W * w
            mw *= 0.9; mw += 0.1 * gw; vw *= 0.999; vw += 0.001 * gw * gw
            w -= LR * (mw / c1) / (np.sqrt(vw / c2) + 1e-8)
            # V (sparse accumulate): d/dv_fe = g * (S_e - v_fe) for active features
            gV = np.zeros((K, E), np.float32)
            np.add.at(gV, idx[b].ravel(), (g[:, None, None] * (S[:, None, :] - Vb)).reshape(-1, E))
            gV += L2V * V
            mV *= 0.9; mV += 0.1 * gV; vV *= 0.999; vV += 0.001 * gV * gV
            V -= LR * (mV / c1) / (np.sqrt(vV / c2) + 1e-8)
    out = struct.pack("<4i", 0x464D3131, d, E, C)
    out += np.float32(w0).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* FM table family (binary labels): ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: 1 if logit > 0 else 0.
 * Weights: int32 magic 0x464D3131, d, E, C; float32 w0, w[d*256], V[d*256*E].
 * z = w0 + sum_j w[f_j] + 0.5 * sum_e(S_e^2 - Q_e), f_j = j*256 + x_j. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C != 2 || d < 1 || E < 1 || E > 64 ||
        nw != 16L + 4L * (1 + (long)d * 256 + (long)d * 256 * E)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc(sizeof(float) * E);
    float *Q = malloc(sizeof(float) * E);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float z = *w0;
        for (int e = 0; e < E; e++) { S[e] = 0.0f; Q[e] = 0.0f; }
        for (int j = 0; j < d; j++) {
            long f = (long)j * 256 + xi[j];
            z += w[f];
            const float *v = V + f * E;
            for (int e = 0; e < E; e++) { float ve = v[e]; S[e] += ve; Q[e] += ve * ve; }
        }
        for (int e = 0; e < E; e++) z += 0.5f * (S[e] * S[e] - Q[e]);
        unsigned char out = z > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```