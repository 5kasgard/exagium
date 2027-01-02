```hypothesis
Family: label-fm (Factorization Machine). Adult has strong pairwise feature interactions (education×occupation, marital-status×relationship, capital-gain×hours-per-week) that linear models miss and GBRT captures at high inference cost. An FM learns all pairwise interactions via low-rank embeddings (k=8) in O(d·k) time, yielding GBRT-level accuracy at ~1/5 the instructions/item. If dev accuracy ≤ 0.860 or Ir/item ≥ 3000, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Encoding: each of the d=14 byte features is a field with 256 values.
Model: w0[C] + w[C][d][256] + V[d][256][k] (shared embeddings, k=8).
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(30, ceil(500000/n)).
Weights: magic 0x464D3131, d, k, C; float32 w0[C], w[C*d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 500000, 30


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # params: w0[C], w[C, d, 256], V[d, 256, K]
    w0 = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Linear part: w0 + sum_i w[c, i, x_i]
            lin = w0 + np.sum(w[:, np.arange(d), xb.T], axis=2).T  # (bsz, C)

            # FM interaction: 0.5 * sum_f ( (sum_i V[i,xi,f])^2 - sum_i V[i,xi,f]^2 )
            Vf = V[np.arange(d), xb.T]  # (d, bsz, K)
            s1 = Vf.sum(axis=0)         # (bsz, K)
            s2 = (Vf * Vf).sum(axis=0)  # (bsz, K)
            inter = 0.5 * ((s1 * s1 - s2).sum(axis=1, keepdims=True))  # (bsz, 1)

            logits = lin + inter  # (bsz, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad = probs / bsz  # (bsz, C)

            # Gradients
            gw0 = grad.sum(axis=0)  # (C,)
            gw = np.zeros_like(w)
            for c in range(C):
                gw[c] = np.bincount(xb.ravel(), weights=np.repeat(grad[:, c], d), minlength=d*256).reshape(d, 256)

            # dL/dV = sum_f (s1_f - V[i,xi,f]) * grad_c summed over c? Wait, interaction is shared across classes.
            # d(inter)/dV[i,v,f] = (s1_f - V[i,v,f]) for the sample's (i,v)
            # So for each sample, each feature i, each factor f: (s1[sample,f] - V[i,xi,f]) * sum_c grad[sample,c]
            gsum = grad.sum(axis=1)  # (bsz,)
            gV = np.zeros_like(V)
            for i in range(d):
                xi = xb[:, i]  # (bsz,)
                for f in range(K):
                    # (s1[:,f] - V[i, xi, f]) * gsum
                    diff = s1[:, f] - V[i, xi, f]
                    np.add.at(gV[i, :, f], xi, diff * gsum)

            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w with L2
            gw += L2 * w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V with L2
            gV += L2 * V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, K, C; w0[C], w[C*d*256], V[d*256*K]
    magic = 0x464D3131
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (C + C * d * 256 + d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *w0 = p; p += C;
    const float *w = p; p += (long)C * d * 256;
    const float *V = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s1 = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = w0[c];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            for (int c = 0; c < C; c++) logits[c] += w[((long)c * d + j) * 256 + v];
        }

        // FM interaction (shared across classes)
        memset(s1, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) s1[f] += Vjv[f];
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sq = 0.0f;
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                float val = V[((long)j * 256 + v) * K + f];
                sq += val * val;
            }
            inter += 0.5f * (s1[f] * s1[f] - sq);
        }
        for (int c = 0; c < C; c++) logits[c] += inter;

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```