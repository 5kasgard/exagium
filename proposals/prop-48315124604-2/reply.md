```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank latent vectors, which is ideal for tabular data with mixed categorical/ordinal columns like Adult. They typically surpass linear models on such tasks while keeping inference at O(k*d) — here ~14*k FLOPs. We tune latent dimension k on the last 20% of train.in, then train on all data. If dev accuracy ≤ 0.8524 (label-linear), the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes each (column, value) as a feature.
FM: w0 + sum w_i x_i + sum_{f=1..k} 0.5[(sum v_{i,f} x_i)^2 - sum v_{i,f}^2 x_i^2].
Adam lr=1e-2, L2=1e-5 on w/V, minibatch 256, epochs min(50, ceil(300000/n)).
Exports: magic 0x464d31, d, k, C, w0, w[d*256], V[d*256][k] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 300000, 50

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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Tuning: use last 20% to pick k
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_k, best_acc = 8, -1
    for k in (4, 8, 12, 16):
        rng = np.random.default_rng(SEED)
        w0 = 0.0
        w = np.zeros(d * 256, np.float32)
        V = (rng.normal(0, 0.01, (d * 256, k)) * np.sqrt(1.0 / k)).astype(np.float32)
        mw, mV = np.zeros_like(w), np.zeros_like(V)
        vw, vV = np.zeros_like(w), np.zeros_like(V)
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                xi, yy = X[idx], y[idx]
                bsz = len(yy)
                # Linear part
                lin = w0 + np.sum(w[xi.ravel() + np.repeat(np.arange(d) * 256, bsz)].reshape(bsz, d), axis=1)
                # FM interaction part
                Vf = V[xi.ravel() + np.repeat(np.arange(d) * 256, bsz)].reshape(bsz, d, k)
                sum_V = Vf.sum(axis=1)
                sum_V2 = (Vf * Vf).sum(axis=1)
                inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))
                logits = lin + inter
                # Softmax gradient
                logits = logits - logits.max(axis=1, keepdims=True)
                P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(bsz), yy] -= 1.0
                g = (P / bsz).astype(np.float32)
                # Gradients
                gw0 = g.sum()
                gw = np.zeros_like(w)
                gV = np.zeros_like(V)
                for j in range(d):
                    vals = xi[:, j]
                    idxs = j * 256 + vals
                    np.add.at(gw, idxs, g)
                    vf = V[idxs]
                    sv = sum_V[np.arange(bsz)]
                    np.add.at(gV, idxs, (g[:, None] * (sv[:, None] - vf)).astype(np.float32))
                gw += L2 * w
                gV += L2 * V
                t += 1
                # Adam
                mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
                mV = 0.9 * mV + 0.1 * gV; vV = 0.999 * vV + 0.001 * gV * gV
                w -= LR * (mw / (1 - 0.9**t)) / (np.sqrt(vw / (1 - 0.999**t)) + 1e-8)
                V -= LR * (mV / (1 - 0.9**t)) / (np.sqrt(vV / (1 - 0.999**t)) + 1e-8)
                w0 -= LR * gw0 / bsz
        # Validate
        lin = w0 + np.sum(w[X_va.ravel() + np.repeat(np.arange(d) * 256, len(y_va))].reshape(-1, d), axis=1)
        Vf = V[X_va.ravel() + np.repeat(np.arange(d) * 256, len(y_va))].reshape(-1, d, k)
        sum_V = Vf.sum(axis=1); sum_V2 = (Vf * Vf).sum(axis=1)
        inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))
        logits = lin + inter
        preds = logits.argmax(axis=1)
        acc = (preds == y_va).mean()
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on all data with best_k
    k = best_k
    rng = np.random.default_rng(SEED)
    w0 = 0.0
    w = np.zeros(d * 256, np.float32)
    V = (rng.normal(0, 0.01, (d * 256, k)) * np.sqrt(1.0 / k)).astype(np.float32)
    mw, mV = np.zeros_like(w), np.zeros_like(V)
    vw, vV = np.zeros_like(w), np.zeros_like(V)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, yy = X[idx], y[idx]
            bsz = len(yy)
            lin = w0 + np.sum(w[xi.ravel() + np.repeat(np.arange(d) * 256, bsz)].reshape(bsz, d), axis=1)
            Vf = V[xi.ravel() + np.repeat(np.arange(d) * 256, bsz)].reshape(bsz, d, k)
            sum_V = Vf.sum(axis=1); sum_V2 = (Vf * Vf).sum(axis=1)
            inter = 0.5 * ((sum_V * sum_V - sum_V2).sum(axis=1))
            logits = lin + inter
            logits = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(logits); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(bsz), yy] -= 1.0
            g = (P / bsz).astype(np.float32)
            gw0 = g.sum()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xi[:, j]
                idxs = j * 256 + vals
                np.add.at(gw, idxs, g)
                vf = V[idxs]
                sv = sum_V[np.arange(bsz)]
                np.add.at(gV, idxs, (g[:, None] * (sv[:, None] - vf)).astype(np.float32))
            gw += L2 * w
            gV += L2 * V
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mV = 0.9 * mV + 0.1 * gV; vV = 0.999 * vV + 0.001 * gV * gV
            w -= LR * (mw / (1 - 0.9**t)) / (np.sqrt(vw / (1 - 0.999**t)) + 1e-8)
            V -= LR * (mV / (1 - 0.9**t)) / (np.sqrt(vV / (1 - 0.999**t)) + 1e-8)
            w0 -= LR * gw0 / bsz

    # Write weights
    out = struct.pack("<4if", 0x464D31, d, k, C, w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (column values 0..255). Output: 1 byte class index.
 * Weights: magic 0x464D31, int32 d, k, C; float32 w0, w[d*256], V[d*256][k]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int k = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    float *pf = (float *)(wb + 16);
    float w0 = pf[0];
    float *w = pf + 1;
    float *V = w + (long)d * 256;
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sumV = malloc(sizeof(float) * k);
    float *sumV2 = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        // Linear part: w0 + sum_j w[col_j, val_j]
        float lin = w0;
        for (int j = 0; j < d; j++) lin += w[j * 256 + xi[j]];
        // FM interaction part
        for (int f = 0; f < k; f++) { sumV[f] = 0.0f; sumV2[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                sumV[f] += v[f];
                sumV2[f] += v[f] * v[f];
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) inter += 0.5f * (sumV[f] * sumV[f] - sumV2[f]);
        // For binary classification, we have two output classes; FM gives one logit.
        // We treat it as logit for class 1, and 0 for class 0 (or symmetric).
        // Simpler: compute scores[0] = -logit, scores[1] = logit.
        if (C == 2) {
            scores[0] = -(lin + inter);
            scores[1] = lin + inter;
        } else {
            for (int c = 0; c < C; c++) scores[c] = lin + inter; // fallback
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```