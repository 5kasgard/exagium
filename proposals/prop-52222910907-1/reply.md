```hypothesis
Family: feat-mlp-hand ("handfeat-mlp"): a tiny MLP over 11 fixed, interpretable per-window features (mean, std, max/mean/std of first differences, max/std of residual after a 3-point moving-average smooth, mean shift and std shift between halves, max second difference, range) computed identically in numpy and C.
Why: the anomalies are injected spikes, level shifts and frequency changes on smooth sinusoids; these features expose each anomaly type directly, so a small nonlinear model should beat label-linear's per-byte z-score table (0.9595 dev) while costing far less than the 2394–10088 instr/item of prior front models (features are O(64), hidden layer is 11x16).
Failure mode: if no single feature pair separates anomaly classes well, dev accuracy will sit at or below label-linear's 0.9595; then the hypothesis is rejected.
Determinism: fixed seed, no randomness besides fixed permutation; training uses Adam on standardized features; weights file validated by exact size in infer.c.
```
```python
"""handfeat-mlp: tiny MLP over 11 hand-crafted features for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (computed from bytes b, v = b*8/255 - 4):
 0 mean(v), 1 std(v), 2 max|d|, 3 mean|d|, 4 std(d)  (d = first difference)
 5 max|r|, 6 std(r)  (r = v - 3-point moving average, edge-padded)
 7 mean(v[32:]) - mean(v[:32]), 8 std(v[32:]) - std(v[:32])
 9 max|second difference|, 10 max(v)-min(v)
Standardized by train mean/sd, then one ReLU hidden layer (H units) + softmax, Adam lr 3e-3,
L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x41464D31, NF=11, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 600000, 100
NF = 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = np.diff(v, axis=1)
    vp = np.pad(v, ((0, 0), (1, 1)), mode="edge")
    r = v - (vp[:, :-2] + vp[:, 1:-1] + vp[:, 2:]) / 3.0
    dd = v[:, 1:-1] * 2.0 - v[:, :-2] - v[:, 2:]
    return np.column_stack([
        v.mean(1), v.std(1),
        np.abs(d).max(1), np.abs(d).mean(1), d.std(1),
        np.abs(r).max(1), r.std(1),
        v[:, 32:].mean(1) - v[:, :32].mean(1),
        v[:, 32:].std(1) - v[:, :32].std(1),
        np.abs(dd).max(1),
        v.max(1) - v.min(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464D31, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* handfeat-mlp: ./infer weights.bin in.rec N
 * Reads N records of exactly 64 bytes each; computes 11 features (identical formulas to train.py),
 * standardizes with stored mu/sd, runs one ReLU hidden layer, writes one output byte (argmax class).
 * Format: int32 magic 0x41464D31, NF, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define D 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double feat(const unsigned char *b, int fi) {
    double v[D], s;
    int i;
    for (i = 0; i < D; i++) v[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    switch (fi) {
    case 0: {
        double m = 0; for (i = 0; i < D; i++) m += v[i]; return m / D;
    }
    case 1: {
        double m = 0, q = 0;
        for (i = 0; i < D; i++) m += v[i]; m /= D;
        for (i = 0; i < D; i++) { double e = v[i] - m; q += e * e; }
        return sqrt(q / D);
    }
    case 2: case 3: case 4: {
        double mx = -1e30, sum = 0, q = 0, m = 0;
        double dd[D - 1];
        for (i = 0; i < D - 1; i++) dd[i] = v[i + 1] - v[i];
        for (i = 0; i < D - 1; i++) { double a = fabs(dd[i]); if (a > mx) mx = a; sum += a; m += dd[i]; }
        m /= D - 1;
        for (i = 0; i < D - 1; i++) { double e = dd[i] - m; q += e * e; }
        if (fi == 2) return mx;
        if (fi == 3) return sum / (D - 1);
        return sqrt(q / (D - 1));
    }
    case 5: case 6: {
        double mx = -1e30, q = 0, m = 0, r[D];
        for (i = 0; i < D; i++) {
            double a = v[i > 0 ? i - 1 : 0], c = v[i], e = v[i < D - 1 ? i + 1 : D - 1];
            r[i] = v[i] - (a + c + e) / 3.0;
        }
        for (i = 0; i < D; i++) { double a = fabs(r[i]); if (a > mx) mx = a; m += r[i]; }
        m /= D;
        for (i = 0; i < D; i++) { double e = r[i] - m; q += e * e; }
        if (fi == 5) return mx;
        return sqrt(q / D);
    }
    case 7: {
        double a = 0, c = 0;
        for (i = 0; i < D / 2; i++) { a += v[i]; c += v[D / 2 + i]; }
        return c / (D / 2) - a / (D / 2);
    }
    case 8: {
        double ma = 0, mc = 0, qa = 0, qc = 0;
        for (i = 0; i < D / 2; i++) { ma += v[i]; mc += v[D / 2 + i]; }
        ma /= D / 2; mc /= D / 2;
        for (i = 0; i < D / 2; i++) { double e = v[i] - ma; qa += e * e; e = v[D / 2 + i] - mc; qc += e * e; }
        return sqrt(qc / (D / 2)) - sqrt(qa / (D / 2));
    }
    case 9: {
        double mx = -1e30;
        for (i = 1; i < D - 1; i++) {
            double a = fabs(2.0 * v[i] - v[i - 1] - v[i + 1]);
            if (a > mx) mx = a;
        }
        return mx;
    }
    default: {
        double mx = -1e30, mn = 1e30;
        for (i = 0; i < D; i++) { if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
        return mx - mn;
    }
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t H = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (magic != 0x41464D31 || nf != NF || H < 1 || H > 4096 || C != 2 ||
        nw != 16L + 4L * (NF + NF + (long)NF * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF;
    const float *W1 = sd + NF, *b1 = W1 + (long)NF * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float hbuf[4096];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        double acc[2];
        for (int c = 0; c < C; c++) acc[c] = b2[c];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += ((feat(r, j) - (double)mu[j]) / (double)sd[j]) * W1[(long)j * H + u];
            double hh = a > 0.0 ? a : 0.0;
            hbuf[u] = (float)hh;
            for (int c = 0; c < C; c++) acc[c] += hh * W2[(long)u * C + c];
        }
        (void)hbuf;
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```