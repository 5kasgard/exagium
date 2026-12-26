```hypothesis
Family: label-dspfeat — a DSP feature family for fixed-length byte time-series windows. Instead of
learning per-byte lookup tables, it derives a fixed feature vector per window: residual from a 5-tap
edge-padded moving average (captures spikes and level shifts as large local residuals), first and
second differences (spikes, shift onset), plus global mean and std (level shift, frequency-change
energy), z-scored with training statistics, then a small ReLU MLP. The injected anomaly types in this
card (spike, level shift, frequency change) are exactly transient/local-statistic events that these
hand-built features expose directly, so a 32-unit MLP on ~191 features should separate them better
than a linear model over raw byte tables while staying cheap at inference (O(d) feature math plus one
32-unit hidden layer). Failure mode: if anomalies are only subtle phase/slope changes not visible in
residuals/diffs, dev accuracy will not beat label-linear; in that case this family is rejected.
Deterministic: fixed seed, single-threaded numpy, byte-identical weights on retrain.
```

```python
"""label-dspfeat: DSP feature family for label tasks with fixed-size byte time-series windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window of d bytes: values x = byte/255*8-4; residual from a 5-tap edge-padded moving
average (d), first differences (d-1), second differences (d-2), global mean and std (+2). Z-scored
with training mu/sd (sd floored at 1e-6). H hidden ReLU units then softmax; Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000/n)); positive class upweighted by sqrt(neg/pos).
Weights file: int32 magic 0x44535031, d, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44535031


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    ext = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(ext, 5, axis=1)
    res = v - win.mean(axis=2)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    g = np.stack([v.mean(axis=1), v.std(axis=1)], axis=1)
    return np.concatenate([res, d1, d2, g], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).shape[1]
    f = features(X)
    mu = f.mean(axis=0)
    sd = f.std(axis=0)
    sd = np.where(sd < 1e-6, 1e-6, sd)
    Z = ((f - mu) / sd).astype(np.float32)
    n = len(y)
    rng = np.random.default_rng(SEED)
    n_pos = int((y == 1).sum())
    r = math.sqrt((n - n_pos) / n_pos) if 0 < n_pos < n else 1.0
    w = np.where(y == 1, r, 1.0).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            z, yy, ww = Z[idx], y[idx], w[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P * ww[:, None] / ww.sum()).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<5i", MAGIC, d, F, H, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dspfeat: ./infer weights.bin in.rec N
 * Recomputes the train-time features in C (values byte/255*8-4; residual from 5-tap edge-clamped
 * moving average, first and second differences, mean, std; z-scored by stored mu/sd) and runs a
 * one-hidden-layer ReLU MLP. Output: one byte per record, the argmax class (first max wins).
 * Format: int32 magic 0x44535031, d, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "DSP1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (d < 5 || F != d + (d - 1) + (d - 2) + 2 || H < 1 || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F), *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double *v = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) var += (v[j] - mean) * (v[j] - mean);
        var /= d;
        int o = 0;
        for (int j = 0; j < d; j++) {           /* residual from 5-tap edge-clamped moving average */
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > d - 1 ? d - 1 : j + 2;
            double s = 0.0;
            for (int q = lo; q <= hi; q++) s += v[q];
            feat[o++] = (float)(v[j] - s / (hi - lo + 1));
        }
        for (int j = 0; j + 1 < d; j++) feat[o++] = (float)(v[j + 1] - v[j]);
        for (int j = 0; j + 2 < d; j++) feat[o++] = (float)(v[j + 2] - 2.0 * v[j + 1] + v[j]);
        feat[o++] = (float)mean;
        feat[o++] = (float)sqrt(var);
        for (int j = 0; j < F; j++) {
            float s = sd[j] < 1e-6f ? 1e-6f : sd[j];
            feat[j] = (feat[j] - mu[j]) / s;
        }
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            const float *wr = W1 + (long)u;
            for (int j = 0; j < F; j++) a += feat[j] * wr[(long)j * H];
            hid[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float a = b2[c];
            const float *wr = W2 + (long)c;
            for (int u = 0; u < H; u++) a += hid[u] * wr[(long)u * C];
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```