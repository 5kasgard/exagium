```hypothesis
Family: label-featanom — a small ReLU network over 11 hand-crafted anomaly features computed from the decoded 64-sample window (largest / second-largest / mean absolute second difference = spike detector; mean |first difference| per half and their log ratio = frequency-change detector; first-half vs second-half mean gap = level-shift detector; plus overall std, range, offset, and a first/second-half second-difference asymmetry).
Why it should do well: the three injected anomaly types (spike, level shift, frequency change) are each nearly linearly separable in one or two of these features, while the base noisy sinusoid makes them small and stable; 11 inputs and 8 hidden units train deterministically in seconds and classify with a few hundred flops per item, far cheaper than any table scan over 64*256 entries.
Failure mode: if the checker shows dev accuracy at or below label-linear's, or features fail to separate the three anomaly types (e.g. frequency changes too subtle for the half-window diff ratio), the family does not work.
```

```python
"""label-featanom: 8-hidden-unit ReLU net over 11 hand-crafted anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Windows are decoded to samples v = x*8/255 - 4. Features (float64): max|d2|, mean|d2|,
2nd-largest|d2|, mean|d1|, |mean(v[h:]) - mean(v[:h])|, log(mean|d1|h: / mean|d1|:h),
std(v), range(v), |mean(v)|, mean|d2|h: - mean|d2|:h, max|d1|.
Weights: int32 magic 0x46414E31, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, EPOCHS = 8, 1, 3e-3, 1e-4, 64, 300
MAGIC = 0x46414E31  # "FAN1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = V.shape
    h = L // 2
    d1 = np.abs(np.diff(V, axis=1))
    d2raw = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    d2 = np.abs(d2raw)
    srt = np.sort(d2, axis=1)
    m1a, m2a = d1[:, :h].mean(1), d1[:, h:].mean(1)
    s1, s2 = d2[:, :h].mean(1), d2[:, h:].mean(1)
    return np.column_stack([
        d2.max(1), d2.mean(1), srt[:, -2], d1.mean(1),
        np.abs(V[:, h:].mean(1) - V[:, :h].mean(1)),
        np.log((m2a + 1e-9) / (m1a + 1e-9)),
        V.std(1), V.max(1) - V.min(1), np.abs(V.mean(1)),
        s2 - s1, d1.max(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hh = np.maximum(a, 0)
            S = hh @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hh.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom: ./infer weights.bin in.rec N
 * Reads weights (magic 0x46414E31, nf, H, C; float32 mu, sd, W1[nf*H], b1[H], W2[H*C], b2[C]),
 * recomputes the 11 anomaly features per 64-byte window, standardizes, runs the ReLU net,
 * writes one byte (argmax class, first max wins) per input record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11
#define MAGIC 0x46414E31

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

static void features(const unsigned char *x, int L, double *F) {
    double h = L / 2;
    double sum = 0, sumsq = 0, mn = 1e30, mx = -1e30;
    double sumL = 0, sumR = 0, a1max = 0, s1 = 0, s2 = 0;
    double md2 = 0, ma1 = 0, ma1L = 0, ma1R = 0;
    double best2 = 0, best1 = 0; /* two largest |d2| */
    for (int i = 0; i < L; i++) {
        double v = x[i] * (8.0 / 255.0) - 4.0;
        sum += v; sumsq += v * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
        if (i < h) sumL += v; else sumR += v;
    }
    for (int i = 0; i + 1 < L; i++) {
        double v0 = x[i] * (8.0 / 255.0) - 4.0, v1 = x[i + 1] * (8.0 / 255.0) - 4.0;
        double a = fabs(v1 - v0);
        ma1 += a; a1max = a > a1max ? a : a1max;
        if (i < h - 1 || (h >= 1 && i < h)) { if (i < h) ma1L += a; }
        if (i >= h) ma1R += a;
    }
    int nd1 = L - 1;
    ma1 /= nd1; ma1L = nd1 ? ma1L / h : 0; ma1R = (nd1 - h) > 0 ? ma1R / (nd1 - h) : 0;
    for (int i = 1; i + 1 < L; i++) {
        double v0 = x[i - 1] * (8.0 / 255.0) - 4.0, v1 = x[i] * (8.0 / 255.0) - 4.0, v2 = x[i + 1] * (8.0 / 255.0) - 4.0;
        double a = fabs(v2 - 2.0 * v1 + v0);
        md2 += a;
        if (i < h) s1 += a; else s2 += a;
        if (a > best1) { best2 = best1; best1 = a; } else if (a > best2) best2 = a;
    }
    int nd2 = L - 2;
    md2 /= nd2; s1 /= h; s2 = (nd2 - h) > 0 ? s2 / (nd2 - h) : 0;
    double mean = sum / L;
    double var = sumsq / L - mean * mean;
    if (var < 0) var = 0;
    F[0] = best1;
    F[1] = md2;
    F[2] = best2;
    F[3] = ma1;
    F[4] = fabs(sumR / (L - h) - sumL / h);
    F[5] = log((ma1R + 1e-9) / (ma1L + 1e-9));
    F[6] = sqrt(var);
    F[7] = mx - mn;
    F[8] = fabs(mean);
    F[9] = s2 - s1;
    F[10] = a1max;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    float hid[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        features(xi, (int)k, F);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += ((F[j] - mu[j]) / sd[j]) * W1[(long)j * H + u];
            hid[u] = a > 0.0f ? (float)a : 0.0f;
        }
        int best = 0;
        double bs = b2[0];
        for (int u = 0; u < H; u++) bs += hid[u] * W2[u];
        for (int c = 1; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * W2[(long)u * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```