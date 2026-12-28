```hypothesis
Family: "anofeat-mlp" — a hand-crafted anomaly-feature MLP. Each 64-byte window is mapped in C to ~29 cheap,
interpretable features designed for the three injected anomaly types (spike: max deviation from a 7-sample
moving mean; level shift: 8 block means/stds; frequency change: normalized autocorrelation at lags 4..21),
plus global stats (mean/std, first/second differences). A small standardized ReLU MLP (29→24→2) classifies them.
The transform is O(64) per item and the MLP is ~1500 MACs, so cost should be near label-linear (~2500 ins/item)
while accuracy should approach the ~0.98 feature-MLP frontier, since these features isolate exactly the injected
defects. If dev accuracy is <= label-linear (0.9595) at similar cost, or the features cost more than 10088
ins/item without beating 0.9805, the hypothesis fails. Risk: float64 train / float infer mismatch — mitigated
by standardizing features with stored train mu/sd.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (29): mean, std, mean|d1|, max|d1|, std(d1), max|d2|, 8 block means, 8 block stds,
max deviation from 7-sample moving mean, normalized autocorrelation at lags 4,6,8,12,16,21.
Weights: int32 magic 0x41464C31, nf, H, C; float32 mu[nf], sd[nf], W1[nf][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41464C31
LAGS = (4, 6, 8, 12, 16, 21)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    B = v.reshape(n, 8, 8)
    cs = np.zeros((n, 65))
    cs[:, 1:] = np.cumsum(v, axis=1)
    js = np.arange(64)
    lo = np.maximum(js - 3, 0)
    hi = np.minimum(js + 3, 63)
    mov = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    vm = v - v.mean(axis=1, keepdims=True)
    var = (vm * vm).mean(axis=1)
    cols = [v.mean(1), v.std(1), np.abs(d1).mean(1), np.abs(d1).max(1), d1.std(1), np.abs(d2).max(1),
            B.mean(2), B.std(2), np.abs(v - mov).max(1)]
    for L in LAGS:
        cols.append((vm[:, :64 - L] * vm[:, L:]).mean(1) / (var + 1e-9))
    return np.concatenate([c[:, None] if c.ndim == 1 else c for c in cols], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).astype(np.float64)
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
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<4i", MAGIC, nf, H, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp: ./infer weights.bin in.rec N
 * Computes 29 hand-crafted features per 64-byte window (see train.py), standardizes with stored
 * train mu/sd, runs a small ReLU MLP, writes one class byte per record. */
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

static const int LAGS[6] = {4, 6, 8, 12, 16, 21};
#define NF 29

static void features(const unsigned char *x, double *f) {
    double v[64], d1[63], d2[62], cs[65];
    for (int j = 0; j < 64; j++) v[j] = x[j] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int j = 0; j < 64; j++) mean += v[j];
    mean /= 64.0;
    double var = 0.0;
    for (int j = 0; j < 64; j++) { double e = v[j] - mean; var += e * e; }
    var /= 64.0;
    f[0] = mean; f[1] = sqrt(var);
    for (int j = 0; j < 63; j++) d1[j] = v[j + 1] - v[j];
    double ma = 0.0, mx = 0.0, va = 0.0;
    for (int j = 0; j < 63; j++) { double a = d1[j] < 0 ? -d1[j] : d1[j]; ma += a; if (a > mx) mx = a; va += d1[j] * d1[j]; }
    f[2] = ma / 63.0; f[3] = mx; f[4] = sqrt(va / 63.0 - (ma / 63.0) * (ma / 63.0));
    double m2 = 0.0;
    for (int j = 0; j < 62; j++) { d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j]; double a = d2[j] < 0 ? -d2[j] : d2[j]; if (a > m2) m2 = a; }
    f[5] = m2;
    for (int b = 0; b < 8; b++) {
        double bm = 0.0;
        for (int j = 0; j < 8; j++) bm += v[b * 8 + j];
        bm /= 8.0;
        double bs = 0.0;
        for (int j = 0; j < 8; j++) { double e = v[b * 8 + j] - bm; bs += e * e; }
        f[6 + b] = bm; f[14 + b] = sqrt(bs / 8.0);
    }
    cs[0] = 0.0;
    for (int j = 0; j < 64; j++) cs[j + 1] = cs[j] + v[j];
    double sp = 0.0;
    for (int j = 0; j < 64; j++) {
        int lo = j - 3 < 0 ? 0 : j - 3, hi = j + 3 > 63 ? 63 : j + 3;
        double mov = (cs[hi + 1] - cs[lo]) / (double)(hi - lo + 1);
        double a = v[j] - mov; if (a < 0) a = -a;
        if (a > sp) sp = a;
    }
    f[22] = sp;
    for (int L = 0; L < 6; L++) {
        int lag = LAGS[L];
        double c = 0.0;
        for (int j = 0; j < 64 - lag; j++) c += (v[j] - mean) * (v[j + lag] - mean);
        c /= 64.0 * (var + 1e-9);
        f[23 + L] = c;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "\x31\x4c\x46\x41", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24);
    int32_t H = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24);
    int32_t C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24);
    if (nf != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (nf + nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    float h[64]; /* H <= 64 */
    if (H > 64) { fprintf(stderr, "bad H\n"); return 3; }
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < NF; j++) f[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < NF; j++) a += (float)f[j] * w[(long)j * H];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        float s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) { s0 += h[u] * W2[(long)u * C]; s1 += h[u] * W2[(long)u * C + 1]; }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```