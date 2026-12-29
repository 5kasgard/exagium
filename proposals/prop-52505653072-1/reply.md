```hypothesis
Family: label-afeat (anomaly-feature ridge/logistic). Hand-built temporal features for 64-sample windows — raw value, first difference, second difference, and deviation from a centered 5-sample rolling mean, each standardized per position — followed by a multinomial logistic head trained full-batch with Adam (deterministic, no RNG).
Why: spikes (±8 sd) blow up the rolling-mean-deviation features, level shifts show in first/second differences at the boundary, and frequency changes alter difference statistics; all are near-linearly separable after per-position standardization, unlike the global-z linear table which must learn position-wise weights from raw bytes through a softmax over 256 bins.
Cost: 256 dot-product features per item, single pass, cheaper than any hidden-layer model and comparable to label-linear's 64 table lookups.
Falsification: if dev accuracy of this family is ≤ label-linear's dev accuracy (or below the 0.895 majority floor), the feature set is not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-afeat: hand-crafted temporal anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per 64-byte window (raw byte scale): x[j]; dx[j]=x[j+1]-x[j]; d2[j]=x[j+2]-2x[j+1]+x[j];
m[j]=|x[j]-mean(x[j-2..j+2])| (clipped window). Each block of 64 standardized by train mean/sd.
Full-batch softmax regression, Adam, L2. Weights file:
int32 magic 0x31524541 ('AER1'), d, C, F; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    n, d = x.shape
    dx = np.zeros_like(x)
    dx[:, : d - 1] = x[:, 1:] - x[:, :-1]
    d2 = np.zeros_like(x)
    d2[:, : d - 2] = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    a = np.clip(np.arange(d) - 2, 0, d)
    b = np.clip(np.arange(d) + 3, 0, d)
    loc = (cs[:, b] - cs[:, a]) / (b - a)
    m = np.abs(x - loc)
    return np.concatenate([x, dx, d2, m], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(axis=0)
    sd = np.maximum(F.std(axis=0), 1e-6)
    Z = ((F - mu) / sd).astype(np.float64)
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31524541, X.shape[1], C, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-afeat infer: ./infer weights.bin in.rec N
 * Recomputes the same 4x64 temporal features as train.py, standardizes with stored mu/sd,
 * applies the linear softmax head, writes the argmax class byte per record. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31524541) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (d < 3 || C < 1 || C > 256 || F != 4 * d ||
        nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *f = malloc(sizeof(float) * F);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[64], cs[65];
        cs[0] = 0.0;
        for (int j = 0; j < d; j++) { v[j] = (double)xi[j]; cs[j + 1] = cs[j] + v[j]; }
        for (int j = 0; j < d; j++) f[j] = (float)v[j];
        for (int j = 0; j < d - 1; j++) f[d + j] = (float)(v[j + 1] - v[j]);
        f[2 * d - 1] = 0.0f;
        for (int j = 0; j < d - 2; j++) f[2 * d + j] = (float)(v[j + 2] - 2.0 * v[j + 1] + v[j]);
        f[3 * d - 1] = 0.0f; f[3 * d - 2] = 0.0f;
        for (int j = 0; j < d; j++) {
            int a = j - 2 < 0 ? 0 : j - 2;
            int e = j + 3 > d ? d : j + 3;
            double loc = (cs[e] - cs[a]) / (double)(e - a);
            f[3 * d + j] = (float)(v[j] - loc < 0 ? loc - v[j] : v[j] - loc);
        }
        for (int j = 0; j < F; j++) f[j] = (f[j] - mu[j]) / sd[j];
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < F; j++) acc += (double)f[j] * W[(long)j * C + c];
            s[c] = (float)acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        putchar(best);
    }
    return 0;
}
```