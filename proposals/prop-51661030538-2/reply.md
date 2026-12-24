```hypothesis
Family: label-sigfeat — a small set of hand-crafted signal features (spike second-difference magnitudes,
best level-shift split, residual statistics after subtracting the dominant DFT sinusoid, roughness,
dominant frequency) fed to a small standardized MLP, exported as a fixed-width float feature model.
Why: the anomalies are physically structured (±8sd spike, +6sd level shift, frequency change on smooth
64-sample sinusoids with scale-2 noise), so direct residual/change-point statistics should separate
classes far better than 64 generic per-byte tables, while using only 10 features at inference.
Positive result: dev accuracy above label-linear. Negative result: dev accuracy at or below label-linear,
or no better than the ~0.895 majority floor, would show the features do not capture the anomalies.
Hyperparameters are fixed constants (no tuning done), training is seeded and single-threaded.
```

```python
"""label-sigfeat: sinusoid-fit residual / change-point signal features + small MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, stdlib+numpy)
Features per 64-byte window (bytes used raw): two largest |x[i]-(x[i-1]+x[i+1])/2| (spike),
two largest |mean(x[:t])-mean(x[t:])| over t=8..56 (level shift), std and max|.| of the residual
after subtracting the dominant DFT sinusoid (k=1..20), std of residual in each half (freq change),
dominant k, mean |diff(x)| (roughness). Features standardized by train stats, then an H-unit ReLU
MLP with class-weighted softmax cross-entropy (Adam, fixed seed).
Weights format: int32 magic 0x52534944, nf, H, C; float32 mu[nf], sd[nf]; float32 W1[nf*W], b1[W]
(W = H, or C for linear); if H: float32 W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NF, H = 10, 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 60
MAGIC = 0x52534944


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    x = X.astype(np.float64)
    # spike: second-order residual
    s = x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) * 0.5
    sa = np.abs(s)
    p = np.partition(sa, -2, axis=1)
    f1, f2 = p[:, -1], p[:, -2]
    # level shift: best split t in 8..56
    cs = np.cumsum(x, axis=1)
    ts = np.arange(8, d - 7)
    left = cs[:, ts - 1] / ts
    right = (cs[:, d - 1][:, None] - cs[:, ts - 1]) / (d - ts)
    dt = np.abs(left - right)
    p2 = np.partition(dt, -2, axis=1)
    f3, f4 = p2[:, -1], p2[:, -2]
    # dominant DFT frequency and residual stats
    ks = np.arange(1, 21)
    ang = 2.0 * np.pi * np.outer(ks, np.arange(d)) / d
    A = x @ np.sin(ang).T
    B = x @ np.cos(ang).T
    P = A * A + B * B
    kb = P.argmax(axis=1)
    a = A[np.arange(n), kb]
    b = B[np.arange(n), kb]
    kk = (kb + 1).astype(np.float64)
    ang2 = 2.0 * np.pi * np.outer(kk, np.arange(d)) / d
    r = x - (a[:, None] * np.sin(ang2) + b[:, None] * np.cos(ang2)) / 32.0
    f5 = r.std(axis=1)
    f6 = np.abs(r).max(axis=1)
    f7 = r[:, :32].std(axis=1)
    f8 = r[:, 32:].std(axis=1)
    f9 = kk
    f10 = np.abs(np.diff(x, axis=1)).mean(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    # class weights to balance the ~10% positives
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = np.where(cnt > 0, (n / C) / np.maximum(cnt, 1.0), 1.0)
    cw = (cw / cw.mean()).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            Pq = np.exp(S)
            Pq /= Pq.sum(axis=1, keepdims=True)
            Pq[np.arange(len(yy)), yy] -= 1.0
            Pq *= cw[yy][:, None]
            Pq = (Pq / len(yy)).astype(np.float32)
            gh = (Pq @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ Pq + L2 * W2, Pq.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 10 signal features per 64-byte record (see train.py), standardizes, runs the
 * stored MLP, writes one byte (argmax class, first max wins) per record. N=0 reads nothing. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 10
#define MAGIC 0x52534944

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

/* features for one d-byte record, mirroring train.py */
static void feats(const unsigned char *xb, int d, float *F) {
    double x[512];
    for (int i = 0; i < d; i++) x[i] = (double)xb[i];
    /* spikes */
    double b1 = 0.0, b2 = 0.0;
    for (int i = 1; i < d - 1; i++) {
        double v = fabs(x[i] - (x[i - 1] + x[i + 1]) * 0.5);
        if (v > b1) { b2 = b1; b1 = v; } else if (v > b2) b2 = v;
    }
    F[0] = (float)b1; F[1] = (float)b2;
    /* level shift */
    double csum[512]; csum[0] = x[0];
    for (int i = 1; i < d; i++) csum[i] = csum[i - 1] + x[i];
    double s1 = 0.0, s2 = 0.0;
    for (int t = 8; t <= d - 8; t++) {
        double lm = csum[t - 1] / t;
        double rm = (csum[d - 1] - csum[t - 1]) / (d - t);
        double v = fabs(lm - rm);
        if (v > s1) { s2 = s1; s1 = v; } else if (v > s2) s2 = v;
    }
    F[2] = (float)s1; F[3] = (float)s2;
    /* dominant DFT sinusoid (k = 1..20) and residual stats */
    int kb = 1; double bestp = -1.0, ba = 0.0, bb = 0.0;
    for (int k = 1; k <= 20; k++) {
        double A = 0.0, B = 0.0;
        for (int i = 0; i < d; i++) {
            double th = 2.0 * M_PI * k * i / d;
            A += x[i] * sin(th); B += x[i] * cos(th);
        }
        double p = A * A + B * B;
        if (p > bestp) { bestp = p; kb = k; ba = A; bb = B; }
    }
    double ss = 0.0, ssq = 0.0, mx = 0.0;
    double s1h = 0.0, s1hq = 0.0, s2h = 0.0, s2hq = 0.0, rough = 0.0;
    int h1 = d / 2;
    for (int i = 0; i < d; i++) {
        double th = 2.0 * M_PI * kb * i / d;
        double r = x[i] - (ba * sin(th) + bb * cos(th)) / 32.0;
        ss += r; ssq += r * r;
        if (fabs(r) > mx) mx = fabs(r);
        if (i < h1) { s1h += r; s1hq += r * r; }
        else { s2h += r; s2hq += r * r; }
        if (i > 0) rough += fabs(x[i] - x[i - 1]);
    }
    double m = ss / d, v = ssq / d - m * m;
    F[4] = (float)sqrt(v > 0 ? v : 0);
    F[5] = (float)mx;
    double m1 = s1h / h1, v1 = s1hq / h1 - m1 * m1;
    double m2 = s2h / (d - h1), v2 = s2hq / (d - h1) - m2 * m2;
    F[6] = (float)sqrt(v1 > 0 ? v1 : 0);
    F[7] = (float)sqrt(v2 > 0 ? v2 : 0);
    F[8] = (float)kb;
    F[9] = (float)(rough / (d - 1));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nfh, H, C;
    memcpy(&magic, wb, 4); memcpy(&nfh, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != MAGIC || nfh != NF || H < 1 || H > 256 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long W = H;
    long expect = 16 + 4L * (NF + NF + NF * W + W + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF;
    const float *W1 = sd + NF;
    const float *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float F[NF], hid[256], sc[256];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        feats(r, 64, F);
        for (int j = 0; j < NF; j++) F[j] = (F[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1.0f);
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < NF; j++) a += F[j] * W1[(long)j * H + u];
            hid[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * W2[(long)u * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```