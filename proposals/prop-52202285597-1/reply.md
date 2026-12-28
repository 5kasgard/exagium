```hypothesis
Family: label-statfeat — a handcrafted statistical-feature MLP. Each 64-byte window is reduced to ~20 cheap
scalar features (mean, std, min/max, first/second-difference magnitude stats, quarter means/stds, lag-1
autocorrelation, robust deviation from median, quarter-mean range, second/first-diff ratio). These directly
code the three injected anomaly types: spikes -> max|d1|, max|x-med|; level shifts -> quarter-mean range;
frequency changes -> |d2| statistics and the d2/d1 ratio. A small ReLU MLP (H=16) on standardized features is
trained with Adam in Python; infer.c recomputes the features in one pass per item (~64 adds) plus a 20x16
matmul, so cost should land near a few thousand instructions per item — far below feat-mlp's 494k while
targeting its ~0.98 accuracy. Failure mode: if features miss the anomaly signature, dev accuracy stays near
the ~0.96 of raw-byte CNN/conv attempts or below label-linear's front point, showing the representation is
insufficient.
```

```python
"""label-statfeat: handcrafted statistical features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x53463131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    m = X.mean(1)
    sd = X.std(1)
    mn = X.min(1)
    mx = X.max(1)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(d1, axis=1)
    a1 = np.abs(d1).mean(1)
    mx1 = np.abs(d1).max(1)
    a2 = np.abs(d2).mean(1)
    mx2 = np.abs(d2).max(1)
    q = d // 4
    qm = np.stack([X[:, i * q:(i + 1) * q].mean(1) for i in range(4)], 1)
    qs = np.stack([X[:, i * q:(i + 1) * q].std(1) for i in range(4)], 1)
    xc = X - m[:, None]
    den = (xc * xc).sum(1)
    lag1 = (xc[:, :-1] * xc[:, 1:]).sum(1) / (den + 1e-12)
    med = np.median(X, 1)
    ax = np.abs(X - med[:, None])
    mxmed = ax.max(1)
    mamed = ax.mean(1)
    qrange = qm.max(1) - qm.min(1)
    ratio = a2 / (a1 + 1e-6)
    return np.stack([m, sd, mn, mx, a1, mx1, a2, mx2,
                     qm[:, 0], qm[:, 1], qm[:, 2], qm[:, 3],
                     qs[:, 0], qs[:, 1], qs[:, 2], qs[:, 3],
                     lag1, mxmed, mamed, qrange, ratio], 1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Ftr = feats(X)
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((Ftr - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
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
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53463131, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: statistical features + ReLU MLP. ./infer weights.bin in.rec N
 * Weights (from train.py): int32 magic 0x53463131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
 * Output: one record per input, one byte = argmax class (first max wins). */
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

#define MAXF 32
#define MAXH 64
#define MAXD 4096

static float feat[MAXF], hid[MAXH], sc[8];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x31 || wb[2] != 0x46 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > 8 ||
        nw != (size_t)(16 + 4L * (F + F + (long)F * H + H + (long)H * C + C))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8 || k > MAXD) { fprintf(stderr, "item %ld bad size %u\n", i, k); return 3; }
        int d = (int)k, q = d / 4;
        float m = 0, mn = 255, mx = 0;
        for (int j = 0; j < d; j++) { m += xi[j]; if (xi[j] < mn) mn = xi[j]; if (xi[j] > mx) mx = xi[j]; }
        m /= d;
        float var = 0;
        for (int j = 0; j < d; j++) { float t = xi[j] - m; var += t * t; }
        float s = sqrtf(var / d);
        float a1 = 0, mx1 = 0, a2 = 0, mx2 = 0;
        float prev1 = 0; int have1 = 0;
        for (int j = 0; j + 1 < d; j++) {
            float t = (float)xi[j + 1] - (float)xi[j];
            a1 += fabsf(t); if (fabsf(t) > mx1) mx1 = fabsf(t);
            if (have1) { float u = t - prev1; a2 += fabsf(u); if (fabsf(u) > mx2) mx2 = fabsf(u); }
            prev1 = t; have1 = 1;
        }
        a1 /= (d - 1); a2 /= (d - 2);
        float qm[4] = {0, 0, 0, 0}, qs[4] = {0, 0, 0, 0};
        for (int c = 0; c < 4; c++) {
            for (int j = c * q; j < (c + 1) * q; j++) qm[c] += xi[j];
            qm[c] /= q;
            for (int j = c * q; j < (c + 1) * q; j++) { float t = xi[j] - qm[c]; qs[c] += t * t; }
            qs[c] = sqrtf(qs[c] / q);
        }
        float num = 0;
        for (int j = 0; j + 1 < d; j++) { float t = xi[j] - m; num += t * (xi[j + 1] - m); }
        float lag1 = num / (var + 1e-12f);
        /* median via counting on byte values */
        int cnt[256]; memset(cnt, 0, sizeof(cnt));
        for (int j = 0; j < d; j++) cnt[xi[j]]++;
        int med = 0, acc = 0, half = (d + 1) / 2;
        for (int v = 0; v < 256; v++) { acc += cnt[v]; if (acc >= half) { med = v; break; } }
        float mxmed = 0, mamed = 0;
        for (int j = 0; j < d; j++) {
            float t = fabsf((float)xi[j] - med);
            if (t > mxmed) mxmed = t; mamed += t;
        }
        mamed /= d;
        float qrange = qm[0], qlo = qm[0];
        for (int c = 1; c < 4; c++) { if (qm[c] > qrange) qrange = qm[c]; if (qm[c] < qlo) qlo = qm[c]; }
        qrange -= qlo;
        float ratio = a2 / (a1 + 1e-6f);
        float raw[MAXF] = {m, s, mn, mx, a1, mx1, a2, mx2,
                           qm[0], qm[1], qm[2], qm[3],
                           qs[0], qs[1], qs[2], qs[3],
                           lag1, mxmed, mamed, qrange, ratio};
        if (F > 21) { fprintf(stderr, "bad weights F\n"); return 3; }
        for (int j = 0; j < F; j++) feat[j] = (raw[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            float t = b1[u];
            const float *w = W1 + (long)u * F;
            for (int j = 0; j < F; j++) t += feat[j] * w[j];
            hid[u] = t > 0.0f ? t : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float t = b2[c];
            const float *w = W2 + (long)c;
            for (int u = 0; u < H; u++) t += hid[u] * w[(long)u * C];
            sc[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```