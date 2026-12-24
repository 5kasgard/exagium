```hypothesis
Family: label-featmlp — a small MLP over handcrafted time-series features, distilled into a self-contained weights file (MAGIC_FML1).
Rationale: the three anomaly types have direct feature signatures — spikes show up in first differences, level shifts in the half-mean difference, and frequency changes in sample-level dynamics — while raw-byte linear/table models must learn positional shift structure from scratch. A 2-layer MLP on [raw v, diff, half-shift] with class weighting should beat label-linear on dev accuracy at similar or lower per-item cost (infer is O(d), no 256-entry tables).
Failure signal: if dev accuracy of featmlp is <= label-linear's on this card, the injected-anomaly signatures are not captured by these features, and the family should be dropped for this task.
Determinism: fixed seed, single-threaded numpy, byte-identical weights on retrain; infer.c validates the weights size and never reads past buffers.
```
```python
"""label-featmlp: 2-layer MLP over handcrafted window features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (d = card bytes, here 64): v[i] = x*8/255-4 (d), d1[i]=v[i]-v[i-1] (d-1),
shift = mean(v[d/2:]) - mean(v[:d/2]) (1). Features z-scored by train stats. MLP: k -> H ReLU -> C,
Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)), class weights 1/freq.
Weights: int32 magic 0x464D4C31, d, H, C; float32 mu[k], sd[k], W1[k][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464D4C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    half = d // 2
    shift = (v[:, half:].mean(axis=1) - v[:, :half].mean(axis=1))[:, None]
    return np.concatenate([v, d1, shift], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, k = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)], dtype=np.float64)
    sw = cw[y].astype(np.float32)
    sw /= sw.mean()
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            P /= ww.sum()
            g = P.astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v2 = state[i]
                m *= 0.9; m += 0.1 * gr
                v2 *= 0.999; v2 += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, X.shape[1], H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featmlp: ./infer weights.bin in.rec N
 * Features (must match train.py exactly): v[i]=x*8/255-4 (d), d1[i]=v[i]-v[i-1] (d-1),
 * shift = mean(v[d/2:]) - mean(v[:d/2]); z-scored by stored mu/sd; MLP k->H ReLU->C.
 * Format: int32 magic 0x464D4C31, d, H, C; float32 mu[k], sd[k], W1[k][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, H, C;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x464D4C31 || d < 2 || H < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long k = (long)d + (d - 1) + 1;
    if (nw != 16 + 4L * (2 * k + (long)k * H + H + (long)H * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + k;
    const float *W1 = sd + k, *b1 = W1 + (long)k * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * k), *hbuf = malloc(sizeof(float) * H), *s = malloc(sizeof(float) * C);
    long half = d / 2;
    for (long i = 0; i < N; i++) {
        uint32_t rk; const unsigned char *xi = next_rec(x, nx, &pos, &rk);
        if ((long)rk != d) { fprintf(stderr, "item %ld is %u bytes, not %ld\n", i, rk, d); return 3; }
        double v[256]; if (d > 256) { fprintf(stderr, "d too large\n"); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < half; j++) m1 += v[j];
        for (int j = half; j < d; j++) m2 += v[j];
        m1 /= half; m2 /= (double)(d - half);
        for (int j = 0; j < d; j++) z[j] = (float)((v[j] - (double)mu[j]) / (double)sd[j]);
        for (int j = 1; j < d; j++) z[d + j - 1] = (float)((v[j] - v[j - 1] - (double)mu[d + j - 1]) / (double)sd[d + j - 1]);
        z[k - 1] = (float)((m2 - m1 - (double)mu[k - 1]) / (double)sd[k - 1]);
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *w = W1 + (long)u;
            for (long j = 0; j < k; j++) a += (double)z[j] * (double)w[j * H];
            hbuf[u] = (float)(a > 0.0 ? a : 0.0);
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            for (int u = 0; u < H; u++) a += (double)hbuf[u] * (double)W2[(long)u * C + c];
            s[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```