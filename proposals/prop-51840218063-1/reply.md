```hypothesis
Family: label-resid ("residual-shape" detector). Instead of raw bytes, each window is decoded to samples, its smooth component is removed by projecting onto the K lowest-order DCT-II basis vectors (sinusoids are smooth; a 64-sample noisy sinusoid is well explained by a few low-frequency coefficients), and the classifier sees the signed residual r, |r|, and four scalar residual stats (max|r|, mean|r|, std(r), smooth range). Spikes give one huge |r|, level shifts give a residual ramp, frequency changes inflate std(r) — all far more separable than raw bytes. A small standardized MLP on these ~134 features is trained in Python; infer.c recomputes the identical linear projection (stored as a K×64 matrix) plus the MLP. Failure mode: if the dev accuracy does not exceed label-linear (or the runner records lower accuracy / reproduce mismatch), the residual features add nothing over the linear table and the family is rejected.
```

```python
"""label-resid: residual-shape anomaly classifier for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 7, single thread)
Pipeline: decode bytes -> project onto K lowest DCT-II basis rows -> residual features (r, |r|,
max|r|, mean|r|, std(r), smooth range) -> standardize -> small ReLU MLP (Adam, fixed seed).
weights.bin: int32 magic 0x52534944, d, K, F, H, C; float32 B[K][d], mu[F], inv[F],
W1[F][W], b1[W], and if H>0 W2[H][C], b2[C]  (W = H, or C for a linear head)."""
import json, math, struct, sys

import numpy as np

SEED, K, H = 7, 6, 24
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(d, K):
    n = np.arange(d)
    B = np.zeros((K, d))
    for k in range(K):
        c = math.sqrt(1.0 / d) if k == 0 else math.sqrt(2.0 / d)
        B[k] = c * np.cos(np.pi * (2 * n + 1) * k / (2 * d))
    return B


def features(Y, B):
    s = Y @ B.T
    smooth = s @ B
    r = Y - smooth
    a = np.abs(r)
    extra = np.stack([a.max(1), a.mean(1), r.std(1), smooth.max(1) - smooth.min(1)], axis=1)
    return np.concatenate([r, a, extra], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    B = dct_basis(d, K)
    F0 = features(Y, B)
    n, F = F0.shape
    mu = F0.mean(0)
    sd = F0.std(0)
    sd[sd == 0] = 1.0
    Z = ((F0 - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = S * hmask
            S2 = h @ W2 + b2
            S2 = S2 - S2.max(axis=1, keepdims=True)
            P = np.exp(S2)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<6i", 0x52534944, d, K, F, H, C)
    out += B.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the DCT residual features from train.py and runs the small MLP.
 * weights.bin: int32 magic 0x52534944, d, K, F, H, C; float32 B[K][d], mu[F], inv[F],
 * W1[F][W], b1[W], and if H>0 W2[H][C], b2[C].  Output: one byte per record (argmax class). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x52534944) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], H = hd[4], C = hd[5];
    if (d < 1 || K < 1 || K > d || F < 1 || C < 1 || C > 256 || H < 0 || H > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long W = H ? H : C;
    long need = 24 + 4L * ((long)K * d + 2L * F + (long)F * W + W + (H ? (long)H * C + C : 0));
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *B = (const float *)(hd + 6);
    const float *mu = B + (long)K * d, *inv = mu + F;
    const float *W1 = inv + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *yv = malloc(sizeof(float) * d);
    float *rv = malloc(sizeof(float) * d);
    float *av = malloc(sizeof(float) * d);
    float *s = malloc(sizeof(float) * K);
    float *feat = malloc(sizeof(float) * F);
    float *hid = malloc(sizeof(float) * (H ? H : 1));
    float *sc = malloc(sizeof(float) * C);
    if (!yv || !rv || !av || !s || !feat || !hid || !sc) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) yv[j] = (float)xi[j] * (8.0f / 255.0f) - 4.0f;
        for (int q = 0; q < K; q++) {
            float acc = 0.0f;
            const float *bq = B + (long)q * d;
            for (int j = 0; j < d; j++) acc += bq[j] * yv[j];
            s[q] = acc;
        }
        for (int j = 0; j < d; j++) {
            float acc = 0.0f;
            for (int q = 0; q < K; q++) acc += B[(long)q * d + j] * s[q];
            rv[j] = yv[j] - acc;
            av[j] = rv[j] > 0.0f ? rv[j] : -rv[j];
        }
        float amax = av[0], asum = 0.0f, rsum = 0.0f, rsq = 0.0f, smin = s[0], smax = s[0];
        for (int j = 0; j < d; j++) {
            if (av[j] > amax) amax = av[j];
            asum += av[j];
            rsum += rv[j];
            rsq += rv[j] * rv[j];
            if (s[j] < smin) smin = s[j];
            if (s[j] > smax) smax = s[j];
        }
        float rm = rsum / d;
        float rstd = rsq / d - rm * rm;
        if (rstd < 0.0f) rstd = 0.0f;
        for (int j = 0; j < d; j++) feat[j] = rv[j];
        for (int j = 0; j < d; j++) feat[d + j] = av[j];
        feat[2 * d] = amax;
        feat[2 * d + 1] = asum / d;
        feat[2 * d + 2] = rstd;
        feat[2 * d + 3] = smax - smin;
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mu[f]) * inv[f];
        if (H) {
            for (int u = 0; u < H; u++) {
                float a = b1[u];
                const float *w = W1 + (long)u;
                for (int f = 0; f < F; f++) a += w[(long)f * H] * feat[f];
                hid[u] = a > 0.0f ? a : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float a = b2[c];
                const float *w = W2 + (long)c;
                for (int u = 0; u < H; u++) a += w[(long)u * C] * hid[u];
                sc[c] = a;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float a = b1[c];
                const float *w = W1 + (long)c;
                for (int f = 0; f < F; f++) a += w[(long)f * C] * feat[f];
                sc[c] = a;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```