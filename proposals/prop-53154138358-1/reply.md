```hypothesis
Family: label-anomstat (statistical feature extractor + small MLP).
Why: The anomalies are global (level shift), local (spike), or structural (frequency change). Hand-crafted statistical features (mean, std, min, max, median, max-deviation, spike fractions, first-difference stats, zero-crossings, autocorrelations) capture these explicitly with only 13 features. A tiny MLP (H=16) on top adds non-linearity for interactions. This should beat per-position linear models on accuracy while being far faster (13 features vs 64*256 lookups).
Failure: If dev accuracy <= label-linear (once implemented) or inference cost exceeds ~5000 instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4D4F4E41  # 'ANOM' little-endian
FEAT_D = 13

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, FEAT_D), dtype=np.float32)
    xf = X.astype(np.float32)
    for i in range(n):
        w = xf[i]
        mu = w.mean()
        sd = w.std()
        if sd == 0: sd = 1.0
        mn, mx = w.min(), w.max()
        med = np.median(w)
        dev = np.abs(w - med).max()
        hi = (w > med + 3*sd).mean()
        lo = (w < med - 3*sd).mean()
        diff = w[1:] - w[:-1]
        mdiff = np.abs(diff).mean()
        sdiff = diff.std()
        zc = ((diff[:-1] * diff[1:]) < 0).sum() / 62.0
        ac1 = np.corrcoef(w[:-1], w[1:])[0,1] if sd>0 else 0.0
        ac2 = np.corrcoef(w[:-2], w[2:])[0,1] if sd>0 else 0.0
        f[i] = [mu, sd, mn, mx, med, dev, hi, lo, mdiff, sdiff, zc, ac1, ac2]
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = compute_features(X)
    # normalize features on training set
    fmu = F.mean(axis=0)
    fsd = F.std(axis=0)
    fsd[fsd == 0] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # pack weights
    out = struct.pack("<4i", MAGIC, FEAT_D, H, C)
    out += fmu.astype("<f4").tobytes()
    out += fsd.astype("<f4").tobytes()
    if H:
        out += params[0].astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
        out += params[2].astype("<f4").tobytes()
        out += params[3].astype("<f4").tobytes()
    else:
        out += params[0].astype("<f4").tobytes()
        out += params[1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static int cmp_f(const void *a, const void *b) {
    float fa = *(const float*)a, fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4F4E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 13 || C != 2 || H < 0 || H > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + (H ? (long)d * H + H + (long)H * C + C : (long)d * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *fmu = (const float *)(hd + 4);
    const float *fsd = fmu + d;
    const float *W1 = fsd + d, *b1 = W1 + (long)d * (H ? H : C);
    const float *W2 = b1 + (H ? H : C), *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[13], norm[13], hidden[64], scores[2];
    float wbuf[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) wbuf[j] = (float)xi[j];
        float mu = 0, sd = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) { float v = wbuf[j]; mu += v; if (v < mn) mn = v; if (v > mx) mx = v; }
        mu /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = wbuf[j] - mu; sd += d * d; }
        sd = sqrtf(sd / 64.0f); if (sd == 0) sd = 1.0f;
        memcpy(feat, wbuf, 64 * sizeof(float));
        qsort(feat, 64, sizeof(float), cmp_f);
        float med = (feat[31] + feat[32]) * 0.5f;
        float maxdev = 0;
        for (int j = 0; j < 64; j++) { float d = fabsf(wbuf[j] - med); if (d > maxdev) maxdev = d; }
        int hi = 0, lo = 0;
        for (int j = 0; j < 64; j++) {
            if (wbuf[j] > med + 3*sd) hi++;
            if (wbuf[j] < med - 3*sd) lo++;
        }
        float mdiff = 0, sdiff = 0, zc = 0;
        float diff[63];
        for (int j = 0; j < 63; j++) { diff[j] = wbuf[j+1] - wbuf[j]; mdiff += fabsf(diff[j]); }
        mdiff /= 63.0f;
        for (int j = 0; j < 63; j++) { float d = diff[j] - mdiff; sdiff += d * d; }
        sdiff = sqrtf(sdiff / 63.0f);
        for (int j = 0; j < 62; j++) if (diff[j] * diff[j+1] < 0) zc++;
        zc /= 62.0f;
        float ac1 = 0, ac2 = 0;
        if (sd > 0) {
            float num1 = 0, num2 = 0;
            for (int j = 0; j < 63; j++) num1 += (wbuf[j] - mu) * (wbuf[j+1] - mu);
            for (int j = 0; j < 62; j++) num2 += (wbuf[j] - mu) * (wbuf[j+2] - mu);
            ac1 = num1 / (63 * sd * sd);
            ac2 = num2 / (62 * sd * sd);
        }
        float raw[13] = {mu, sd, mn, mx, med, maxdev, hi/64.0f, lo/64.0f, mdiff, sdiff, zc, ac1, ac2};
        for (int j = 0; j < 13; j++) norm[j] = (raw[j] - fmu[j]) / fsd[j];
        if (H) {
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int j = 0; j < 13; j++) sum += norm[j] * W1[(long)j * H + u];
                hidden[u] = sum > 0 ? sum : 0;
            }
            for (int c = 0; c < 2; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * 2 + c];
                scores[c] = sum;
            }
        } else {
            for (int c = 0; c < 2; c++) {
                float sum = b1[c];
                for (int j = 0; j < 13; j++) sum += norm[j] * W1[(long)j * 2 + c];
                scores[c] = sum;
            }
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```