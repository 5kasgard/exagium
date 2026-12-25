```hypothesis
Family: label-sigfeat — hand-crafted signal features + small MLP, for byte-window label tasks.
The three anomaly types (spike, level shift, frequency change) are simple waveform events, not diffuse
statistical patterns, so engineered features (jump sizes, second differences, half-window mean/std/roughness,
zero-crossing rate) should separate them far better than a per-byte linear table, which must learn the
temporal structure from scratch with one weight per (position,byte).
Trained as a 10->8->2 ReLU MLP with Adam on standardized features; deterministic seed, numpy only.
Result that would show it does not: dev accuracy at or below label-linear's, or if it matches, higher
per-item cost without an accuracy gain.
```
```python
"""Signal-feature MLP for byte-window label tasks (family label-sigfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (bytes mapped to floats x = b*8/255 - 4):
  mean|d1|, max|d1|, max|d2|, std(x), mean2nd-mean1st, mean|d1| first half, mean|d1| second half,
  std first half, std second half, zero-crossing count of d1.
Standardized with train stats, then a ReLU MLP (10 -> H -> C), Adam lr 3e-3, minibatch 64.
Weights file: int32 magic 0x46454C31, d, F, H, C; float32 mu[F], inv_sd[F]; W1[F][H], b1[H], W2[H][C], b2[C].
"""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: int array (n, d) of bytes
    n, d = X.shape
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = x[:, 1:] - x[:, :-1]
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    h = d // 2
    f = np.empty((n, 10), np.float64)
    f[:, 0] = np.abs(d1).mean(1)
    f[:, 1] = np.abs(d1).max(1)
    f[:, 2] = np.abs(d2).max(1)
    f[:, 3] = x.std(1)
    f[:, 4] = x[:, h:].mean(1) - x[:, :h].mean(1)
    f[:, 5] = np.abs(d1[:, :h - 1]).mean(1)
    f[:, 6] = np.abs(d1[:, h:]).mean(1)
    f[:, 7] = x[:, :h].std(1)
    f[:, 8] = x[:, h:].std(1)
    f[:, 9] = (np.sign(d1[:, 1:]) != np.sign(d1[:, :-1])).sum(1).astype(np.float64)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = X.shape[1]
    rng = np.random.default_rng(SEED)
    feats = features(X)
    mu = feats.mean(0)
    sd = feats.std(0)
    sd[sd == 0] = 1.0
    Z = ((feats - mu) / sd).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(Z)
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(hact @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, 10, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Signal-feature MLP for byte-window label tasks: ./infer weights.bin in.rec N
 * Features (see train.py), standardized, then a ReLU MLP; output byte = argmax class (first max wins).
 * Format: int32 magic 0x46454C31, d, F, H, C; float32 mu[F], inv_sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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

static double fabs_(double v) { return v < 0 ? -v : v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d < 3 || F != 10 || H < 1 || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5);
    const float *invsd = mu + F;
    const float *W1 = invsd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int h = d / 2;
        double s1 = 0, s2 = 0, sq1 = 0, sq2 = 0;
        for (int j = 0; j < h; j++) { double v = xi[j] * (8.0 / 255.0) - 4.0; s1 += v; sq1 += v * v; }
        for (int j = h; j < d; j++) { double v = xi[j] * (8.0 / 255.0) - 4.0; s2 += v; sq2 += v * v; }
        double m1 = s1 / h, m2 = s2 / (d - h);
        double v1 = sq1 / h - m1 * m1, v2 = sq2 / (d - h) - m2 * m2;
        if (v1 < 0) v1 = 0; if (v2 < 0) v2 = 0;
        double maxa1 = 0, maxa2 = 0, sum1 = 0, cnt = 0;
        double prev = xi[0] * (8.0 / 255.0) - 4.0, prevm = prev;
        for (int j = 1; j < d; j++) {
            double cur = xi[j] * (8.0 / 255.0) - 4.0;
            double a1 = fabs_(cur - prev);
            if (j < h) { sum1 += a1; if (a1 > maxa1) maxa1 = a1; }
            else if (a1 > maxa2) maxa2 = a1;
            if (j >= 2) {
                double a2 = fabs_(cur - 2.0 * prev + prevm);
                if (a2 > maxa2) maxa2 = a2;
            }
            if ((cur - prev) * (prev - prevm) < 0) cnt += 1.0;
            prevm = prev; prev = cur;
        }
        double allsum = sum1 + 0.0; /* recompute full mean|d1| separately */
        double tot = 0;
        prev = xi[0] * (8.0 / 255.0) - 4.0;
        for (int j = 1; j < d; j++) {
            double cur = xi[j] * (8.0 / 255.0) - 4.0;
            tot += fabs_(cur - prev); prev = cur;
        }
        (void)allsum;
        double allm = tot / (d - 1);
        double allmean = (s1 + s2) / d;
        double allsq = sq1 + sq2;
        /* recompute full variance exactly */
        double var = 0; prev = 0;
        for (int j = 0; j < d; j++) {
            double v = xi[j] * (8.0 / 255.0) - 4.0;
            var += (v - allmean) * (v - allmean);
        }
        var /= d; if (var < 0) var = 0;
        fv[0] = allm;
        fv[1] = maxa1 > maxa2 ? maxa1 : maxa2;
        fv[2] = maxa2;
        fv[3] = var > 0 ? var : 0; /* std below */
        fv[4] = m2 - m1;
        fv[5] = h > 1 ? sum1 / (h - 1) : 0;
        fv[6] = (d - h) > 1 ? (tot - sum1) / (d - h - 1) : 0;
        fv[7] = v1 > 0 ? sqrt(v1) : 0;
        fv[8] = v2 > 0 ? sqrt(v2) : 0;
        fv[9] = cnt;
        { double s = 0; for (int j = 0; j < F; j++) s += fv[j]; (void)s; }
        fv[3] = sqrt(fv[3]);
        for (int j = 0; j < F; j++) fv[j] = (fv[j] - (double)mu[j]) * (double)invsd[j];
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += fv[j] * (double)W1[(long)j * H + u];
            hid[u] = a > 0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```