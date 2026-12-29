```hypothesis
Family: feat-mlp — a fixed, hand-crafted time-series feature extractor (dequantize bytes to x=b/255*8-4, then: robust spike score |x-med|/(1.4826*MAD), max second difference / MAD, half-mean gap, per-half 8-tone Goertzel spectral mass / dominant-frequency-bin differences, half-std ratio, signed half-mean) fed to a small one-hidden-layer ReLU MLP trained with weighted Adam, exported as float32 weights; infer.c recomputes the features and the forward pass in C.
Why: the anomalies are generative local events (a spike, a level shift, a frequency change) that are essentially invisible to a per-byte linear table: a spike shifts one byte, a level shift moves whole halves, a frequency change redistributes spectral mass — all need cross-position comparisons. Eight cheap deterministic features capture each mechanism directly, so a small MLP should separate classes far better than label-linear on 10%-positive windows, at similar per-item cost (O(d) arithmetic, a 64-element sort for the median).
Falsification: if dev accuracy of feat-mlp is not above label-linear's (or does not match it at lower ns/item), the engineered features are not capturing the injected anomaly types and the family should be dropped.
Tuning: hyperparameters (H, POSW, epochs) are fixed a priori; only training-data statistics (feature mean/sd) are estimated from train.in, so no dev peeking.
```
```python
"""feat-mlp: hand-crafted sinusoid-anomaly features + small ReLU MLP (new family).
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, single thread, deterministic)
Per 64-byte window (dequantized x = b/255*8 - 4), features:
  f1 robust spike score max|x-med|/(1.4826*MAD)
  f2 max |x[i] - (x[i-1]+x[i+1])/2| / (1.4826*MAD)
  f3 |mean(first half) - mean(second half)|
  f4 max |Q1-Q2| over 8 Goertzel tones (per-half normalized spectral mass)
  f5 |argmax Q1 - argmax Q2| (dominant tone bin change, first max wins)
  f6 |log( spectral energy half2 / half1 )|
  f7 |log( std half2 / std half1 )|
  f8 signed mean(first half) - mean(second half)
Standardized by training mean/sd, then one ReLU hidden layer, weighted softmax cross-entropy, Adam.
weights.bin: int32 magic 0x31464541, d, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, os, struct, sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS, POSW = 1, 16, 0.01, 1e-4, 128, 400, 3.0
K = 8  # Goertzel tones per half


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, d):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1) + 1e-9
    rm = 1.4826 * mad
    f1 = np.abs(x - med).max(axis=1) / rm
    d2 = x[:, 1:-1] - 0.5 * (x[:, :-2] + x[:, 2:])
    f2 = np.abs(d2).max(axis=1) / rm
    m1, m2 = x[:, :d // 2].mean(axis=1), x[:, d // 2:].mean(axis=1)
    f3 = np.abs(m1 - m2)
    h = d // 2
    t = np.arange(h, dtype=np.float64)
    A = 2.0 * np.pi * np.outer(np.arange(1, K + 1), t) / h
    cs, sn = np.cos(A), np.sin(A)
    P1 = (x[:, :h] @ cs.T) ** 2 + (x[:, :h] @ sn.T) ** 2
    P2 = (x[:, h:] @ cs.T) ** 2 + (x[:, h:] @ sn.T) ** 2
    Q1 = P1 / (P1.sum(axis=1, keepdims=True) + 1e-12)
    Q2 = P2 / (P2.sum(axis=1, keepdims=True) + 1e-12)
    f4 = np.abs(Q1 - Q2).max(axis=1)
    f5 = np.abs(np.argmax(Q1, axis=1) - np.argmax(Q2, axis=1)).astype(np.float64)
    f6 = np.abs(np.log((P2.sum(axis=1) + 1e-12) / (P1.sum(axis=1) + 1e-12)))
    s1 = x[:, :h].std(axis=1) + 1e-9
    s2 = x[:, h:].std(axis=1) + 1e-9
    f7 = np.abs(np.log(s2 / s1))
    f8 = m1 - m2
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = features(X, d)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0.0, math.sqrt(2.0 / nf), (nf, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0.0, math.sqrt(2.0 / H), (H, C))
    b2 = np.zeros(C)
    w = np.where(y == 1, POSW, 1.0)
    w = w / w.mean()
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0.0)
            S = hact @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P * (ww / ww.sum())[:, None]
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), hact.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W1, b1, W2, b2 = (p.astype(np.float64) for p in params)
    out = struct.pack("<5i", 0x31464541, d, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-mlp: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted features from train.py per window, standardizes, runs the ReLU MLP,
 * writes one byte (argmax class, first max wins) per input record. N = 0 is start-up only.
 * Format: int32 magic 0x31464541, d, nf, H, C; float32 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 8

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a - *(const double *)b;
    return x < 0 ? -1 : x > 0 ? 1 : 0;
}

static double median_of(double *tmp, int n) { /* tmp is modified */
    qsort(tmp, n, sizeof(double), cmpd);
    return n & 1 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw = 0, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31464541) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], H = hd[3], C = hd[4];
    if (d < 4 || d % 2 || nf < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int h = d / 2;
    double *xd = malloc(sizeof(double) * d);
    double *tmp = malloc(sizeof(double) * d);
    double *cs = malloc(sizeof(double) * K * h), *sn = malloc(sizeof(double) * K * h);
    for (int k = 0; k < K; k++)
        for (int i = 0; i < h; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / h;
            cs[k * h + i] = cos(a); sn[k * h + i] = sin(a);
        }
    double *P1 = malloc(sizeof(double) * K), *P2 = malloc(sizeof(double) * K);
    double *feat = malloc(sizeof(double) * nf);
    double *hid = malloc(sizeof(double) * H);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xd[j] = xi[j] * (8.0 / 255.0) - 4.0;
        memcpy(tmp, xd, sizeof(double) * d);
        double med = median_of(tmp, d);
        memcpy(tmp, xd, sizeof(double) * d);
        for (int j = 0; j < d; j++) tmp[j] = fabs(tmp[j] - med);
        double mad = median_of(tmp, d) + 1e-9, rm = 1.4826 * mad;
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0, f1 = 0, f2 = 0;
        for (int j = 0; j < h; j++) { m1 += xd[j]; m2 += xd[h + j]; }
        m1 /= h; m2 /= h;
        for (int j = 0; j < h; j++) {
            s1 += (xd[j] - m1) * (xd[j] - m1);
            s2 += (xd[h + j] - m2) * (xd[h + j] - m2);
            double e = fabs(xd[j] - med) / rm; if (e > f1) f1 = e;
            if (j > 0) {
                double e2 = fabs(xd[j] - 0.5 * (xd[j - 1] + xd[j + 1])) / rm;
                if (e2 > f2) f2 = e2;
            }
        }
        double e = fabs(xd[h] - 0.5 * (xd[h - 1] + xd[h + 1])) / rm; if (e > f2) f2 = e;
        s1 = sqrt(s1 / h) + 1e-9; s2 = sqrt(s2 / h) + 1e-9;
        double t1 = 0, t2 = 0;
        for (int q = 0; q < K; q++) {
            double pr = 0, pi = 0, qr = 0, qi = 0;
            for (int j = 0; j < h; j++) {
                pr += xd[j] * cs[q * h + j]; pi += xd[j] * sn[q * h + j];
                qr += xd[h + j] * cs[q * h + j]; qi += xd[h + j] * sn[q * h + j];
            }
            P1[q] = pr * pr + pi * pi; P2[q] = qr * qr + qi * qi;
            t1 += P1[q]; t2 += P2[q];
        }
        double f4 = 0; int a1 = 0, a2 = 0;
        for (int q = 0; q < K; q++) {
            double q1 = P1[q] / (t1 + 1e-12), q2 = P2[q] / (t2 + 1e-12);
            double df = fabs(q1 - q2); if (df > f4) f4 = df;
            if (q1 > q1[a1 - a1 + P1 - P1 + 0] ) {} /* no-op */
        }
        /* first-max-wins argmax */
        double best1 = P1[0], best2 = P2[0]; a1 = a2 = 0;
        for (int q = 1; q < K; q++) {
            if (P1[q] > best1) { best1 = P1[q]; a1 = q; }
            if (P2[q] > best2) { best2 = P2[q]; a2 = q; }
        }
        feat[0] = f1; feat[1] = f2; feat[2] = fabs(m1 - m2); feat[3] = f4;
        feat[4] = fabs((double)(a1 - a2));
        feat[5] = fabs(log((t2 + 1e-12) / (t1 + 1e-12)));
        feat[6] = fabs(log(s2 / s1));
        feat[7] = m1 - m2;
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) a += ((double)W1[(long)j * H + u]) * ((feat[j] - (double)mu[j]) / (double)sd[j]);
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * (double)W2[(long)u * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```