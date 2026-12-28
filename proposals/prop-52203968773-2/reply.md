```hypothesis
Family: label-profile — a robust per-position Gaussian profile (mean/sd of each of the 64 byte positions learned on train) whose z-scored residuals are scored by a linear model over the residual sequence plus 10 hand-crafted shape aggregates (mean, mean|r|, max|r|, half-window level shift, tail-vs-head shift, log variance ratio, lag-1 autocorrelation, split zero-crossing rates, mean |first difference|).
Why: anomalies here are injected at the sample level (spike ±8sd, level shift +6sd, frequency change), so a per-position profile directly exposes spikes and shifts as extreme residuals, and the zcr/autocorr/variance-ratio features expose frequency changes that a plain per-byte table (label-linear) can only represent awkwardly through 256-entry lookups per position. It should match or beat label-linear at far lower per-item cost (one pass, ~75 float multiplies, no 64x256 table walk).
Falsification: if dev accuracy of the profile model is below label-linear's (i.e. frequency changes are not captured by these residual statistics) or per-item cost is not lower, the family does not help.
```

```python
"""label-profile: per-position robust profile + residual statistics + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x50524631, d, A, C; float32 mu[d], inv_sd[d]; float32 W[(d+A)][C]; float32 b[C].
Feature vector per item: residual r_j=(x_j-mu_j)*inv_sd_j for j=0..d-1, then A aggregates:
  0 mean r, 1 mean|r|, 2 max|r|, 3 mean r[32:]-mean r[:32], 4 mean r[-8:]-mean r[:8],
  5 log(var r[32:]/(var r[:32])+eps), 6 lag-1 autocorr, 7 zcr first half, 8 zcr second half, 9 mean|dr|.
Softmax regression trained with Adam (lr 3e-2, L2 1e-4, batch 64, 100 epochs)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, mu, isd):
    R = (X.astype(np.float64) - mu) * isd
    n, d = R.shape
    h = d // 2
    A = np.empty((n, 10), np.float64)
    A[:, 0] = R.mean(1)
    A[:, 1] = np.abs(R).mean(1)
    A[:, 2] = np.abs(R).max(1)
    A[:, 3] = R[:, h:].mean(1) - R[:, :h].mean(1)
    A[:, 4] = R[:, -8:].mean(1) - R[:, :8].mean(1)
    v1 = R[:, :h].var(1); v2 = R[:, h:].var(1)
    A[:, 5] = np.log(v2 / (v1 + 1e-6) + 1e-6)
    num = (R[:, :-1] * R[:, 1:]).sum(1); den = (R * R).sum(1) + 1e-9
    A[:, 6] = num / den
    sgn = R > 0
    A[:, 7] = (sgn[:, :h - 1] != sgn[:, 1:h]).mean(1)
    A[:, 8] = (sgn[:, h:-1] != sgn[:, h + 1:]).mean(1)
    A[:, 9] = np.abs(np.diff(R, axis=1)).mean(1)
    return np.concatenate([R, A], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    mu = X.astype(np.float64).mean(0)
    sd = X.astype(np.float64).std(0)
    isd = 1.0 / np.maximum(sd, 1e-3)
    Z = feats(X, mu, isd)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32); b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W + b)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x50524631, d, 10, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-profile: ./infer weights.bin in.rec N
 * Reads weights: int32 magic 0x50524631, d, A, C; float32 mu[d], inv_sd[d], W[(d+A)][C], b[C].
 * Each input record is d bytes; computes residuals + 10 aggregates, softmax argmax, writes 1 byte per item. */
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
    if (nw < 16 || hd[0] != 0x50524631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], A = hd[2], C = hd[3];
    if (d < 2 || d > 4096 || A != 10 || C != 2 ||
        nw != 16 + 4L * ((long)d + d + (long)(d + A) * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + d;
    const float *W = isd + d, *b = W + (long)(d + A) * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *r = malloc(sizeof(float) * d), *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int h = d / 2;
        for (int j = 0; j < d; j++) r[j] = ((float)xi[j] - mu[j]) * isd[j];
        double f[10];
        double s0 = 0, s1 = 0, smax = 0, sdiff = 0;
        for (int j = 0; j < d; j++) {
            s0 += r[j]; s1 += r[j] > 0 ? r[j] : -r[j];
            float a = r[j] > 0 ? r[j] : -r[j]; if (a > smax) smax = a;
            if (j) { float dd = r[j] - r[j - 1]; sdiff += dd > 0 ? dd : -dd; }
        }
        f[0] = (float)(s0 / d); f[1] = (float)(s1 / d); f[2] = (float)smax; f[9] = (float)(sdiff / (d - 1));
        double sl = 0, sr = 0, v1 = 0, v2 = 0;
        for (int j = 0; j < h; j++) { sl += r[j]; v1 += r[j] * r[j]; }
        for (int j = h; j < d; j++) { sr += r[j]; v2 += r[j] * r[j]; }
        double m1 = sl / h, m2 = sr / (d - h);
        f[3] = (float)(m2 - m1);
        double t8 = 0, h8 = 0;
        for (int j = 0; j < 8; j++) h8 += r[j];
        for (int j = d - 8; j < d; j++) t8 += r[j];
        f[4] = (float)(t8 / 8.0 - h8 / 8.0);
        v1 = v1 / h - m1 * m1; v2 = v2 / (d - h) - m2 * m2;
        f[5] = (float)log(v2 / (v1 + 1e-6) + 1e-6);
        double num = 0, den = 0;
        for (int j = 0; j + 1 < d; j++) num += r[j] * r[j + 1];
        for (int j = 0; j < d; j++) den += r[j] * r[j];
        f[6] = (float)(num / (den + 1e-9));
        int z1 = 0, z2 = 0;
        for (int j = 0; j + 1 < h; j++) if ((r[j] > 0) != (r[j + 1] > 0)) z1++;
        for (int j = h; j + 1 < d; j++) if ((r[j] > 0) != (r[j + 1] > 0)) z2++;
        f[7] = (float)z1 / (h - 1); f[8] = (float)z2 / (d - h - 1);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < d; j++) s += r[j] * W[(long)j * C + c];
            for (int a = 0; a < A; a++) s += f[a] * W[(long)(d + a) * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```