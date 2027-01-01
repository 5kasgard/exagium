```hypothesis
Family: label-linear-global. Anomalies (spike, level shift, frequency change) create global statistical signatures (kurtosis, max diff, autocorrelation) that per-position linear models miss. Adding 8 cheap global features (mean, std, max|diff1|, max|diff2|, zero-cross rate, acf1, skew, kurt) to the per-position z-scored features should lift accuracy with ~8 extra FLOPs/item. If dev accuracy gain <0.5% over label-linear, global features are insufficient.
```
```python
"""label-linear-global: per-position z-scored features + 8 global window stats, logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x474C4E31, d, C, n_glob; float32 T[d][256][C], b[C], G[n_glob][C], g_bias[C], glob_mu[n_glob], glob_sd[n_glob]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_GLOB = 8  # mean, std, max|d1|, max|d2|, zcr, acf1, skew, kurt


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def global_feats(x):  # x: (n, 64) float64
    n, d = x.shape
    d1 = x[:, 1:] - x[:, :-1]           # (n, 63)
    d2 = d1[:, 1:] - d1[:, :-1]         # (n, 62)
    mu = x.mean(axis=1)
    sd = x.std(axis=1) + 1e-8
    max_d1 = np.abs(d1).max(axis=1)
    max_d2 = np.abs(d2).max(axis=1)
    zcr = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1) / 62.0
    # acf1 of d1
    d1_m = d1 - d1.mean(axis=1, keepdims=True)
    num = (d1_m[:, 1:] * d1_m[:, :-1]).sum(axis=1)
    den = (d1_m ** 2).sum(axis=1) + 1e-8
    acf1 = num / den
    # skew, kurt of x
    x_z = (x - mu[:, None]) / sd[:, None]
    skew = (x_z ** 3).mean(axis=1)
    kurt = (x_z ** 4).mean(axis=1) - 3.0
    return np.stack([mu, sd, max_d1, max_d2, zcr, acf1, skew, kurt], axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position ordinal encoding (z-scored per position)
    X_f = X_bytes.astype(np.float64)
    enc = []
    for j in range(d):
        v = X_f[:, j]
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None].astype(np.float32))
    Z_pos = np.concatenate([E[X_bytes[:, j]] for j, E in enumerate(enc)], axis=1)  # (n, d)

    # Global features
    Z_glob = global_feats(X_f)  # (n, 8)
    glob_mu = Z_glob.mean(axis=0).astype(np.float32)
    glob_sd = Z_glob.std(axis=0).astype(np.float32)
    glob_sd[glob_sd == 0] = 1.0
    Z_glob_n = (Z_glob - glob_mu) / glob_sd

    # Combined features
    Z = np.concatenate([Z_pos, Z_glob_n], axis=1).astype(np.float32)
    n, k = Z.shape  # k = d + 8

    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = sg(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: per-position tables T[j][byte][c], then global weights G[g][c], biases, glob stats
    T = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        T[j] = enc[j] @ W[j:j+1]  # (256, C)
    G = W[d:d+N_GLOB].astype(np.float32)  # (8, C)

    out = struct.pack("<4i", 0x474C4E31, d, C, N_GLOB)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += G.astype("<f4").tobytes()
    out += np.zeros(C, np.float32).astype("<f4").tobytes()  # g_bias (unused, kept for symmetry)
    out += glob_mu.astype("<f4").tobytes()
    out += glob_sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-linear-global infer: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0/1).
 * Weights: magic 0x474C4E31, d, C, n_glob; T[d][256][C], b[C], G[n_glob][C], g_bias[C], glob_mu[n_glob], glob_sd[n_glob] */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x474C4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], n_glob = hd[3];
    if (C != 2 || n_glob != 8) { fprintf(stderr, "unexpected C or n_glob\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + C + (long)n_glob * C + C + n_glob + n_glob);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;
    const float *G = b + C;
    const float *g_bias = G + (long)n_glob * C;
    const float *glob_mu = g_bias + C;
    const float *glob_sd = glob_mu + n_glob;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    float *glob = malloc(sizeof(float) * n_glob);
    double *xd = malloc(sizeof(double) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convert to double for global stats
        for (int j = 0; j < d; j++) xd[j] = xi[j];

        // Per-position scores
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }

        // Global features
        double sum = 0, sum2 = 0;
        for (int j = 0; j < d; j++) { sum += xd[j]; sum2 += xd[j] * xd[j]; }
        double mu = sum / d;
        double sd = sqrt(sum2 / d - mu * mu);
        if (sd < 1e-8) sd = 1e-8;

        double max_d1 = 0, max_d2 = 0;
        int zcr = 0;
        double d1_prev = xd[1] - xd[0];
        double d1_sum = 0, d1_sum2 = 0, d1_lag_num = 0, d1_lag_den = 0;
        for (int j = 1; j < d; j++) {
            double d1 = xd[j] - xd[j-1];
            double ad1 = fabs(d1);
            if (ad1 > max_d1) max_d1 = ad1;
            d1_sum += d1;
            d1_sum2 += d1 * d1;
            if (j < d-1) {
                double d1_next = xd[j+1] - xd[j];
                if (d1 * d1_next < 0) zcr++;
                d1_lag_num += (d1 - d1_sum/j) * (d1_next - d1_sum/j); // approximate, use running mean
                d1_lag_den += (d1 - d1_sum/j) * (d1 - d1_sum/j);
            }
            if (j >= 2) {
                double d2 = d1 - (xd[j-1] - xd[j-2]);
                double ad2 = fabs(d2);
                if (ad2 > max_d2) max_d2 = ad2;
            }
        }
        double d1_mean = d1_sum / (d-1);
        double d1_var = d1_sum2 / (d-1) - d1_mean * d1_mean;
        double acf1 = (d1_var > 1e-8) ? d1_lag_num / d1_lag_den : 0.0;
        if (acf1 > 1) acf1 = 1; if (acf1 < -1) acf1 = -1;

        double zcr_rate = (double)zcr / (d-2);
        double skew = 0, kurt = 0;
        for (int j = 0; j < d; j++) {
            double z = (xd[j] - mu) / sd;
            double z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        skew /= d; kurt = kurt / d - 3.0;

        glob[0] = (float)mu; glob[1] = (float)sd; glob[2] = (float)max_d1; glob[3] = (float)max_d2;
        glob[4] = (float)zcr_rate; glob[5] = (float)acf1; glob[6] = (float)skew; glob[7] = (float)kurt;

        // Normalize and add global contribution
        for (int g = 0; g < n_glob; g++) {
            float val = (glob[g] - glob_mu[g]) / glob_sd[g];
            for (int c = 0; c < C; c++) sc[c] += val * G[(long)g * C + c];
        }
        for (int c = 0; c < C; c++) sc[c] += g_bias[c];

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```