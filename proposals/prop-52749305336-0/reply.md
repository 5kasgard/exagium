```hypothesis
Family: label-augmented-linear. Adds four global window statistics (mean, std, max |Δ|, zero-crossing rate) to the per-position linear model. These directly capture the three anomaly types: level shifts → mean change, spikes → large max |Δ|, frequency changes → zero-crossing rate. Training folds global weights into the same lookup-table format as label-linear with a tiny dense layer for globals. If dev accuracy does not exceed label-linear by >0.5%, the global features are insufficient for this task.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4155474C  # 'AUGL'
G = 4  # mean, std, max_abs_diff, zero_crossing_rate


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_global_features(X):
    n = X.shape[0]
    feats = np.zeros((n, G), dtype=np.float32)
    Xf = X.astype(np.float32)
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.std(axis=1)
    diff = np.diff(Xf, axis=1)
    feats[:, 2] = np.abs(diff).max(axis=1)
    signs = np.sign(diff)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 3] = zc / 62.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position z-scored encoding (ordinal only)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])

    # Global features
    G_feats = compute_global_features(X)
    G_mu = G_feats.mean(axis=0)
    G_sd = G_feats.std(axis=0) + 1e-8
    G_feats_norm = (G_feats - G_mu) / G_sd

    # Build design matrix: per-position (d) + global (G)
    Z_pos = np.zeros((X.shape[0], d), dtype=np.float32)
    for j in range(d):
        Z_pos[:, j] = enc[j][X[:, j], 0]
    Z = np.concatenate([Z_pos, G_feats_norm], axis=1)
    k = Z.shape[1]

    # Linear model
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Fold per-position weights into lookup tables
    W1_pos = W1[:d]
    W1_global = W1[d:]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        T[j, :, :] = enc[j][:, 0:1] * W1_pos[j][None, :]

    # Pack weights
    header = struct.pack("<5i", MAGIC, d, 0, C, G)
    out = (header +
           T.astype("<f4").tobytes() +
           b1.astype("<f4").tobytes() +
           W1_global.astype("<f4").tobytes() +
           G_mu.astype("<f4").tobytes() +
           G_sd.astype("<f4").tobytes())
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4155474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], G = hd[4];
    if (C < 1 || C > 256 || H != 0 || d != 64 || G != 4) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20 + 4L * ((long)d * 256 * C + C + (long)G * C + G + G);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * C;
    const float *G_weights = b1 + C;
    const float *G_means = G_weights + (long)G * C;
    const float *G_stds = G_means + G;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = b1[c];

        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += t[c];
        }

        float sum = 0.0f;
        for (int j = 0; j < d; j++) sum += xi[j];
        float mean = sum / d;

        float var = 0.0f;
        for (int j = 0; j < d; j++) {
            float diff = xi[j] - mean;
            var += diff * diff;
        }
        float std = sqrtf(var / d);

        float max_abs_diff = 0.0f;
        for (int j = 1; j < d; j++) {
            float diff = (float)xi[j] - (float)xi[j - 1];
            if (diff < 0) diff = -diff;
            if (diff > max_abs_diff) max_abs_diff = diff;
        }

        int zc = 0;
        if (d >= 3) {
            float prev_diff = (float)xi[1] - (float)xi[0];
            for (int j = 2; j < d; j++) {
                float curr_diff = (float)xi[j] - (float)xi[j - 1];
                if (prev_diff * curr_diff < 0) zc++;
                prev_diff = curr_diff;
            }
        }
        float zc_rate = (d >= 3) ? (float)zc / (d - 2) : 0.0f;

        float g_feats[4] = {mean, std, max_abs_diff, zc_rate};
        for (int g = 0; g < G; g++) {
            float norm = (g_feats[g] - G_means[g]) / G_stds[g];
            for (int c = 0; c < C; c++) {
                scores[c] += norm * G_weights[(long)g * C + c];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```