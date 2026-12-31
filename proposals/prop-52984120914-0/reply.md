```hypothesis
Family: label-temporal (linear model on raw bytes + first/second differences).
Why: Anomalies include spikes (sharp 1-sample deviations), level shifts (sustained offsets), and frequency changes (altered periodicity). Raw per-position z-scores (label-linear) catch spikes and level shifts but miss frequency changes, which require temporal derivatives. First differences capture spikes/edges; second differences capture frequency changes. A linear model on these 189 features (64 raw + 63 1st diff + 62 2nd diff) adds minimal compute.
Failure signal: Dev accuracy ≤ label-linear (i.e., temporal features don't help or overfit).
```

```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Build features: raw (64), first diff (63), second diff (62)
    features_list = []
    for j in range(d):
        features_list.append(X[:, j].astype(np.float32))
    for j in range(1, d):
        features_list.append(X[:, j].astype(np.float32) - X[:, j - 1].astype(np.float32))
    for j in range(2, d):
        d1 = X[:, j].astype(np.float32) - X[:, j - 1].astype(np.float32)
        d2 = X[:, j - 1].astype(np.float32) - X[:, j - 2].astype(np.float32)
        features_list.append(d1 - d2)

    F = np.column_stack(features_list).astype(np.float32)
    n_features = F.shape[1]

    # Z-score each feature column
    means = F.mean(axis=0)
    stds = F.std(axis=0)
    stds[stds == 0] = 1.0
    F = (F - means) / stds

    # Logistic regression with Adam (same hyperparams as label-linear)
    W = (rng.uniform(-1, 1, (n_features, C)) * math.sqrt(6.0 / n_features)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            S = f @ W + b
            g = softmax_grad(S, yy)
            grad_W = f.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Save: magic, d, n_features, C, means[n_features], stds[n_features], W[n_features*C], b[C]
    magic = 0x54454D31  # "TEM1"
    out = struct.pack("<4i", magic, d, n_features, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54454D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_features = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }

    float *means = (float *)(hd + 4);
    float *stds = means + n_features;
    float *W = stds + n_features;
    float *b = W + (long)n_features * C;

    long expected = 16 + 4L * (2 * n_features + (long)n_features * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int fidx = 0;
        for (int j = 0; j < d; j++) {
            features[fidx] = ((float)xi[j] - means[fidx]) / stds[fidx];
            fidx++;
        }
        for (int j = 1; j < d; j++) {
            float diff = (float)xi[j] - (float)xi[j - 1];
            features[fidx] = (diff - means[fidx]) / stds[fidx];
            fidx++;
        }
        for (int j = 2; j < d; j++) {
            float diff1 = (float)xi[j] - (float)xi[j - 1];
            float diff2 = (float)xi[j - 1] - (float)xi[j - 2];
            float sec = diff1 - diff2;
            features[fidx] = (sec - means[fidx]) / stds[fidx];
            fidx++;
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < n_features; f++) {
            float fv = features[f];
            for (int c = 0; c < C; c++) scores[c] += fv * W[(long)f * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```