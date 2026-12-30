```hypothesis
Family: label-dct-linear. Project each 64-sample window onto the first 8 DCT coefficients (fixed basis) then apply logistic regression. Normal windows are smooth sinusoids (energy in low DCT coefficients); anomalies (spikes, level shifts, frequency changes) perturb these coefficients detectably. The fixed projection reduces dimensionality from 64 to 8, lowering CPU cost vs. label-linear while preserving discriminative information. If dev accuracy does not exceed label-linear, or if the DCT projection overhead makes inference slower per item, the family fails.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
CANDIDATE_K = [4, 8, 12, 16]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(N, K):
    n = np.arange(N)
    k = np.arange(K)[:, None]
    M = np.cos(np.pi / N * (n + 0.5) * k).astype(np.float32)
    return M


def dequantize(x_bytes):
    return (x_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0)


def train_logreg(X, y, C, rng):
    n, k = X.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def evaluate(X, y, W, b):
    S = X @ W + b
    preds = np.argmax(S, axis=1)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X_bytes.shape[0]
    split = n_total - n_total // 5
    X_train_all = dequantize(X_bytes[:split])
    y_train_all = y[:split]
    X_tune = dequantize(X_bytes[split:])
    y_tune = y[split:]

    rng = np.random.default_rng(SEED)
    best_k = CANDIDATE_K[0]
    best_acc = -1.0
    best_W = None
    best_b = None

    full_dct = dct_matrix(d, d)

    for K in CANDIDATE_K:
        dct_K = full_dct[:K]
        X_train_proj = X_train_all @ dct_K.T
        X_tune_proj = X_tune @ dct_K.T
        W, b = train_logreg(X_train_proj, y_train_all, C, rng)
        acc = evaluate(X_tune_proj, y_tune, W, b)
        print(f"K={K}, tune accuracy={acc:.4f}")
        if acc > best_acc:
            best_acc = acc
            best_k = K
            best_W = W.copy()
            best_b = b.copy()

    print(f"Best K={best_k} with accuracy={best_acc:.4f}")
    X_all_proj = dequantize(X_bytes) @ full_dct[:best_k].T
    rng = np.random.default_rng(SEED)
    best_W, best_b = train_logreg(X_all_proj, y, C, rng)

    dct_best = full_dct[:best_k]
    out = struct.pack("<4i", 0x44435431, d, best_k, C)
    out += dct_best.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *dct = (const float *)(hd + 4);
    const float *W = dct + (long)K * d;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *features = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *row = dct + (long)kk * d;
            for (int j = 0; j < d; j++) {
                float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
                sum += val * row[j];
            }
            features[kk] = sum;
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int kk = 0; kk < K; kk++) {
                sum += features[kk] * W[(long)kk * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(features);
    free(scores);
    return 0;
}
```