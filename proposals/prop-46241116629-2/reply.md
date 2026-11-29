```hypothesis
Family: label-hashbigram (linear model with unigram + hashed bigram features).
Why: Next-character prediction benefits from local context; bigrams capture pairwise transitions that unigrams miss. Hashing keeps the feature space bounded and inference fast (only 31 table lookups per item). A linear model on these features should beat label-linear (unigram-only) while staying far cheaper than label-gbdt.
Failure signal: If dev accuracy ≤ 0.3375 or inference cost exceeds label-linear by >2×, the bigram hashing adds overhead without sufficient gain.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
M_GRID = [512, 1024, 2048]
L2_GRID = [1e-4, 1e-3, 1e-2]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, C, M, L2, epochs, rng):
    n, d = X.shape
    assert d == 16
    # parameters
    U = np.zeros((d, 256, C), np.float32)      # unigram weights
    B = np.zeros((d-1, M, C), np.float32)      # bigram weights
    bias = np.zeros(C, np.float32)
    # Adam state
    mU, vU = np.zeros_like(U), np.zeros_like(U)
    mB, vB = np.zeros_like(B), np.zeros_like(B)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, 16)
            yb = y[idx]          # (b,)
            bsz = len(yb)
            # forward
            scores = bias[None, :] + np.zeros((bsz, C), np.float32)
            # unigram
            for i in range(d):
                scores += U[i, xb[:, i]]
            # bigram
            for i in range(d-1):
                h = (xb[:, i].astype(np.uint16) * 256 + xb[:, i+1]) % M
                scores += B[i, h]
            # softmax + gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            g = (probs / bsz).astype(np.float32)   # (bsz, C)
            # gradients
            g_bias = g.sum(axis=0)
            gU = np.zeros_like(U)
            gB = np.zeros_like(B)
            for i in range(d):
                np.add.at(gU[i], xb[:, i], g)
            for i in range(d-1):
                h = (xb[:, i].astype(np.uint16) * 256 + xb[:, i+1]) % M
                np.add.at(gB[i], h, g)
            # L2
            gU += L2 * U
            gB += L2 * B
            g_bias += L2 * bias
            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for param, grad, m, v in [(U, gU, mU, vU), (B, gB, mB, vB), (bias, g_bias, mb, vb)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return U, B, bias

def accuracy(X, y, C, M, U, B, bias):
    n = X.shape[0]
    scores = bias[None, :] + np.zeros((n, C), np.float32)
    for i in range(16):
        scores += U[i, X[:, i]]
    for i in range(15):
        h = (X[:, i].astype(np.uint16) * 256 + X[:, i+1]) % M
        scores += B[i, h]
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # split: last 20% for tuning
    split = n - n // 5
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
    best_acc, best_M, best_L2 = -1, None, None
    for M in M_GRID:
        for L2 in L2_GRID:
            U, B, bias = train_model(X_train, y_train, C, M, L2, epochs, np.random.default_rng(SEED))
            acc = accuracy(X_tune, y_tune, C, M, U, B, bias)
            if acc > best_acc:
                best_acc, best_M, best_L2 = acc, M, L2
                print(f"Tune: M={M} L2={L2} acc={acc:.4f}", file=sys.stderr)
    # retrain on all data
    print(f"Best: M={best_M} L2={best_L2} tune_acc={best_acc:.4f}", file=sys.stderr)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    U, B, bias = train_model(X, y, C, best_M, best_L2, epochs_full, np.random.default_rng(SEED))
    # write weights.bin
    # format: magic, d, M, C; then U[d][256][C]; B[d-1][M][C]; bias[C]
    magic = 0x48424731  # 'HBG1'
    d = 16
    M = best_M
    out = struct.pack("<4i", magic, d, M, C)
    out += U.astype("<f4").tobytes()
    out += B.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x48424731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], M = hd[2], C = hd[3];
    if (d != 16 || C != 65 || M < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L
        + (long)d * 256 * C * 4L
        + (long)(d - 1) * M * C * 4L
        + (long)C * 4L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *U = (const float *)(hd + 4);
    const float *B = U + (long)d * 256 * C;
    const float *bias = B + (long)(d - 1) * M * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *u = U + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += u[c];
        }
        for (int j = 0; j < d - 1; j++) {
            uint32_t h = (xi[j] * 256 + xi[j + 1]) % M;
            const float *b = B + ((long)j * M + h) * C;
            for (int c = 0; c < C; c++) scores[c] += b[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```