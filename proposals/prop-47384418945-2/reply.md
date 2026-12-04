```hypothesis
We propose label-emb: a linear model on summed feature embeddings. Each of the 14 byte features (256 values) learns a D-dimensional embedding; embeddings are summed and fed to a 2-class linear layer. This adds feature interactions missing in label-linear while keeping inference extremely cheap (14*D adds + D*2 mul-adds). Tuning D on the last 20% of train.in should yield D=8 or 16 beating label-linear's 0.8524 dev accuracy; D=4 may match it at lower cost. Failure: dev accuracy ≤ 0.8524 for all D.
```

```python
"""label-emb: linear model on summed feature embeddings for tabular byte features.
train.py: deterministic, single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 50
D_CANDIDATES = [4, 8, 16, 32]
MAGIC = 0x464D454D  # 'FMEM' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, D, epochs, rng):
    n, d = X.shape
    C = 2
    # Parameters
    E = rng.normal(0, 0.01, size=(d, 256, D)).astype(np.float32)
    W = rng.normal(0, 0.01, size=(D, C)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    # Adam state
    m_E, v_E = np.zeros_like(E), np.zeros_like(E)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)
            # Forward: sum embeddings
            emb_sum = np.zeros((B, D), dtype=np.float32)
            for j in range(d):
                emb_sum += E[j, xb[:, j], :]
            logits = emb_sum @ W + b  # (B, C)
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Gradients
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B
            # Grad W, b
            grad_W = emb_sum.T @ grad_logits + 2 * L2 * W
            grad_b = grad_logits.sum(axis=0)
            # Grad emb_sum
            grad_emb_sum = grad_logits @ W.T  # (B, D)
            # Grad E
            grad_E = np.zeros_like(E)
            for j in range(d):
                np.add.at(grad_E[j], xb[:, j], grad_emb_sum)
            grad_E += 2 * L2 * E
            # Adam update
            t += 1
            for param, grad, m, v in [(E, grad_E, m_E, v_E),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return E, W, b


def evaluate(X, y, E, W, b):
    n, d = X.shape
    emb_sum = np.zeros((n, E.shape[2]), dtype=np.float32)
    for j in range(d):
        emb_sum += E[j, X[:, j], :]
    logits = emb_sum @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Tuning split: last 20% in file order
    n = X.shape[0]
    tune_size = n // 5
    tr_X, tr_y = X[:-tune_size], y[:-tune_size]
    tu_X, tu_y = X[-tune_size:], y[-tune_size:]

    best_D, best_acc = None, -1.0
    for D in D_CANDIDATES:
        E, W, b = train_model(tr_X, tr_y, D, EPOCHS_TUNE, rng)
        acc = evaluate(tu_X, tu_y, E, W, b)
        if acc > best_acc:
            best_acc, best_D = acc, D

    # Retrain on full data
    E, W, b = train_model(X, y, best_D, EPOCHS_FULL, rng)

    # Save weights.bin
    # Layout: magic, d, D, C; then E[d,256,D], W[D,C], b[C] as float32 little-endian
    out = struct.pack("<4i", MAGIC, d, best_D, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D454D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 14 || C != 2 || D < 1 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256 * D;
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = E + ((long)j * 256 + xi[j]) * D;
            for (int k = 0; k < D; k++) acc[k] += e[k];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int k = 0; k < D; k++) sum += acc[k] * W[(long)k * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```