```hypothesis
Family: label-emb (embedding + linear). Each of the 16 context positions gets a learned embedding vector of size E; these are summed and fed to a linear classifier over 65 classes. Embeddings capture byte similarities, reducing parameters vs one-hot (16*256*E + E*65 vs 4096*65) and should improve accuracy. If dev accuracy ≤ label-linear (0.3375) or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""label-emb: embedding table per position + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes embedding size E on last 20% of train.in, then trains on all data."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
E_CANDIDATES = [16, 32, 64, 128]  # embedding sizes to try on tuning split
MAGIC = 0x454D4231  # "EMB1" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """logits: (batch, C), y: (batch,) int. Returns gradient wrt logits (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_model(X, y, E, epochs, batch_size, lr, l2, rng):
    """Returns emb (d,256,E), W_out (E,C), b_out (C) as float32."""
    n, d = X.shape
    C = 65
    # Initialize parameters
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    W_out = rng.normal(0, math.sqrt(2.0 / E), size=(E, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [emb, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            xi = X[idx]          # (batch, d)
            yi = y[idx]          # (batch,)

            # Forward: accumulate embeddings
            batch_size_ = len(yi)
            acc = np.zeros((batch_size_, E), dtype=np.float32)
            for j in range(d):
                # emb[j] is (256, E), xi[:,j] is (batch,) indices
                acc += emb[j, xi[:, j]]   # numpy advanced indexing

            logits = acc @ W_out + b_out   # (batch, C)
            grad_logits = softmax_cross_entropy_grad(logits, yi).astype(np.float32)

            # Gradients
            grad_W_out = acc.T @ grad_logits + l2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_acc = grad_logits @ W_out.T   # (batch, E)

            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # For each position, scatter-add grad_acc to grad_emb[j] at indices xi[:,j]
                # Use np.add.at for unbuffered accumulation
                np.add.at(grad_emb[j], xi[:, j], grad_acc)
            grad_emb += l2 * emb

            grads = [grad_emb, grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params


def evaluate(X, y, emb, W_out, b_out):
    n = X.shape[0]
    d = X.shape[1]
    acc = np.zeros((n, emb.shape[2]), dtype=np.float32)
    for j in range(d):
        acc += emb[j, X[:, j]]
    logits = acc @ W_out + b_out
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n_total = len(X_all)
    n_val = n_total // 5
    n_train = n_total - n_val
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:], y_all[n_train:]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    best_E = E_CANDIDATES[0]
    best_acc = -1.0
    for E in E_CANDIDATES:
        emb, W_out, b_out = train_model(X_train, y_train, E, epochs, BATCH, LR, L2, rng)
        acc = evaluate(X_val, y_val, emb, W_out, b_out)
        if acc > best_acc:
            best_acc = acc
            best_E = E

    # Retrain on full data with best_E
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    emb, W_out, b_out = train_model(X_all, y_all, best_E, epochs_full, BATCH, LR, L2, rng)

    # Write weights
    # Format: magic, d, E, C (int32), then emb[d][256][E], W_out[E][C], b_out[C] all float32 little-endian
    out = struct.pack("<4i", MAGIC, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * E + (long)E * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_out = emb + (long)d * 256 * E;
    const float *b_out = W_out + (long)E * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * E);
    if (!acc) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(acc, 0, sizeof(float) * E);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int e_idx = 0; e_idx < E; e_idx++) acc[e_idx] += e[e_idx];
        }
        unsigned char best = 0;
        float best_score = -1e30f;
        for (int c = 0; c < C; c++) {
            float score = b_out[c];
            for (int e_idx = 0; e_idx < E; e_idx++) score += acc[e_idx] * W_out[(long)e_idx * C + c];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```