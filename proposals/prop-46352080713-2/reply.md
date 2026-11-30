```hypothesis
We propose label-emb: a factorized embedding model that learns a dense vector for each (position, character) pair, then classifies via a linear layer on the concatenated embeddings. This reduces parameters vs. full one-hot linear (label-linear) while capturing character similarities, acting as regularization. We expect it to beat label-linear's 0.3375 dev accuracy. If it does not, it suggests the one-hot linear model is already optimal or the embedding dimension is insufficient for this task.
```
```python
"""label-emb: factorized embedding model for fixed-size byte sequences.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position per-byte embeddings (size E), concatenated, then linear to C classes.
Hyperparameters (E, lr, L2, epochs) chosen on last 20% of train.in (tuning split), then retrained on all train.
Weight format: magic 0x454D4231, int32 d, E, C; float32 embeddings[d][256][E]; float32 W[d*E][C]; float32 b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Grid for tuning split
E_CHOICES = [16, 32, 64]
LR_CHOICES = [1e-3, 3e-3]
L2_CHOICES = [1e-4, 1e-5]
EPOCHS_CHOICES = [30, 50]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y):
    emb, W, b = params
    d, E = emb.shape[0], emb.shape[2]
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        # gather embeddings
        emb_b = np.stack([emb[j, Xb[:, j]] for j in range(d)], axis=1)  # (batch, d, E)
        flat = emb_b.reshape(len(Xb), d*E)
        scores = flat @ W + b
        pred = scores.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X_train, y_train, X_val, y_val, d, C, E, lr, l2, epochs, rng):
    # init
    emb = rng.normal(0, math.sqrt(6.0 / (256 + E)), size=(d, 256, E)).astype(np.float32)
    W = rng.normal(0, math.sqrt(6.0 / (d*E + C)), size=(d*E, C)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [emb, W, b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_train.shape[0]
    best_val = -1.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]
            # forward
            emb_b = np.stack([emb[j, Xb[:, j]] for j in range(d)], axis=1)  # (batch, d, E)
            flat = emb_b.reshape(len(Xb), d*E)
            scores = flat @ W + b
            # softmax cross-entropy gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # (batch, C)
            # gradients
            g_flat = probs @ W.T  # (batch, d*E)
            g_W = flat.T @ probs + l2 * W
            g_b = probs.sum(axis=0)
            # reshape g_flat to (batch, d, E)
            g_emb_b = g_flat.reshape(len(Xb), d, E)
            g_emb = np.zeros_like(emb)
            for j in range(d):
                # accumulate gradients for each position
                np.add.at(g_emb[j], Xb[:, j], g_emb_b[:, j])
            g_emb += l2 * emb
            grads = [g_emb, g_W, g_b]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_val, best_params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    tune_size = n // 5
    X_train_full, y_train_full = X[:-tune_size], y[:-tune_size]
    X_tune, y_tune = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_overall = (-1.0, None, None)
    for E in E_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                for epochs in EPOCHS_CHOICES:
                    val_acc, params = train_model(X_train_full, y_train_full, X_tune, y_tune,
                                                  d, C, E, lr, l2, epochs, rng)
                    if val_acc > best_overall[0]:
                        best_overall = (val_acc, (E, lr, l2, epochs), params)
    best_E, best_lr, best_l2, best_epochs = best_overall[1]
    print(f"Best hyperparams: E={best_E}, lr={best_lr}, l2={best_l2}, epochs={best_epochs}, val_acc={best_overall[0]:.4f}", file=sys.stderr)
    # retrain on all data
    _, final_params = train_model(X, y, X, y, d, C, best_E, best_lr, best_l2, best_epochs, rng)
    emb, W, b = final_params
    # write weights
    magic = 0x454D4231  # "EMB1"
    header = struct.pack("<4i", magic, d, best_E, C)
    out = header + emb.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: one byte class index per record.
 * Weight format: magic 0x454D4231, int32 d, E, C; float32 emb[d][256][E]; float32 W[d*E][C]; float32 b[C]. */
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
    if (d <= 0 || E <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * d * 256 * E + 4L * d * E * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 4);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)d * E * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + c;
            for (int f = 0; f < d * E; f++) {
                sum += concat[f] * wc[f * C];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(concat);
    free(scores);
    return 0;
}
```