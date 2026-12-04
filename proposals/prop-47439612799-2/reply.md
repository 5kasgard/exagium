```hypothesis
Family: label-embed (embedding-based logistic regression). Each of the 14 feature values (0–255) gets a learned D-dimensional vector; the 14 vectors are summed and fed to a linear output layer. This captures category similarities, reduces dimensionality vs. one-hot, and keeps inference extremely cheap (14*D multiply-adds). We tune embedding dimension D on the last 20% of train.in. Failure: dev accuracy ≤ label-linear (0.8524) or inference cost ≥ label-linear.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters to tune on the tuning split (last 20% of train.in)
# We'll search over these values and pick the best by validation accuracy.
D_CHOICES = [8, 16, 32]
LR_CHOICES = [1e-2, 3e-3, 1e-3]
L2 = 1e-4
BATCH = 64
SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def split_train_tune(X, y, tune_frac=0.2):
    n = X.shape[0]
    tune_size = int(n * tune_frac)
    # last 20% in file order
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]
    return X_train, y_train, X_tune, y_tune


def train_eval(X_tr, y_tr, X_val, y_val, D, lr, rng):
    n, d = X_tr.shape
    C = 2
    # Embeddings: (d, 256, D)
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    w = (rng.normal(0, 0.01, (D,))).astype(np.float32)
    b = np.float32(0.0)
    params = [E, w, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_batch):
        # X_batch: (bs, d) uint8
        bs = X_batch.shape[0]
        # Sum embeddings for each sample
        emb_sum = np.zeros((bs, D), dtype=np.float32)
        for j in range(d):
            emb_sum += E[j, X_batch[:, j]]
        logits = emb_sum @ w + b
        return logits, emb_sum

    def loss_grad(logits, y_batch):
        # Binary cross-entropy with logits
        # sigmoid = 1/(1+exp(-logits))
        # loss = -[y*log(sigmoid) + (1-y)*log(1-sigmoid)]
        # grad = sigmoid - y
        max_logits = np.maximum(logits, 0)
        log_exp = np.log(np.exp(-max_logits) + np.exp(logits - max_logits))
        # Not needed for grad, but for monitoring
        sig = 1.0 / (1.0 + np.exp(-logits))
        grad = sig - y_batch  # (bs,)
        return grad.astype(np.float32)

    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_tr[idx]
            y_batch = y_tr[idx].astype(np.float32)
            logits, emb_sum = forward(X_batch)
            g = loss_grad(logits, y_batch)  # (bs,)
            # Gradients
            # dlogits = g
            # dw = emb_sum.T @ g / bs + L2 * w
            # db = g.mean()
            # dE[j, val, :] += (g[:, None] * w[None, :]) / bs for each occurrence
            # We'll accumulate per feature
            bs = len(idx)
            dw = (emb_sum.T @ g) / bs + L2 * w
            db = g.mean()
            dE = np.zeros_like(E)
            for j in range(d):
                vals = X_batch[:, j]
                # For each sample, add g[i] * w to dE[j, vals[i]]
                np.add.at(dE[j], vals, (g[:, None] * w[None, :]) / bs)
            dE += L2 * E
            grads = [dE, dw, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        val_logits, _ = forward(X_val)
        val_pred = (val_logits > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    assert d == 14

    # Split train/tune
    X_train, y_train, X_tune, y_tune = split_train_tune(X, y)

    rng = np.random.default_rng(SEED)
    best_overall = None
    best_score = -1.0
    best_D = None
    best_lr = None

    for D in D_CHOICES:
        for lr in LR_CHOICES:
            # Use a deterministic sub-seed for each config
            config_rng = np.random.default_rng(SEED + D * 100 + int(lr * 10000))
            score, params = train_eval(X_train, y_train, X_tune, y_tune, D, lr, config_rng)
            print(f"D={D}, lr={lr}: val_acc={score:.4f}", file=sys.stderr)
            if score > best_score:
                best_score = score
                best_overall = params
                best_D = D
                best_lr = lr

    print(f"Best: D={best_D}, lr={best_lr}, val_acc={best_score:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters
    rng_full = np.random.default_rng(SEED + best_D * 100 + int(best_lr * 10000))
    _, final_params = train_eval(X, y, X[:1], y[:1], best_D, best_lr, rng_full)  # dummy val, we just need final params after full training
    # Actually train_eval returns best_params on validation, but we want the final params after full training.
    # Let's just run training on full data without early stopping and take the last params.
    # We'll reuse the training loop but on full data and no validation.
    n, d = X.shape
    E, w, b = final_params  # This is from the last epoch of the tuning run? Not exactly.
    # Better: run a fresh training on full data with the same number of epochs.
    # We'll just call a modified train_full function.
    # For simplicity, we'll re-run the training loop on full data.
    params = [E, w, b]  # start from the best found during tuning (which is already trained on train split)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng_full.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx].astype(np.float32)
            bs = len(idx)
            emb_sum = np.zeros((bs, best_D), dtype=np.float32)
            for j in range(d):
                emb_sum += params[0][j, X_batch[:, j]]
            logits = emb_sum @ params[1] + params[2]
            max_logits = np.maximum(logits, 0)
            sig = 1.0 / (1.0 + np.exp(-logits))
            g = sig - y_batch
            dw = (emb_sum.T @ g) / bs + L2 * params[1]
            db = g.mean()
            dE = np.zeros_like(params[0])
            for j in range(d):
                vals = X_batch[:, j]
                np.add.at(dE[j], vals, (g[:, None] * params[1][None, :]) / bs)
            dE += L2 * params[0]
            grads = [dE, dw, db]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= best_lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    E, w, b = params

    # Write weights.bin
    # Format: magic (4 bytes), d (int32), D (int32), C (int32), then embeddings (d*256*D float32), w (D float32), b (1 float32)
    magic = 0x454D4244  # "DBME" in little-endian? Actually 0x44424D45 = 'E','M','B','D'? Let's use 0x454D4244
    out = struct.pack("<4i", magic, d, best_D, 2)
    out += E.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (C != 2 || d != 14 || D <= 0 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * D + D + 1;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);           // [d][256][D]
    const float *w = E + (long)d * 256 * D;             // [D]
    const float *b = w + D;                             // [1]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float sum[256]; // max D=256, but we know D<=32 from training. Use stack array.
        for (int j = 0; j < D; j++) sum[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            const float *emb = E + ((long)j * 256 + xi[j]) * D;
            for (int jj = 0; jj < D; jj++) sum[jj] += emb[jj];
        }

        float logit = b[0];
        for (int jj = 0; jj < D; jj++) logit += sum[jj] * w[jj];

        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```