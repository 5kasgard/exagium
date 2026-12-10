```hypothesis
Family: label-emblinear. A linear classifier on top of learned per-feature-value embeddings (size E=4). This captures similarities among categories and ordinal bins that one-hot linear (label-linear) misses, while adding only a tiny embedding lookup and a small matvec (d*E=56 floats). Training uses Adam on the full training set after tuning E on the last 20% validation split. If dev accuracy does not exceed label-linear (0.8524) by at least 0.005, the dense embedding hypothesis fails for this task.
```

```python
"""label-emblinear: linear model on learned embeddings per feature value.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: int32 magic 0x454D424C, d, E, C; float32 emb[d][256][E], W[d*E][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameters to tune on validation split (last 20% of train.in)
EMBED_SIZES = [2, 4, 8]
LR_CANDIDATES = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
SAMPLES = 600000  # for epoch limit heuristic


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_val_split(X, y, val_frac=0.2):
    n = X.shape[0]
    val_size = int(n * val_frac)
    # last 20% in file order
    return X[:-val_size], y[:-val_size], X[-val_size:], y[-val_size:]


def evaluate(X, y, emb, W, b, C, E):
    n = X.shape[0]
    correct = 0
    for i in range(0, n, 1024):
        batch = X[i:i+1024]
        by = y[i:i+1024]
        # gather embeddings
        d = X.shape[1]
        concat = np.zeros((len(batch), d * E), dtype=np.float32)
        for j in range(d):
            concat[:, j*E:(j+1)*E] = emb[j, batch[:, j], :]
        scores = concat @ W + b
        preds = np.argmax(scores, axis=1)
        correct += np.sum(preds == by)
    return correct / n


def train_model(X, y, X_val, y_val, d, C, E, lr):
    rng = np.random.default_rng(SEED)
    # init embeddings: [d, 256, E]
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, C))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    best_val = -1.0
    best_params = None
    patience = 0
    n = X.shape[0]
    steps_per_epoch = max(1, n // BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            t += 1
            # forward
            concat = np.zeros((len(xb), d * E), dtype=np.float32)
            for j in range(d):
                concat[:, j*E:(j+1)*E] = emb[j, xb[:, j], :]
            logits = concat @ W + b
            # softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            probs /= len(yb)  # gradient of loss w.r.t logits
            # gradients
            grad_W = concat.T @ probs + L2 * W
            grad_b = np.sum(probs, axis=0)
            grad_concat = probs @ W.T  # [batch, d*E]
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # scatter-add grad_concat[:, j*E:(j+1)*E] to emb[j, xb[:, j], :]
                gj = grad_concat[:, j*E:(j+1)*E]
                np.add.at(grad_emb[j], xb[:, j], gj)
            grad_emb += L2 * emb
            # Adam update
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            for param, grad, m, v in [(emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        # validation
        val_acc = evaluate(X_val, y_val, emb, W, b, C, E)
        if val_acc > best_val:
            best_val = val_acc
            best_params = (emb.copy(), W.copy(), b.copy())
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # split for tuning
    X_train, y_train, X_val, y_val = train_val_split(X, y, 0.2)
    best_overall = None
    best_val = -1.0
    best_E = None
    best_lr = None
    for E in EMBED_SIZES:
        for lr in LR_CANDIDATES:
            params, val_acc = train_model(X_train, y_train, X_val, y_val, d, C, E, lr)
            if val_acc > best_val:
                best_val = val_acc
                best_overall = params
                best_E = E
                best_lr = lr
    # retrain on full data with best hyperparameters
    emb, W, b = train_model(X, y, X_val[:1], y_val[:1], d, C, best_E, best_lr)[0]
    # write weights
    magic = 0x454D424C  # 'LBME' little-endian
    out = struct.pack("<4i", magic, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emblinear inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values). Output: 1 byte class index.
 * Weights format: int32 magic 0x454D424C, d, E, C; float32 emb[d][256][E], W[d*E][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], C = hd[3];
    if (C < 1 || C > 256 || E < 1 || E > 32 || d < 1 || d > 100) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + (long)d * 256 * E * 4
        + (long)d * E * C * 4
        + (long)C * 4;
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
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int k = 0; k < d * E; k++) {
            float val = concat[k];
            if (val != 0.0f) {
                const float *w = W + (long)k * C;
                for (int c = 0; c < C; c++) scores[c] += val * w[c];
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(concat); free(scores);
    return 0;
}
```