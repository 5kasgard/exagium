```hypothesis
We propose a Factorization Machine (FM) model with per-class embeddings (family "label-fm"). FMs capture pairwise feature interactions via low-rank embeddings, which are known to excel on tabular data like Adult. Using the same per-byte encodings as label-linear (z-scored ordinals, one-hot categoricals), we add a shared embedding matrix of dimension K (tuned on the last 20% of train.in) and train with Adam. The model adds only O(d*K*C) inference work per item (d=14, K=8, C=2) and should beat label-linear's 0.8524 accuracy. If dev accuracy ≤0.8524 or inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Encodes each byte column as in label-linear (ordinal z-scored, categorical one-hot).
Trains a multi-class FM with per-class embeddings (dim K) and linear terms.
Tunes K on the last 20% of train.in (file order), then retrains on all data.
Exports weights as per-byte lookup tables for linear and embedding contributions.
Format: int32 magic 0x464D4C31, d, D, K, C; then for each of d columns, 256*(C + K*C) float32
linear+embedding contributions; finally C float32 biases."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 8, 16]  # embedding dimensions to try on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_encodings(card, X):
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc

def encode_batch(X, enc):
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

def train_fm(X, y, C, K, epochs, rng):
    n, D = X.shape
    # initialize parameters
    scale = math.sqrt(6.0 / D)
    W_lin = (rng.uniform(-1, 1, (D, C)) * scale).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    V = (rng.uniform(-1, 1, (D, K, C)) * scale).astype(np.float32)
    params = [W_lin, b_lin, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            B = len(yy)
            # forward
            linear_logits = x @ W_lin + b_lin  # (B, C)
            XV = x @ V  # (B, K, C)
            S = XV
            X2 = x**2
            V2 = V**2
            Q = X2 @ V2  # (B, K, C)
            FM = 0.5 * np.sum(S**2 - Q, axis=1)  # (B, C)
            logits = linear_logits + FM
            # softmax
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # loss gradient
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B
            # backward linear
            dW_lin = x.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            # backward FM
            dS = dlogits[:, None, :] * S  # (B, K, C)
            dQ = -0.5 * dlogits[:, None, :]  # (B, K, C)
            dV = np.einsum('bi,bkc->ikc', x, dS) + np.einsum('bi,bkc,ikc->ikc', X2, dQ, 2*V)
            dV = dV + L2 * V
            grads = [dW_lin, db_lin, dV]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W_lin, b_lin, V

def evaluate(X, y, C, K, W_lin, b_lin, V):
    linear_logits = X @ W_lin + b_lin
    XV = X @ V
    S = XV
    X2 = X**2
    V2 = V**2
    Q = X2 @ V2
    FM = 0.5 * np.sum(S**2 - Q, axis=1)
    logits = linear_logits + FM
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    # build encodings on full training data (as per card, we choose settings on tuning split but encode using all train)
    enc = build_encodings(card, X_bytes)
    X_enc = encode_batch(X_bytes, enc)
    D = X_enc.shape[1]

    # split for tuning: last 20% in file order
    split = int(0.8 * n)
    X_train, X_val = X_enc[:split], X_enc[split:]
    y_train, y_val = y[:split], y[split:]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        W_lin, b_lin, V = train_fm(X_train, y_train, C, K, epochs, rng)
        acc = evaluate(X_val, y_val, C, K, W_lin, b_lin, V)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best_K
    W_lin, b_lin, V = train_fm(X_enc, y, C, best_K, epochs, rng)

    # build per-byte lookup tables
    linear_tables = []  # list of (256, C) for each column
    emb_tables = []     # list of (256, K*C) for each column
    for j, E in enumerate(enc):
        lin = (E.astype(np.float32) @ W_lin).astype(np.float32)  # (256, C)
        emb = (E.astype(np.float32) @ V.reshape(D, -1)).astype(np.float32)  # (256, K*C)
        linear_tables.append(lin)
        emb_tables.append(emb)

    # write weights.bin
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<5i", magic, d, D, best_K, C)
    out = header
    for j in range(d):
        out += linear_tables[j].tobytes()
        out += emb_tables[j].tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format: int32 magic 0x464D4C31, d, D, K, C;
 *   for each column j=0..d-1: 256 * C float32 linear contributions, then 256 * K * C float32 embedding contributions;
 *   finally C float32 biases. */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || d < 1 || D < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)d * 256 * C * (1 + K) + C;
    long expected_bytes = 20 + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *tables = (const float *)(hd + 5);
    const float *bias = tables + (long)d * 256 * C * (1 + K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *lin_acc = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * K * C);
    float *emb_sum_sq = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) lin_acc[c] = bias[c];
        memset(emb_sum, 0, sizeof(float) * K * C);
        memset(emb_sum_sq, 0, sizeof(float) * K * C);
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_table = tables + (long)j * 256 * C * (1 + K);
            const float *emb_table = lin_table + 256 * C;
            const float *lin_row = lin_table + v * C;
            const float *emb_row = emb_table + v * K * C;
            for (int c = 0; c < C; c++) lin_acc[c] += lin_row[c];
            for (int f = 0; f < K; f++) {
                for (int c = 0; c < C; c++) {
                    float val = emb_row[f * C + c];
                    emb_sum[f * C + c] += val;
                    emb_sum_sq[f * C + c] += val * val;
                }
            }
        }
        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float fm = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = emb_sum[f * C + c];
                fm += 0.5f * (s * s - emb_sum_sq[f * C + c]);
            }
            float score = lin_acc[c] + fm;
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```