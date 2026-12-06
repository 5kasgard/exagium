```hypothesis
Family: label-mlp8 (one-hidden-layer MLP with 8 ReLU units, table-encoded inputs).
Why: On optdigits, label-mlp16 (16 units) achieves 0.9770 but costs 1.7× linear. A smaller hidden layer (8 units) should retain most of the non-linear advantage while reducing compute to near-linear levels (≈590 vs 640 multiply-adds per item). Tuning H on the validation split (last 20% of train) will select the best capacity.
Failure: If dev accuracy ≤ 0.9613 (linear) or Ir/item ≥ 5058 (linear), the model does not meet the goal.
```

```python
"""Table family for any label task whose items are fixed-size bytes.
Train: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, stdlib + numpy only.
Encodes ordinal features by z-scoring, categorical by one-hot.
Trains a one-hidden-layer MLP (ReLU) with Adam; hidden size chosen on
the last 20% of train.in (file order), then retrained on all data.
Exported as per-byte lookup tables: int32 magic 0x54424C31, d, H, C;
float32 T[d][256][W], b1[W]; if H: float32 W2[H][C], b2[C]
(W = H if H>0 else C)."""
import json
import math
import struct
import sys

import numpy as np

# Fixed hyperparameters (same as label-linear example)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8

# Candidate hidden sizes to try on the tuning split
CANDIDATE_H = [4, 8, 12, 16]


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4 : i + 4 + k])
        i += 4 + k
    return out


def compute_encodings(X, types):
    """Return list of encoding matrices E_j (256 x dim_j) for each feature."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def apply_encodings(X, enc):
    """Concatenate encoded features to form design matrix Z."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def train_model(Z, y, H, C, rng):
    """Train MLP on given data, return parameters (W1, b1, W2, b2)."""
    n, k = Z.shape
    W = H if H else C
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s : s + BATCH]
            z, yy = Z[idx], y[idx]

            def softmax_grad(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [
                    z.T @ gh + L2 * W1,
                    gh.sum(0),
                    h.T @ g + L2 * W2,
                    g.sum(0),
                ]
            else:
                g = softmax_grad(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1
                m += (1 - BETA1) * gr
                v *= BETA2
                v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1**t)
                v_hat = v / (1 - BETA2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    if H:
        return params[0], params[1], params[2], params[3]
    else:
        return params[0], params[1], None, None


def predict(Z, params, H, C):
    """Return predicted class indices for Z."""
    W1, b1, W2, b2 = params
    if H:
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        scores = h @ W2 + b2
    else:
        scores = Z @ W1 + b1
    return scores.argmax(axis=1).astype(np.int64)


def build_tables(enc, W1, H, C):
    """Construct lookup tables T from encodings and W1."""
    W = H if H else C
    off = 0
    T = []
    for E in enc:
        # E is (256, dim_j), W1[off:off+dim_j] is (dim_j, W)
        T.append((E.astype(np.float32) @ W1[off : off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    return T


def write_weights(d, H, C, T, b1, W2, b2, out_path):
    """Write weights.bin in the table format."""
    W = H if H else C
    magic = 0x54424C31
    header = struct.pack("<4i", magic, d, H, C)
    body = np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        body += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    with open(out_path, "wb") as f:
        f.write(header + body)


def main():
    card_path, train_in, train_key, weights_out = sys.argv[1:5]

    card = json.load(open(card_path))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    X = np.frombuffer(b"".join(read_records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(train_key)], dtype=np.int64)
    n = len(X)

    # Split: last 20% for tuning (validation)
    val_start = int(0.8 * n)
    train_idx = np.arange(val_start)
    val_idx = np.arange(val_start, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_H = None
    best_acc = -1.0
    best_params = None
    best_enc = None

    for H in CANDIDATE_H:
        # Deterministic RNG for each candidate
        rng = np.random.default_rng(SEED + H * 100)

        # Compute encodings on training split only
        enc = compute_encodings(X_train, types)
        Z_train = apply_encodings(X_train, enc)
        Z_val = apply_encodings(X_val, enc)

        # Train
        params = train_model(Z_train, y_train, H, C, rng)

        # Evaluate
        preds = predict(Z_val, params, H, C)
        acc = (preds == y_val).mean()

        if acc > best_acc or (acc == best_acc and H < best_H):
            best_acc = acc
            best_H = H
            best_params = params
            best_enc = enc

    # Retrain on full dataset with best_H
    rng = np.random.default_rng(SEED)
    enc_full = compute_encodings(X, types)
    Z_full = apply_encodings(X, enc_full)
    final_params = train_model(Z_full, y, best_H, C, rng)

    # Build tables and write
    T = build_tables(enc_full, final_params[0], best_H, C)
    write_weights(d, best_H, C, T, final_params[1], final_params[2], final_params[3], weights_out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```