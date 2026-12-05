```hypothesis
Family: embedding-mlp (positional byte embeddings + one ReLU hidden layer).
Why: Character-level next-byte prediction benefits from distributed representations that capture similarity between characters and positional context. Kneser-Ney is a strong n-gram baseline but cannot generalize beyond observed n-grams; a small MLP with learned embeddings can model longer-range interactions and smooth over unseen contexts. With 16-byte context, 65 classes, and 24k training items, a compact embedding (E=32) and hidden layer (H=128) should exceed Kneser-Ney accuracy while keeping inference fast (≈50k FLOPs/item).
Failure: Dev accuracy ≤ 0.5157 (label‑kn) or instructions/item > 200k.
```

```python
"""Embedding‑MLP for next‑character prediction: positional embeddings + one hidden ReLU layer.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single‑thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format: magic 0x4D4C5045, int32 d,E,H,C; float32 embeddings[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid searched on tuning split
GRID = [
    {"E": 16, "H": 64, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 32, "H": 128, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 32, "H": 256, "lr": 5e-4, "epochs": 30, "batch": 64, "l2": 1e-5},
    {"E": 64, "H": 128, "lr": 1e-3, "epochs": 30, "batch": 64, "l2": 1e-5},
]
MAGIC = 0x4D4C5045  # "EPLM" little‑endian


def read_recs(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def train_eval(X_tr, y_tr, X_val, y_val, C, d, hp, rng):
    E, H, lr, epochs, batch, l2 = hp["E"], hp["H"], hp["lr"], hp["epochs"], hp["batch"], hp["l2"]
    n_tr = X_tr.shape[0]
    # init
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X, emb, W1, b1, W2, b2):
        # X: (n, d) uint8
        n = X.shape[0]
        # concatenated embeddings
        concat = np.zeros((n, d * E), np.float32)
        for j in range(d):
            concat[:, j * E:(j + 1) * E] = emb[j, X[:, j]]
        hidden = np.maximum(concat @ W1 + b1, 0)
        logits = hidden @ W2 + b2
        return logits, hidden, concat

    def backward(X, y, logits, hidden, concat, W1, W2):
        n = X.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(n), y] -= 1.0
        probs /= n
        # grads
        gW2 = hidden.T @ probs
        gb2 = probs.sum(axis=0)
        ghidden = probs @ W2.T
        ghidden[hidden <= 0] = 0.0
        gW1 = concat.T @ ghidden
        gb1 = ghidden.sum(axis=0)
        # embedding grads
        gemb = np.zeros_like(emb)
        for j in range(d):
            idx = X[:, j]
            gj = ghidden[:, j * E:(j + 1) * E]
            np.add.at(gemb[j], idx, gj)
        return [gemb, gW1, gb1, gW2, gb2]

    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, batch):
            idx = order[s:s + batch]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, hidden, concat = forward(Xb, emb, W1, b1, W2, b2)
            grads = backward(Xb, yb, logits, hidden, concat, W1, W2)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + l2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # validation accuracy
    logits_val, _, _ = forward(X_val, emb, W1, b1, W2, b2)
    y_pred = logits_val.argmax(axis=1)
    return accuracy(y_val, y_pred), params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X_all = np.frombuffer(b"".join(read_recs(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in read_recs(sys.argv[3])], dtype=np.int64)
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_hp, best_params = -1, None, None
    for hp in GRID:
        # deterministic per config
        rng_config = np.random.default_rng(SEED + hash(str(hp)) % 2**32)
        acc, params = train_eval(X_tr, y_tr, X_val, y_val, C, d, hp, rng_config)
        if acc > best_acc:
            best_acc, best_hp, best_params = acc, hp, params
    # retrain on all data with best_hp
    rng_final = np.random.default_rng(SEED + 12345)
    _, final_params = train_eval(X_all, y_all, X_all[:1], y_all[:1], C, d, best_hp, rng_final)
    emb, W1, b1, W2, b2 = final_params

    # write weights.bin
    E, H = best_hp["E"], best_hp["H"]
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(emb.astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* Embedding‑MLP inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte = predicted class.
 * Weights format (little‑endian):
 *   uint32 magic (0x4D4C5045), int32 d, E, H, C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H], b1[H]
 *   float32 W2[H][C], b2[C] */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | (uint32_t)buf[*pos+1]<<8 | (uint32_t)buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void write_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, ilen = 0;
    long N = atol(argv[3]);
    if (N == 0) return 0;  // start‑up only

    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *ibuf = slurp(argv[2], &ilen);

    int32_t *hdr = (int32_t *)wbuf;
    if (wlen < 20 || hdr[0] != 0x4D4C5045) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], H = hdr[3], C = hdr[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 256 * E * 4
        + (size_t)d * E * H * 4
        + (size_t)H * 4
        + (size_t)H * C * 4
        + (size_t)C * 4;
    if (wlen != (long)expected) { fprintf(stderr, "weights size mismatch: got %ld, expected %zu\n", wlen, expected); return 3; }

    float *emb = (float *)(wbuf + 20);
    float *W1 = emb + (size_t)d * 256 * E;
    float *b1 = W1 + (size_t)d * E * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (size_t)H * C;

    float *concat = malloc((size_t)d * E * sizeof(float));
    float *hidden = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));
    if (!concat || !hidden || !logits) { fprintf(stderr, "alloc failed\n"); return 3; }

    long pos = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(ibuf, ilen, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld: expected %d bytes, got %u\n", i, d, k); return 3; }

        // concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + rec[j]) * E;
            memcpy(concat + (size_t)j * E, e, E * sizeof(float));
        }

        // hidden = ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k2 = 0; k2 < d * E; k2++) sum += concat[k2] * W1[(size_t)k2 * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        write_rec(stdout, &best, 1);
    }

    free(concat); free(hidden); free(logits);
    free(wbuf); free(ibuf);
    return 0;
}
```