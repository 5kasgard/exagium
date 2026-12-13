```hypothesis
Family: label-embed (low-dimensional embeddings per feature value + linear classifier).
Why: The adult dataset has 14 byte features (ordinal quantized to 255 bins, categorical indices). A linear model on one-hot encodings (label-linear) ignores similarities between categories. Embeddings map each of the 256 values per feature to a dense vector (size E=8), allowing the model to learn shared representations and capture non-linear interactions at inference cost of only ~14*E additions + E*2 multiplications per item. This should beat label-linear (0.8524) while staying far cheaper than GBDT/MLP.
Failure signal: If dev accuracy ≤ 0.8524, the embedding approach does not help for this task.
```

```python
"""label-embed: per-feature-value embeddings + linear classifier.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameter E (embedding dim) chosen on last 20% of train.in (tuning split), then trained on all data.
Weights format: magic 0x454D4244, d, E, C; float32 embeddings[d][256][E], W_out[E][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 30
VALID_FRAC = 0.2
E_CANDIDATES = [4, 8, 16]  # embedding dimensions to try on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, E, C, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n, d = X.shape
    # embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W_out = (rng.normal(0, 0.01, (E, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [emb, W_out, b_out]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            xb, yb = X[idx], y[idx]
            # forward
            # sum embeddings: (batch, E)
            h = np.zeros((len(yb), E), np.float32)
            for j in range(d):
                h += emb[j, xb[:, j]]
            logits = h @ W_out + b_out  # (batch, C)
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)  # (batch, C)
            # gradients
            grad_W_out = h.T @ grad_logits + l2 * W_out
            grad_b_out = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_out.T  # (batch, E)
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # accumulate gradients for each feature value
                np.add.at(grad_emb[j], xb[:, j], grad_h)
            grad_emb += l2 * emb
            grads = [grad_emb, grad_W_out, grad_b_out]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return emb, W_out, b_out


def evaluate(X, y, emb, W_out, b_out):
    n, d = X.shape
    h = np.zeros((n, emb.shape[2]), np.float32)
    for j in range(d):
        h += emb[j, X[:, j]]
    logits = h @ W_out + b_out
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # split: last 20% for validation (tuning split)
    n = len(X)
    val_start = int(n * (1 - VALID_FRAC))
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    best_E, best_acc = None, -1
    for E in E_CANDIDATES:
        emb, W_out, b_out = train_model(X_train, y_train, E, C, epochs=5, rng=rng)
        acc = evaluate(X_val, y_val, emb, W_out, b_out)
        if acc > best_acc:
            best_acc, best_E = acc, E

    # retrain on full data with best_E
    emb, W_out, b_out = train_model(X, y, best_E, C, epochs=MAX_EPOCHS, rng=rng)

    # write weights
    magic = 0x454D4244  # "DBME" in little-endian
    out = struct.pack("<4i", magic, d, best_E, C)
    out += emb.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class index).
 * Weights format: magic 0x454D4244, int32 d, E, C; float32 emb[d][256][E], W_out[E][C], b_out[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *len = ftell(f);
    fseek(f, 0, SEEK_SET);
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

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, (len>>8)&255, (len>>16)&255, (len>>24)&255};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    int32_t *hdr = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hdr[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], E = hdr[2], C = hdr[3];
    if (d <= 0 || E <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * E + (long)E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hdr + 4);
    const float *W_out = emb + (long)d * 256 * E;
    const float *b_out = W_out + (long)E * C;

    unsigned char *x = NULL;
    long N = atol(argv[3]);
    if (N) x = slurp(argv[2], &nx);
    long pos = 0;

    float *acc = (float *)calloc(E, sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld: %u bytes, expected %d\n", i, k, d); return 3; }

        // zero accumulator
        for (int e = 0; e < E; e++) acc[e] = 0.0f;
        // sum embeddings
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) acc[e] += eptr[e];
        }
        // linear output
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int e = 0; e < E; e++) {
            float ae = acc[e];
            for (int c = 0; c < C; c++) scores[c] += ae * W_out[(long)e * C + c];
        }
        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```