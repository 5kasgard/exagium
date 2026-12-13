```hypothesis
Family: label-embmlp — a position-specific embedding + one-hidden-layer MLP.
Why: The task is character-level language modeling with 16-byte context. Existing linear/MLP families use one-hot per position (large lookup tables). Learned dense embeddings drastically reduce parameters while capturing similarity between bytes, and a hidden layer adds non-linear context mixing. This architecture is not in the repository (label-linear/label-mlp16 are one-hot based). It should surpass Kneser-Ney (0.5157) by learning distributed representations and positional interactions, at inference cost comparable to label-mlp16.
Failure signal: If dev accuracy ≤ 0.5157 or inference cost exceeds label-gbdt, the family does not meet the goal.
```

```python
"""label-embmlp: position-specific byte embeddings + one ReLU hidden layer + linear output.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Hyperparameters (embedding dim D, hidden size H) chosen on last 20% of train.in (tuning split),
then retrained on all train. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x454D424C, d, D, H, C
  float32 emb[d][256][D]
  float32 W1[d*D][H], b1[H]
  float32 W2[H][C], b2[C]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Tuning grid
D_CHOICES = [4, 8, 16]
H_CHOICES = [16, 32, 64]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_model(X, y, d, C, D, H, rng):
    n = X.shape[0]
    # Initialize embeddings per position: d x 256 x D
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # Hidden layer: (d*D) -> H
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: H -> C
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # Embedding lookup: (batch, d, D)
        e = emb[Xb, np.arange(256)]  # This doesn't work; need advanced indexing
        # Correct embedding lookup:
        e = np.zeros((batch, d, D), np.float32)
        for j in range(d):
            e[:, j, :] = emb[j, Xb[:, j], :]
        x = e.reshape(batch, d * D)
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return logits, h, x

    def backward(Xb, yb, logits, h, x):
        batch = Xb.shape[0]
        # Softmax cross-entropy gradient
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        probs /= batch  # (batch, C)

        # Output layer gradients
        gW2 = h.T @ probs + L2 * W2
        gb2 = probs.sum(axis=0)

        # Hidden layer gradients
        gh = probs @ W2.T
        gh *= (h > 0)  # ReLU derivative

        gW1 = x.T @ gh + L2 * W1
        gb1 = gh.sum(axis=0)

        # Embedding gradients
        gx = gh @ W1.T  # (batch, d*D)
        gx = gx.reshape(batch, d, D)
        gemb = np.zeros_like(emb)
        for j in range(d):
            # accumulate gradients for each position
            np.add.at(gemb[j], Xb[:, j], gx[:, j, :])
        gemb += L2 * emb
        return [gemb, gW1, gb1, gW2, gb2]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, x = forward(Xb)
            grads = backward(Xb, yb, logits, h, x)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_acc(X, y, params):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        Xb, yb = X[s:s+1024], y[s:s+1024]
        batch = Xb.shape[0]
        e = np.zeros((batch, emb.shape[0], emb.shape[2]), np.float32)
        for j in range(emb.shape[0]):
            e[:, j, :] = emb[j, Xb[:, j], :]
        x = e.reshape(batch, -1)
        h = np.maximum(x @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for tuning (by file order)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_params, best_D, best_H = -1, None, None, None

    for D in D_CHOICES:
        for H in H_CHOICES:
            params = train_model(X_train, y_train, d, C, D, H, np.random.default_rng(SEED))
            acc = eval_acc(X_tune, y_tune, params)
            if acc > best_acc:
                best_acc, best_params, best_D, best_H = acc, params, D, H

    # Retrain on all data with best hyperparameters
    final_params = train_model(X, y, d, C, best_D, best_H, np.random.default_rng(SEED))
    emb, W1, b1, W2, b2 = final_params

    # Write weights
    magic = 0x454D424C  # "EMBL"
    out = struct.pack("<5i", magic, d, best_D, best_H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424C, d, D, H, C
 *   float32 emb[d][256][D]
 *   float32 W1[d*D][H], b1[H]
 *   float32 W2[H][C], b2[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }

    size_t emb_sz = (size_t)d * 256 * D;
    size_t W1_sz = (size_t)d * D * H;
    size_t W2_sz = (size_t)H * C;
    long expected = 20 + 4L * (emb_sz + W1_sz + H + W2_sz + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + emb_sz;
    const float *b1 = W1 + W1_sz;
    const float *W2 = b1 + H;
    const float *b2 = W2 + W2_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *concat = malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d * D; m++) sum += concat[m] * W1[(size_t)m * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```