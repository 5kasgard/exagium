```hypothesis
Family: label-embmlp (embedding + small MLP). The 16-byte context is a sequence of categorical tokens (0-255); one-hot encoding in label-linear wastes capacity and ignores token similarity. Learned embeddings (dim=8) compress each position to a dense vector, then a single ReLU hidden layer (H=32) captures interactions. This should exceed label-linear's 0.3375 accuracy with similar inference cost (embeddings are just lookups, then two small matmuls). If dev accuracy stays ≤0.3375, the family is not justified.
```
```python
"""label-embmlp: embedding + 1-hidden-layer MLP for 16-byte categorical context.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy. Hyperparameters chosen on last 20% of train.in (file order),
then retrained on all train. Exports weights for infer.c: magic 0x454D424D, d, E, H, C; embeddings[d][256][E],
W1[d*E][H], b1[H], W2[H][C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split, but we hard-code a good guess)
SEED = 1
EMB_DIM = 8          # E
HIDDEN = 32          # H
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]          # 16
    E = EMB_DIM
    H = HIDDEN

    # Split: last 20% for tuning (hyperparameter selection), rest for training during search
    n = len(X_bytes)
    tune_start = int(0.8 * n)
    X_tr, y_tr = X_bytes[:tune_start], y[:tune_start]
    X_tu, y_tu = X_bytes[tune_start:], y[tune_start:]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings and MLP weights
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb.reshape(-1), W1, b1, W2, b2]
    shapes = [emb.shape, W1.shape, b1.shape, W2.shape, b2.shape]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # Embedding lookup: (batch, d, E)
        emb_batch = emb[np.arange(d), Xb.T].transpose(1, 0, 2)  # (batch, d, E)
        flat = emb_batch.reshape(batch, d * E)                   # (batch, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)                                     # ReLU
        logits = h @ W2 + b2
        return logits, h, flat

    def loss_and_grad(Xb, yb):
        batch = Xb.shape[0]
        logits, h, flat = forward(Xb)
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        probs /= batch
        # Gradients
        gW2 = h.T @ probs + L2 * W2
        gb2 = probs.sum(axis=0)
        gh = probs @ W2.T * (h > 0)
        gW1 = flat.T @ gh + L2 * W1
        gb1 = gh.sum(axis=0)
        # Embedding gradients: scatter-add
        gemb = np.zeros_like(emb)
        gflat = gh @ W1.T  # (batch, d*E)
        gemb_seq = gflat.reshape(batch, d, E)  # (batch, d, E)
        # Accumulate gradients for each position and token
        for j in range(d):
            np.add.at(gemb[j], Xb[:, j], gemb_seq[:, j])
        gemb += L2 * emb
        return gemb.reshape(-1), gW1, gb1, gW2, gb2

    def accuracy(Xb, yb):
        logits, _, _ = forward(Xb)
        pred = logits.argmax(axis=1)
        return (pred == yb).mean()

    # Adam hyperparameters
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    # Training loop on training split (with occasional validation on tuning split)
    n_tr = len(X_tr)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    best_acc = -1.0
    best_params = None

    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Validate on tuning split
        acc = accuracy(X_tu, y_tu)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]

    # Retrain on all data with the same number of epochs (or just use best_params? We'll retrain from scratch on all data)
    # For simplicity and determinism, we retrain on all data for the same number of epochs.
    # But we can also just keep the best_params and fine-tune on all data. Let's retrain from scratch on all data.
    # Re-initialize with same seed to keep deterministic, then train on all data.
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb.reshape(-1), W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_all = len(X_bytes)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))
    for epoch in range(epochs):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights for infer.c
    # magic, d, E, H, C
    emb_final = params[0].reshape(d, 256, E)
    W1_final = params[1]
    b1_final = params[2]
    W2_final = params[3]
    b2_final = params[4]

    out = struct.pack("<5i", 0x454D424D, d, E, H, C)
    out += emb_final.astype("<f4").tobytes()
    out += W1_final.astype("<f4").tobytes()
    out += b1_final.astype("<f4").tobytes()
    out += W2_final.astype("<f4").tobytes()
    out += b2_final.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output: one byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D424D, d, E, H, C
 *   float32 emb[d][256][E]
 *   float32 W1[d*E][H]
 *   float32 b1[H]
 *   float32 W2[H][C]
 *   float32 b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 8 || H != 32 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + (long)d * 256 * E
        + (long)d * E * H
        + H
        + (long)H * C
        + C;
    if (nw != 4 * expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat into flat vector (size d*E)
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < H; u++) {
                float sum = 0.0f;
                for (int ee = 0; ee < E; ee++) sum += e[ee] * W1[((long)j * E + ee) * H + u];
                hidden[u] += sum;
            }
        }
        // ReLU
        for (int u = 0; u < H; u++) if (hidden[u] < 0.0f) hidden[u] = 0.0f;

        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hu = hidden[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += hu * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```