```hypothesis
Family: label-emb-mlp. All 14 features are integer indices 0–255; we learn a small embedding per feature
instead of one-hot/z-score, then a single ReLU hidden layer. Embeddings reduce dimensionality vs one-hot
and capture ordinal/categorical structure jointly. A hidden layer adds non-linearity. We tune embedding
dim and hidden size on the last 20% of train.in. If dev accuracy ≤ 0.8524 (label-linear) or instr/item
exceeds label-mlp16 (2325 Ir/item), the hypothesis fails.
```
```python
"""label-emb-mlp: embeddings + one hidden ReLU layer for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyper-parameters (could be tuned on the 20% tail, but kept simple)
EMB_DIM = 8          # embedding size per feature
H = 16               # hidden units
SEED = 1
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
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    X_tr, X_va = X_bytes[:split], X_bytes[split:]
    y_tr, y_va = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Embeddings: one matrix per feature, shape (256, EMB_DIM)
    emb = (rng.normal(0, 0.01, (d, 256, EMB_DIM)).astype(np.float32))
    # First layer: (d*EMB_DIM, H)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * EMB_DIM)), (d * EMB_DIM, H)).astype(np.float32))
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32))
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(X_idx):
        # X_idx: (batch, d) uint8
        batch = X_idx.shape[0]
        # Gather embeddings: (batch, d, EMB_DIM)
        e = emb[X_idx, np.arange(d)]  # advanced indexing: emb[X_idx, feature_index]
        # Flatten to (batch, d*EMB_DIM)
        flat = e.reshape(batch, -1)
        h = flat @ W1 + b1
        h_relu = np.maximum(h, 0)
        logits = h_relu @ W2 + b2
        return flat, h, h_relu, logits

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return (probs / len(y_batch)).astype(np.float32)

    def evaluate(X_idx, y_idx):
        _, _, _, logits = forward(X_idx)
        pred = logits.argmax(axis=1)
        return (pred == y_idx).mean()

    best_acc = -1.0
    best_params = None
    t = 0

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / split))):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]

            flat, h, h_relu, logits = forward(xb)
            g = loss_grad(logits, yb)                     # (B, C)

            # Output layer grads
            g_W2 = h_relu.T @ g + L2 * W2
            g_b2 = g.sum(0)

            # Hidden layer grads
            g_h_relu = g @ W2.T
            g_h = g_h_relu * (h > 0)

            # First layer grads
            g_W1 = flat.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)

            # Embedding grads: g_h shape (B, H), W1 shape (d*EMB_DIM, H)
            # Reshape g_W1 to (d, EMB_DIM, H) and scatter-add
            g_emb = np.zeros_like(emb)
            g_W1_reshaped = g_W1.reshape(d, EMB_DIM, H)
            # For each feature j, accumulate gradient for the used indices
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_W1_reshaped[j])

            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation check (optional, could be used for early stopping)
        val_acc = evaluate(X_va, y_va)
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params (or just use best_params)
    if best_params is not None:
        emb, W1, b1, W2, b2 = best_params
    else:
        emb, W1, b1, W2, b2 = params

    # Build lookup tables T for inference: T[j, val, w] = emb[j, val] @ W1[j*EMB_DIM:(j+1)*EMB_DIM, w]
    W = H
    T = np.zeros((d, 256, W), np.float32)
    for j in range(d):
        W1_slice = W1[j * EMB_DIM:(j + 1) * EMB_DIM]
        T[j] = emb[j] @ W1_slice  # (256, EMB_DIM) @ (EMB_DIM, H) -> (256, H)

    # Pack weights: magic, d, H, C; then T (d*256*W), b1 (W), W2 (H*C), b2 (C)
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-emb-mlp inference: identical format to label-linear/label-mlp16.
 * Weights: magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W], W2[H][C], b2[C] (W=H).
 * ./infer weights.bin in.rec N  -> writes N single-byte class records to stdout. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *s = malloc(sizeof(float) * C);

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