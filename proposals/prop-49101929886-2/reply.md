```hypothesis
Family: label-emb (factorized embeddings + optional shallow ReLU). Each of the 14 byte features gets a 256×E embedding table; embeddings are summed and fed to a hidden layer of size H (ReLU) then a 2-class linear output. Captures feature interactions at O(d·E + E·H + H·C) ops, cheaper than MLP16's full one-hot expansion. Expect to beat label-linear (0.8524) and approach label-mlp16 (0.8591) with lower Ir/item. Failure if dev accuracy ≤ label-linear or cost exceeds label-mlp16.
```
```python
"""label-emb: factorized embeddings + optional shallow ReLU for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x454D4231 ('EMB1')
  int32 d, E, H, C
  float32 emb[d][256][E]
  if H>0: float32 W1[E][H], b1[H], W2[H][C], b2[C]
  else:   float32 V[E][C], b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
E = 16          # embedding dimension
H = 16          # hidden layer size (0 for linear)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
EPOCHS = 20
VAL_FRAC = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    # Load all training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for validation (file order)
    val_start = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X_bytes[:val_start], y[:val_start]
    X_val, y_val = X_bytes[val_start:], y[val_start:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)

    if H > 0:
        W1 = rng.normal(0, math.sqrt(2.0 / E), size=(E, H)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [emb, W1, b1, W2, b2]
    else:
        V = rng.normal(0, math.sqrt(2.0 / E), size=(E, C)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [emb, V, b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch, emb, H, W1, b1, W2, b2, V, b):
        # X_batch: (m, d) uint8
        m = X_batch.shape[0]
        # Sum embeddings: (m, E)
        x = np.zeros((m, E), dtype=np.float32)
        for j in range(d):
            x += emb[j, X_batch[:, j]]
        if H > 0:
            h = np.maximum(x @ W1 + b1, 0)  # (m, H)
            logits = h @ W2 + b2
        else:
            logits = x @ V + b
        return logits, x

    def loss_grad(logits, y_batch):
        m = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(m), y_batch] -= 1.0
        return probs / m  # (m, C)

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y[idx]
            m = len(yb)

            # Forward
            if H > 0:
                logits, x = forward(Xb, emb, H, W1, b1, W2, b2, None, None)
            else:
                logits, x = forward(Xb, emb, 0, None, None, None, None, V, b)

            g = loss_grad(logits, yb)  # (m, C)

            # Backward
            if H > 0:
                # Output layer
                gW2 = x.T @ g if H == 0 else (np.maximum(x @ W1 + b1, 0)).T @ g
                gb2 = g.sum(axis=0)
                # Hidden layer
                h = np.maximum(x @ W1 + b1, 0)
                gh = g @ W2.T * (h > 0)
                gW1 = x.T @ gh
                gb1 = gh.sum(axis=0)
                # Embeddings
                gemb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(gemb[j], Xb[:, j], gh @ W1.T)
                grads = [gemb + L2 * emb, gW1 + L2 * W1, gb1, gW2 + L2 * W2, gb2]
            else:
                gV = x.T @ g
                gb = g.sum(axis=0)
                gemb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(gemb[j], Xb[:, j], g @ V.T)
                grads = [gemb + L2 * emb, gV + L2 * V, gb]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_adam, v_adam = state[i]
                m_adam *= 0.9; m_adam += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        if H > 0:
            val_logits, _ = forward(X_val, emb, H, W1, b1, W2, b2, None, None)
        else:
            val_logits, _ = forward(X_val, emb, 0, None, None, None, None, V, b)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data using best hyperparameters (same epochs)
    # We simply continue training on full data from the best checkpoint
    params = best_params
    if H > 0:
        emb, W1, b1, W2, b2 = params
    else:
        emb, V, b = params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            m = len(yb)

            if H > 0:
                logits, x = forward(Xb, emb, H, W1, b1, W2, b2, None, None)
            else:
                logits, x = forward(Xb, emb, 0, None, None, None, None, V, b)

            g = loss_grad(logits, yb)

            if H > 0:
                h = np.maximum(x @ W1 + b1, 0)
                gW2 = h.T @ g; gb2 = g.sum(axis=0)
                gh = g @ W2.T * (h > 0)
                gW1 = x.T @ gh; gb1 = gh.sum(axis=0)
                gemb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(gemb[j], Xb[:, j], gh @ W1.T)
                grads = [gemb + L2 * emb, gW1 + L2 * W1, gb1, gW2 + L2 * W2, gb2]
            else:
                gV = x.T @ g; gb = g.sum(axis=0)
                gemb = np.zeros_like(emb)
                for j in range(d):
                    np.add.at(gemb[j], Xb[:, j], g @ V.T)
                grads = [gemb + L2 * emb, gV + L2 * V, gb]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_adam, v_adam = state[i]
                m_adam *= 0.9; m_adam += 0.1 * gr
                v_adam *= 0.999; v_adam += 0.001 * gr * gr
                m_hat = m_adam / (1 - 0.9 ** t)
                v_hat = v_adam / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = bytearray()
    out += struct.pack("<5i", 0x454D4231, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    if H > 0:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += V.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0 or 1).
 * Weight format (little-endian):
 *   uint32 magic=0x454D4231, int32 d, E, H, C
 *   float32 emb[d][256][E]
 *   if H>0: float32 W1[E][H], b1[H], W2[H][C], b2[C]
 *   else:   float32 V[E][C], b[C] */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || C <= 0 || C > 256 || H < 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size
    long expected = 20L + 4L * d * 256 * E;
    if (H > 0) expected += 4L * (E * H + H + H * C + C);
    else       expected += 4L * (E * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = NULL, *b1 = NULL, *W2 = NULL, *b2 = NULL, *V = NULL, *b = NULL;
    if (H > 0) {
        W1 = emb + (long)d * 256 * E;
        b1 = W1 + (long)E * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        V = emb + (long)d * 256 * E;
        b = V + (long)E * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings
        for (int e = 0; e < E; e++) sum[e] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *eptr = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) sum[e] += eptr[e];
        }

        if (H > 0) {
            // hidden layer with ReLU
            for (int h = 0; h < H; h++) {
                float val = b1[h];
                for (int e = 0; e < E; e++) val += sum[e] * W1[(long)e * H + h];
                hidden[h] = val > 0.0f ? val : 0.0f;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float val = b2[c];
                for (int h = 0; h < H; h++) val += hidden[h] * W2[(long)h * C + c];
                scores[c] = val;
            }
        } else {
            // linear
            for (int c = 0; c < C; c++) {
                float val = b[c];
                for (int e = 0; e < E; e++) val += sum[e] * V[(long)e * C + c];
                scores[c] = val;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```