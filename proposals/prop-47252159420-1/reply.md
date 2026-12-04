```hypothesis
We propose "label-embed": a position-wise embedding model that learns dense vectors for each byte at each of the 16 context positions, applies a position-specific feedforward layer with ReLU, sums across positions, and predicts with a linear output layer. This captures local byte similarities and non-linear interactions while staying parameter-efficient (~200k params). We expect it to beat Kneser-Ney (0.5157) by leveraging distributed representations. If dev accuracy is below 0.50, the hypothesis fails.
```
```python
"""label-embed: position-wise embedding + ReLU + sum + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
D = 32          # embedding dimension
H = 128         # hidden dimension
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: [d, 256, D]
    E = rng.normal(0, 1/math.sqrt(D), size=(d, 256, D)).astype(np.float32)
    # Position-specific weights: [d, D, H]
    W_pos = rng.normal(0, math.sqrt(6.0/(D+H)), size=(d, D, H)).astype(np.float32)
    b_pos = np.zeros((d, H), dtype=np.float32)
    # Output layer: [H, C]
    W_out = rng.normal(0, math.sqrt(6.0/(H+C)), size=(H, C)).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    params = [E, W_pos, b_pos, W_out, b_out]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        h_sum = np.zeros((B, H), dtype=np.float32)
        # Store intermediate for backward
        emb_vals = []      # list of (B, D)
        hidden_pre = []    # list of (B, H) before ReLU
        hidden = []        # list of (B, H) after ReLU
        for j in range(d):
            # Embedding lookup
            emb = E[j, X_batch[:, j]]          # (B, D)
            emb_vals.append(emb)
            # Linear
            pre = emb @ W_pos[j] + b_pos[j]    # (B, H)
            hidden_pre.append(pre)
            # ReLU
            hid = np.maximum(pre, 0)
            hidden.append(hid)
            h_sum += hid
        # Output
        logits = h_sum @ W_out + b_out         # (B, C)
        return logits, (emb_vals, hidden_pre, hidden, h_sum)

    def loss_and_grad(X_batch, y_batch):
        B = X_batch.shape[0]
        logits, cache = forward(X_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Backprop
        emb_vals, hidden_pre, hidden, h_sum = cache
        # Output layer
        dW_out = h_sum.T @ dlogits + L2 * W_out
        db_out = dlogits.sum(axis=0)
        dh_sum = dlogits @ W_out.T

        # Position-specific layers
        dE = np.zeros_like(E)
        dW_pos = np.zeros_like(W_pos)
        db_pos = np.zeros_like(b_pos)

        for j in range(d):
            dh = dh_sum                       # (B, H)
            # ReLU gradient
            dh[hidden_pre[j] <= 0] = 0.0
            # Linear gradient
            dW_pos[j] = emb_vals[j].T @ dh + L2 * W_pos[j]
            db_pos[j] = dh.sum(axis=0)
            demb = dh @ W_pos[j].T            # (B, D)
            # Scatter embedding gradients
            for b_idx in range(B):
                dE[j, X_batch[b_idx, j]] += demb[b_idx]
        return loss, [dE, dW_pos, db_pos, dW_out, db_out]

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = indices[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Optional: print progress
        # print(f"epoch {epoch+1}: loss={epoch_loss/batches:.4f}")

    # Pack weights
    # magic: 0x454D4244 ("EMBD" little-endian)
    out = struct.pack("<5i", 0x454D4244, d, D, H, C)
    # Embeddings: d * 256 * D floats
    out += E.astype("<f4").tobytes()
    # Position weights: d * D * H floats
    out += W_pos.astype("<f4").tobytes()
    # Position biases: d * H floats
    out += b_pos.astype("<f4").tobytes()
    # Output weights: H * C floats
    out += W_out.astype("<f4").tobytes()
    # Output biases: C floats
    out += b_out.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // Expected size: 20 + 4*(d*256*D + d*D*H + d*H + H*C + C)
    long expected = 20 + 4L * ((long)d * 256 * D + (long)d * D * H + (long)d * H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W_pos = E + (long)d * 256 * D;
    const float *b_pos = W_pos + (long)d * D * H;
    const float *W_out = b_pos + (long)d * H;
    const float *b_out = W_out + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_sum = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *emb = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h_sum, 0, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *emb_row = E + ((long)j * 256 + xi[j]) * D;
            const float *Wj = W_pos + (long)j * D * H;
            const float *bj = b_pos + (long)j * H;
            // emb = emb_row (D)
            memcpy(emb, emb_row, D * sizeof(float));
            // hidden = ReLU(emb @ Wj + bj)
            for (int h = 0; h < H; h++) {
                float sum = bj[h];
                for (int dd = 0; dd < D; dd++) sum += emb[dd] * Wj[(long)dd * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
                h_sum[h] += hidden[h];
            }
        }
        // logits = h_sum @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int h = 0; h < H; h++) sum += h_sum[h] * W_out[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h_sum); free(logits); free(emb); free(hidden);
    if (x) free(x);
    return 0;
}
```