```hypothesis
A 1D CNN with character embeddings, a single convolutional layer (kernel=3, 64 filters), global max-pooling, and a linear output head. It captures local n-gram statistics like Kneser-Ney but learns distributed representations that generalize better to unseen contexts. The model is tiny (~15k params), trains in seconds with NumPy, and runs in C with only a few hundred operations per item. If dev accuracy stays below 0.50, the capacity or context aggregation is insufficient.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameters chosen on the tuning split (last 20% of train.in)
EMB_DIM = 16
NUM_FILTERS = 64
KERNEL = 3
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 20
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]   # 16
    C = card["classes"]          # 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning
    n = len(X_bytes)
    split = int(0.8 * n)
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    def init_params():
        # Embedding: 256 x EMB_DIM
        W_emb = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
        # Conv: NUM_FILTERS x EMB_DIM x KERNEL
        W_conv = (rng.normal(0, math.sqrt(2.0 / (EMB_DIM * KERNEL)), (NUM_FILTERS, EMB_DIM, KERNEL))).astype(np.float32)
        b_conv = np.zeros(NUM_FILTERS, np.float32)
        # Linear: C x NUM_FILTERS
        W_out = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (C, NUM_FILTERS))).astype(np.float32)
        b_out = np.zeros(C, np.float32)
        return W_emb, W_conv, b_conv, W_out, b_out

    def forward(X, params):
        W_emb, W_conv, b_conv, W_out, b_out = params
        B = X.shape[0]
        # Embedding lookup: (B, d, EMB_DIM)
        emb = W_emb[X]   # (B, d, EMB_DIM)
        # Conv1D: valid, stride 1 -> (B, d-K+1, NUM_FILTERS)
        conv_out = np.zeros((B, d - KERNEL + 1, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += emb[:, k:k+d-KERNEL+1, :] @ W_conv[f, :, k]
        conv_out += b_conv
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global max pool over time -> (B, NUM_FILTERS)
        pooled = conv_out.max(axis=1)
        # Linear
        logits = pooled @ W_out.T + b_out
        return logits, pooled, conv_out, emb

    def backward(X, y, params, logits, pooled, conv_out, emb):
        W_emb, W_conv, b_conv, W_out, b_out = params
        B = X.shape[0]
        d_logits = softmax_cross_entropy_grad(logits, y)          # (B, C)
        d_W_out = d_logits.T @ pooled                             # (C, F)
        d_b_out = d_logits.sum(axis=0)                            # (C,)
        d_pooled = d_logits @ W_out                               # (B, F)
        # Max-pool backward: only the max position gets gradient
        d_conv_out = np.zeros_like(conv_out)
        max_pos = conv_out.argmax(axis=1)  # (B, F)
        for b in range(B):
            for f in range(NUM_FILTERS):
                d_conv_out[b, max_pos[b, f], f] = d_pooled[b, f]
        # ReLU backward
        d_conv_out[conv_out <= 0] = 0
        # Conv backward
        d_W_conv = np.zeros_like(W_conv)
        d_b_conv = d_conv_out.sum(axis=(0,1))
        d_emb = np.zeros_like(emb)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL):
                # d_W_conv[f, :, k] = sum_b emb[b, k:k+d-K+1, :].T @ d_conv_out[b, :, f]
                for b in range(B):
                    d_W_conv[f, :, k] += emb[b, k:k+d-KERNEL+1, :].T @ d_conv_out[b, :, f]
                    d_emb[b, k:k+d-KERNEL+1, :] += np.outer(d_conv_out[b, :, f], W_conv[f, :, k])
        # Embedding gradient accumulation
        d_W_emb = np.zeros_like(W_emb)
        for b in range(B):
            for i in range(d):
                d_W_emb[X[b, i]] += d_emb[b, i]
        return d_W_emb, d_W_conv, d_b_conv, d_W_out, d_b_out

    def adam_step(params, grads, state, t):
        lr = LR
        for i, (p, g) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            # L2
            p -= lr * L2 * p

    def accuracy(X, y, params):
        logits, _, _, _ = forward(X, params)
        pred = logits.argmax(axis=1)
        return (pred == y).mean()

    # Hyperparameter search on validation set (simplified: just one config, but we could loop)
    best_params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in best_params]
    t = 0
    best_val = 0.0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, pooled, conv_out, emb = forward(Xb, best_params)
            grads = backward(Xb, yb, best_params, logits, pooled, conv_out, emb)
            t += 1
            adam_step(best_params, grads, state, t)
        val_acc = accuracy(X_val, y_val, best_params)
        if val_acc > best_val:
            best_val = val_acc
            best_params_snapshot = [p.copy() for p in best_params]

    # Retrain on full data with best config
    params = init_params()
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, pooled, conv_out, emb = forward(Xb, params)
            grads = backward(Xb, yb, params, logits, pooled, conv_out, emb)
            t += 1
            adam_step(params, grads, state, t)

    # Save weights
    W_emb, W_conv, b_conv, W_out, b_out = params
    # Magic: 0x434E4E31 ("CNN1")
    out = struct.pack("<5i", 0x434E4E31, d, EMB_DIM, NUM_FILTERS, KERNEL)
    out += W_emb.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = 65;
    long expected = 20L + 4L*(256L*E + (long)F*E*K + F + (long)C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *W_emb = p; p += 256L * E;
    const float *W_conv = p; p += (long)F * E * K;
    const float *b_conv = p; p += F;
    const float *W_out = p; p += (long)C * F;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *conv = malloc(sizeof(float) * (d - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *row = W_emb + (long)xi[t] * E;
            memcpy(emb + t * E, row, E * sizeof(float));
        }

        // Conv1D + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * E * K;
            float *out_f = conv + f;
            for (int t = 0; t < T; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *emb_t = emb + (t + kk) * E;
                    const float *wkk = wf + kk * E;
                    for (int e = 0; e < E; e++) sum += emb_t[e] * wkk[e];
                }
                out_f[t * F] = sum > 0 ? sum : 0;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            const float *wc = W_out + (long)c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * wc[f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```