```hypothesis
Family: label-glu (gated linear unit on summed embeddings). Adult has mixed ordinal/categorical features; GLU lets the model learn feature-specific gating cheaply. Expect ~0.860 dev accuracy at ~1.5× label-linear latency. If accuracy ≤0.852 or latency >3× label-linear, the hypothesis fails.
```
```python
"""label-glu: summed per-feature embeddings -> GLU -> linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x474C5531, d, H, C; float32 E[d][256][2H], b_sum[2H], W_out[H][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [8, 16, 32]  # hidden size (GLU input is 2H)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def glu_forward(emb_sum, H):
    a = emb_sum[:, :H]
    b = emb_sum[:, H:]
    return sigmoid(a) * b

def glu_backward(g, a, b):
    s = sigmoid(a)
    da = g * b * s * (1.0 - s)
    db = g * s
    return np.concatenate([da, db], axis=1)

def train_one(X, y, H, rng, n_tune):
    n, d = X.shape
    C = 2
    # embeddings: per feature 256 x 2H
    E = (rng.uniform(-1, 1, (d, 256, 2*H)) * math.sqrt(6.0 / (2*H))).astype(np.float32)
    b_sum = np.zeros(2*H, np.float32)
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    params = [E, b_sum, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_tune_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    tune_idx = slice(n - n_tune, n)
    train_idx = slice(0, n - n_tune)
    for ep in range(epochs):
        order = rng.permutation(train_idx.stop)
        for s in range(0, train_idx.stop, BATCH):
            idx = order[s:s+BATCH]
            z, yy = X[idx], y[idx]
            # forward
            emb_sum = np.zeros((len(idx), 2*H), np.float32)
            for j in range(d):
                emb_sum += E[j, z[:, j]]
            emb_sum += b_sum
            g = glu_forward(emb_sum, H)
            logits = g @ W_out + b_out
            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)
            # backward
            dW_out = g.T @ probs
            db_out = probs.sum(axis=0)
            dg = probs @ W_out.T
            a = emb_sum[:, :H]
            b = emb_sum[:, H:]
            d_emb_sum = glu_backward(dg, a, b)
            db_sum = d_emb_sum.sum(axis=0)
            dE = np.zeros_like(E)
            for j in range(d):
                np.add.at(dE[j], z[:, j], d_emb_sum)
            # L2
            dE += L2 * E
            dW_out += L2 * W_out
            grads = [dE, db_sum, dW_out, db_out]
            # Adam
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # tune eval
        if n_tune:
            emb_sum = np.zeros((n_tune, 2*H), np.float32)
            for j in range(d):
                emb_sum += E[j, X[tune_idx, j]]
            emb_sum += b_sum
            g = glu_forward(emb_sum, H)
            logits = g @ W_out + b_out
            pred = logits.argmax(axis=1)
            acc = (pred == y[tune_idx]).mean()
            if acc > best_tune_acc:
                best_tune_acc = acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        params = best_params
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    n_tune = n // 5  # last 20%
    rng = np.random.default_rng(SEED)
    # choose H on tuning split
    best_H, best_acc = H_CHOICES[0], -1.0
    for H in H_CHOICES:
        params = train_one(X, y, H, np.random.default_rng(SEED), n_tune)
        E, b_sum, W_out, b_out = params
        emb_sum = np.zeros((n_tune, 2*H), np.float32)
        for j in range(d):
            emb_sum += E[j, X[-n_tune:, j]]
        emb_sum += b_sum
        g = glu_forward(emb_sum, H)
        logits = g @ W_out + b_out
        acc = (logits.argmax(axis=1) == y[-n_tune:]).mean()
        if acc > best_acc:
            best_acc, best_H = acc, H
    # final train on all data
    params = train_one(X, y, best_H, np.random.default_rng(SEED), 0)
    E, b_sum, W_out, b_out = params
    # write weights
    out = struct.pack("<4i", 0x474C5531, d, best_H, C)
    out += E.astype("<f4").tobytes()
    out += b_sum.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-glu inference: ./infer weights.bin in.rec N */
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
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x474C5531) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || H <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t E_bytes = (size_t)d * 256 * 2*H * sizeof(float);
    size_t b_sum_bytes = (size_t)2*H * sizeof(float);
    size_t W_out_bytes = (size_t)H * C * sizeof(float);
    size_t b_out_bytes = (size_t)C * sizeof(float);
    long expected = 16 + E_bytes + b_sum_bytes + W_out_bytes + b_out_bytes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *E = (const float*)(hd + 4);
    const float *b_sum = E + (size_t)d * 256 * 2*H;
    const float *W_out = b_sum + 2*H;
    const float *b_out = W_out + (size_t)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * 2*H);
    float *g = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(emb_sum, b_sum, sizeof(float) * 2*H);
        for (int j = 0; j < d; j++) {
            const float *src = E + ((size_t)j * 256 + xi[j]) * 2*H;
            for (int w = 0; w < 2*H; w++) emb_sum[w] += src[w];
        }
        for (int u = 0; u < H; u++) {
            float a = emb_sum[u];
            float b = emb_sum[H + u];
            float s = 1.0f / (1.0f + expf(-a));
            g[u] = s * b;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int u = 0; u < H; u++) sum += g[u] * W_out[(size_t)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```