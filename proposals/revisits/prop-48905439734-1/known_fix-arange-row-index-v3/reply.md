```hypothesis
Family: label-embed-mlp. A small neural language model with position-specific byte embeddings (16×256×D), one ReLU hidden layer (H), and a softmax output (65). Embeddings capture character similarities; position-specific tables retain order information without recurrence. Beats Kneser-Ney by learning distributed representations and non-linear context interactions. If dev accuracy ≤ 0.51 or inference > 50k Ir/item, the approach fails.
```
```python
"""label-embed-mlp: position-specific embeddings + 1-hidden-layer MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Chooses (D,H,lr,epochs) on last 20% of train.in, then trains on all.
Weights format (little-endian):
  uint32 magic=0x44424D45, int32 d=16, D, H, C=65
  float32 emb[d][256][D]          # position-specific embeddings
  float32 W1[d*D][H], b1[H]       # hidden layer
  float32 W2[H][C], b2[C]         # output layer
"""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 20
GRID = [
    {"D": 8, "H": 64, "lr": 3e-3},
    {"D": 8, "H": 128, "lr": 3e-3},
    {"D": 16, "H": 64, "lr": 1e-3},
    {"D": 16, "H": 128, "lr": 1e-3},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_model(rng, d, D, H, C):
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0/(d*D)), (d*D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X_idx):
    # X_idx: (n, d) uint8
    n, d = X_idx.shape
    # gather embeddings
    x = emb[np.arange(d), X_idx.T].transpose(1,0,2).reshape(n, -1)  # (n, d*D)
    h = x @ W1 + b1
    h = np.maximum(h, 0)
    logits = h @ W2 + b2
    return logits, h, x

def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_split(emb, W1, b1, W2, b2, X_idx, y, lr, epochs, batch, rng):
    n = X_idx.shape[0]
    # Adam state
    params = [emb, W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X_idx[idx], y[idx]
            logits, h, x = forward(emb, W1, b1, W2, b2, xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)  # (b, C)
            # grad W2, b2
            g_W2 = h.T @ g_logits
            g_b2 = g_logits.sum(0)
            # grad h
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0
            # grad W1, b1
            g_W1 = x.T @ g_h
            g_b1 = g_h.sum(0)
            # grad x -> grad emb
            g_x = g_h @ W1.T  # (b, d*D)
            g_emb = np.zeros_like(emb)
            d, D = emb.shape[0], emb.shape[2]
            g_x = g_x.reshape(len(idx), d, D)
            for j in range(d):
                np.add.at(g_emb[j], xb[:, j], g_x[:, j, :])
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = ms[i], vs[i]
                m *= beta1; m += (1-beta1) * gr
                v *= beta2; v += (1-beta2) * gr * gr
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None
    for cfg in GRID:
        D, H, lr = cfg["D"], cfg["H"], cfg["lr"]
        emb, W1, b1, W2, b2 = build_model(rng, d, D, H, C)
        train_split(emb, W1, b1, W2, b2, X_tr, y_tr, lr, MAX_EPOCHS, BATCH, rng)
        logits, _, _ = forward(emb, W1, b1, W2, b2, X_va)
        acc = accuracy(logits, y_va)
        if acc > best_acc:
            best_acc, best_cfg = acc, cfg
            best_params = (emb.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())
        print(f"tune D={D} H={H} lr={lr} -> {acc:.4f}", file=sys.stderr)

    # retrain on all data with best config
    D, H, lr = best_cfg["D"], best_cfg["H"], best_cfg["lr"]
    emb, W1, b1, W2, b2 = build_model(rng, d, D, H, C)
    train_split(emb, W1, b1, W2, b2, X, y, lr, MAX_EPOCHS, BATCH, rng)
    print(f"final D={D} H={H} lr={lr}", file=sys.stderr)

    # write weights
    magic = 0x44424D45  # 'EMBD' little-endian
    out = struct.pack("<4i", magic, d, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-embed-mlp infer: ./infer weights.bin in.rec N
 * Input: d=16 bytes per record. Output: 1 byte class index (argmax). */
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
    if (nw < 20 || hd[0] != 0x44424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + (long)d*256*D + (long)d*D*H + H + (long)H*C + C;
    expected *= 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d*256*D;
    const float *b1 = W1 + (long)d*D*H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float)*H);
    float *logits = malloc(sizeof(float)*C);
    unsigned char *xemb = malloc(sizeof(float)*d*D);  // reused as float buffer

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // gather embeddings
        float *dst = (float *)xemb;
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j*256 + xi[j]) * D;
            memcpy(dst, src, D*sizeof(float));
            dst += D;
        }

        // hidden = ReLU(xemb @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int m = 0; m < d*D; m++) sum += xemb[m] * W1[(long)m*H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```