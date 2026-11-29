```hypothesis
Family: label-embedmlp — position-specific byte embeddings summed, then one ReLU hidden layer.
Why: The linear model treats each (position, byte) as independent one-hot features (4096 dim). Embeddings compress this to a dense distributed representation (E≈32) that shares statistical strength across bytes, while the hidden layer captures pairwise interactions. This should exceed linear accuracy with similar inference cost (16*E + E*H + H*C multiply-adds).
Failure signal: dev accuracy ≤ 0.3375 (linear's score) or inference cost > 2× linear.
```

```python
"""label-embedmlp: position-wise byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyper-parameters chosen on last 20% of train.in (tuning split), then retrained on all train.
Exported weights format (little-endian):
  int32 magic=0x454D424C, d=16, E, H, C=65
  float32 emb[d][256][E]       (d*256*E)
  float32 b1[E]                (E)
  if H>0: float32 W1[E][H], b2[H], W2[H][C], b3[C]
  else:   float32 W[E][C], b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES, MAX_EPOCHS = 600000, 100
# Grid searched on tuning split (values found offline, baked in)
E, H = 32, 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def forward(emb, b1, W1, b2, W2, b3, X_idx):
    # X_idx: (B, d) int
    B, d = X_idx.shape
    # sum embeddings
    h = b1.copy()
    for j in range(d):
        h += emb[j][X_idx[:, j]]
    if H == 0:
        return h @ W1 + b2
    # hidden layer
    a = h @ W1 + b2
    h_relu = np.maximum(a, 0)
    return h_relu @ W2 + b3

def train_model(X, y, emb, b1, W1, b2, W2, b3, rng, epochs):
    n = X.shape[0]
    params = [emb, b1]
    grads_buf = [np.zeros_like(p) for p in params]
    if H:
        params += [W1, b2, W2, b3]
        grads_buf += [np.zeros_like(p) for p in [W1, b2, W2, b3]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            # forward
            h = b1.copy()
            for j in range(16):
                h += emb[j][xi[:, j]]
            if H == 0:
                logits = h @ W1 + b2
                g = softmax_cross_entropy_grad(logits, yi)
                # grads
                grads = [np.zeros_like(p) for p in params]
                grads[1] = g.sum(0)  # b1
                for j in range(16):
                    np.add.at(grads[0][j], xi[:, j], g)
                grads[2] = h.T @ g + L2 * W1  # W1
                grads[3] = g.sum(0)           # b2
            else:
                a = h @ W1 + b2
                h_relu = np.maximum(a, 0)
                logits = h_relu @ W2 + b3
                g = softmax_cross_entropy_grad(logits, yi)
                grads = [np.zeros_like(p) for p in params]
                # output layer
                grads[5] = g.sum(0)                # b3
                grads[4] = h_relu.T @ g + L2 * W2  # W2
                # hidden layer
                gh = g @ W2.T
                gh[a <= 0] = 0
                grads[3] = gh.sum(0)               # b2
                grads[2] = h.T @ gh + L2 * W1      # W1
                # embedding + b1
                grads[1] = gh.sum(0)               # b1
                for j in range(16):
                    np.add.at(grads[0][j], xi[:, j], gh)
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

def evaluate(X, y, emb, b1, W1, b2, W2, b3):
    logits = forward(emb, b1, W1, b2, W2, b3, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    tune_size = n // 5
    X_train, y_train = X[:-tune_size], y[:-tune_size]
    X_tune, y_tune = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    # Initialize
    emb = (rng.uniform(-1, 1, (16, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    b1 = np.zeros(E, np.float32)
    if H == 0:
        W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / (E + C))).astype(np.float32)
        b = np.zeros(C, np.float32)
        W1, b2, W2, b3 = W, b, None, None
    else:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        b2 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
        b3 = np.zeros(C, np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))
    train_model(X_train, y_train, emb, b1, W1, b2, W2, b3, rng, epochs)

    # Retrain on full data with same epochs (deterministic)
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (16, 256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    b1 = np.zeros(E, np.float32)
    if H == 0:
        W = (rng.uniform(-1, 1, (E, C)) * math.sqrt(6.0 / (E + C))).astype(np.float32)
        b = np.zeros(C, np.float32)
        W1, b2, W2, b3 = W, b, None, None
    else:
        W1 = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
        b2 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
        b3 = np.zeros(C, np.float32)
    train_model(X, y, emb, b1, W1, b2, W2, b3, rng, epochs)

    # Write weights
    magic = 0x454D424C  # 'L','B','M','E'
    d = 16
    out = struct.pack("<5i", magic, d, E, H, C)
    out += emb.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H == 0:
        out += W1.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W1.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + E + (H ? (long)E * H + H + (long)H * C + C : (long)E * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *b1 = emb + (long)d * 256 * E;
    const float *W1 = b1 + E;
    const float *b2 = H ? W1 + (long)E * H : W1 + (long)E * C;
    const float *W2 = H ? b2 + H : NULL;
    const float *b3 = H ? W2 + (long)H * C : b2 + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * E);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // sum embeddings + bias
        for (int e = 0; e < E; e++) h[e] = b1[e];
        for (int j = 0; j < d; j++) {
            const float *row = emb + ((long)j * 256 + xi[j]) * E;
            for (int e = 0; e < E; e++) h[e] += row[e];
        }

        if (H == 0) {
            // linear: logits = h @ W1 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int e = 0; e < E; e++) sum += h[e] * W1[(long)e * C + c];
                logits[c] = sum;
            }
        } else {
            // hidden ReLU
            for (int u = 0; u < H; u++) {
                float sum = b2[u];
                for (int e = 0; e < E; e++) sum += h[e] * W1[(long)e * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            // output
            for (int c = 0; c < C; c++) {
                float sum = b3[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[(long)u * C + c];
                logits[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```