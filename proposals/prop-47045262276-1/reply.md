```hypothesis
Family: label-embedmlp — a shallow MLP with learned byte embeddings (emb_dim=32, hidden=128).
Why: One-hot linear models (label-linear, label-mlp16) ignore sub-byte structure; embeddings capture similarity between characters and reduce input dimension from 4096 to 512, allowing a wider hidden layer within the same compute budget. Kneser-Ney (label-kn) models only local statistics; a small neural net can learn longer-range dependencies in the 16-byte context.
Failure signal: If dev accuracy ≤ 0.5157 (label-kn) or inference cost exceeds label-kn by >2×, the hypothesis is falsified.
```

```python
"""label-embedmlp: MLP with learned byte embeddings for next-char prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: 16 bytes -> embedding (256 x 32) -> concat (512) -> ReLU(128) -> linear(65).
Adam lr=1e-3, L2=1e-4, batch=64, early stopping on last 20% of train.in (file order),
then retrain on full train for the optimal epoch count.
Weights format (little-endian):
  magic=0x454D424D, d=16, emb_dim=32, H=128, C=65
  E[256*emb_dim], W1[(d*emb_dim)*H], b1[H], W2[H*C], b2[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 5
EMB_DIM = 32
H = 128

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already averaged over batch)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def forward(X, E, W1, b1, W2, b2):
    # X: (N, 16) uint8
    emb = E[X]                     # (N, 16, emb_dim)
    flat = emb.reshape(X.shape[0], -1).astype(np.float32)  # (N, 512)
    h = flat @ W1 + b1
    np.maximum(h, 0, out=h)
    logits = h @ W2 + b2
    return logits, h, flat

def train_epoch(X, y, E, W1, b1, W2, b2, rng, state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        logits, h, flat = forward(xb, E, W1, b1, W2, b2)
        g = softmax_cross_entropy_grad(logits, yb)          # (B, C)
        # backprop
        gW2 = h.T @ g + L2 * W2
        gb2 = g.sum(axis=0)
        gh = g @ W2.T
        gh[h == 0] = 0.0                                     # ReLU grad
        gW1 = flat.T @ gh + L2 * W1
        gb1 = gh.sum(axis=0)
        gflat = gh @ W1.T                                    # (B, 512)
        # embedding grads: scatter-add
        gE = np.zeros_like(E)
        gemb = gflat.reshape(BATCH, 16, EMB_DIM)             # (B, 16, emb_dim)
        for pos in range(16):
            bytes_pos = xb[:, pos]
            np.add.at(gE, bytes_pos, gemb[:, pos, :])
        gE += L2 * E
        # Adam update
        t += 1
        params = [E, W1, b1, W2, b2]
        grads  = [gE, gW1, gb1, gW2, gb2]
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return t

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    # init
    E = (rng.normal(0, 0.01, (256, EMB_DIM))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * EMB_DIM)), (d * EMB_DIM, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # split: last 20% for validation (file order)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    t = 0
    patience_cnt = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        t = train_epoch(X_tr, y_tr, E, W1, b1, W2, b2, rng, state, t)
        val_logits, _, _ = forward(X_val, E, W1, b1, W2, b2)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break

    # retrain on full data for best_epoch epochs
    if best_params is not None:
        E, W1, b1, W2, b2 = best_params
    else:
        # fallback: use current params
        pass
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in [E, W1, b1, W2, b2]]
    t = 0
    for _ in range(best_epoch):
        t = train_epoch(X, y, E, W1, b1, W2, b2, rng, state, t)

    # write weights
    magic = 0x454D424D  # 'EMBM'
    hdr = struct.pack("<5i", magic, d, EMB_DIM, H, C)
    out = hdr
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format (little-endian):
 *   uint32 magic=0x454D424D, d=16, emb_dim=32, H=128, C=65
 *   float32 E[256*emb_dim], W1[(d*emb_dim)*H], b1[H], W2[H*C], b2[C] */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb_dim = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || emb_dim != 32 || H != 128 || C != 65) {
        fprintf(stderr, "unexpected dimensions: d=%d emb=%d H=%d C=%d\n", d, emb_dim, H, C); return 3;
    }
    long expected = 20
        + 4L * (256L * emb_dim
                + (long)d * emb_dim * H
                + H
                + (long)H * C
                + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + 256L * emb_dim;
    const float *b1 = W1 + (long)d * emb_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);
    float *emb_concat = malloc(sizeof(float) * d * emb_dim);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // concatenate embeddings
        for (int p = 0; p < d; p++) {
            const float *e = E + (long)xi[p] * emb_dim;
            memcpy(emb_concat + p * emb_dim, e, sizeof(float) * emb_dim);
        }

        // hidden = ReLU(emb_concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int w = 0; w < d * emb_dim; w++) {
                sum += emb_concat[w] * W1[(long)w * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // scores = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[(long)h * C + c];
            }
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```