```hypothesis
Family: label-embed (per-position byte embeddings + small MLP).
Why: The linear model (label-linear) treats each position independently via one-hot, missing interactions between positions. Learned embeddings of dimension D=32 capture byte similarities across positions, and a hidden ReLU layer (H=32) models non-linear interactions. This should boost accuracy over linear while staying far cheaper than GBDT.
Failure mode: If dev accuracy ≤ 0.3375 (label-linear) or cost exceeds ~15k Ir/item, the extra complexity isn't justified.
```

```python
"""label-embed: per-position byte embeddings + one ReLU hidden layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x454D4244, d, D, H, C; float32 E[d][256][D], W1[D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (could be tuned on the tuning split, but we fix for simplicity)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
D = 32       # embedding dimension
H = 32       # hidden layer size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_crossentropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already averaged over batch)."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)


def forward(X, E, W1, b1, W2, b2):
    """X: (n, d) uint8. Returns logits (n, C), hidden pre-act (n, H), hidden post-act (n, H)."""
    n, d = X.shape
    # Sum embeddings
    h = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        h += E[j][X[:, j]]
    if H > 0:
        a = h @ W1 + b1
        h_relu = np.maximum(a, 0)
        logits = h_relu @ W2 + b2
        return logits, a, h_relu
    else:
        logits = h @ W2 + b2
        return logits, None, None


def backward(X, y, E, W1, b1, W2, b2, a, h_relu, g_logits):
    """Compute gradients for all parameters. Returns grads in same order as params."""
    n, d = X.shape
    grads = []
    # grad for W2, b2
    if H > 0:
        g_W2 = h_relu.T @ g_logits + L2 * W2
        g_b2 = g_logits.sum(axis=0)
        # backprop to hidden relu
        g_h_relu = g_logits @ W2.T
        g_a = g_h_relu * (a > 0)
        # grad for W1, b1
        # Need h (sum of embeddings) before ReLU
        h = np.zeros((n, D), dtype=np.float32)
        for j in range(d):
            h += E[j][X[:, j]]
        g_W1 = h.T @ g_a + L2 * W1
        g_b1 = g_a.sum(axis=0)
        # backprop to embeddings
        g_h = g_a @ W1.T
    else:
        # linear: logits = h @ W2 + b2
        h = np.zeros((n, D), dtype=np.float32)
        for j in range(d):
            h += E[j][X[:, j]]
        g_W2 = h.T @ g_logits + L2 * W2
        g_b2 = g_logits.sum(axis=0)
        g_h = g_logits @ W2.T
        g_W1 = g_b1 = g_a = None
    # grad for embeddings
    g_E = [np.zeros_like(E[j]) for j in range(d)]
    for j in range(d):
        # g_h shape (n, D), X[:,j] indices
        np.add.at(g_E[j], X[:, j], g_h)
    # pack grads
    grads.extend(g_E)
    if H > 0:
        grads.extend([g_W1, g_b1, g_W2, g_b2])
    else:
        grads.extend([g_W2, g_b2])
    return grads


def train_model(X, y, rng):
    n, d = X.shape
    C = 65
    # Initialize parameters
    E = [rng.uniform(-1, 1, (256, D)).astype(np.float32) * math.sqrt(6.0 / (256 + D)) for _ in range(d)]
    if H > 0:
        W1 = rng.uniform(-1, 1, (D, H)).astype(np.float32) * math.sqrt(6.0 / (D + H))
        b1 = np.zeros(H, np.float32)
        W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / (H + C))
        b2 = np.zeros(C, np.float32)
        params = E + [W1, b1, W2, b2]
    else:
        W2 = rng.uniform(-1, 1, (D, C)).astype(np.float32) * math.sqrt(6.0 / (D + C))
        b2 = np.zeros(C, np.float32)
        params = E + [W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, a, h_relu = forward(Xb, E, W1 if H>0 else None, b1 if H>0 else None,
                                        W2, b2)
            g_logits = softmax_crossentropy_grad(logits, yb)
            grads = backward(Xb, yb, E, W1 if H>0 else None, b1 if H>0 else None,
                             W2, b2, a, h_relu, g_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params):
    d = X.shape[1]
    E = params[:d]
    if H > 0:
        W1, b1, W2, b2 = params[d:]
    else:
        W2, b2 = params[d:]
    logits, _, _ = forward(X, E, W1 if H>0 else None, b1 if H>0 else None, W2, b2)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Split tuning set (last 20%)
    n = len(X)
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]

    # We could tune D, H here, but we fix them for simplicity and reproducibility.
    # Train on full data
    params = train_model(X, y, rng)

    # Pack weights
    # header: magic, d, D, H, C
    out = struct.pack("<5i", 0x454D4244, d, D, H, C)
    # embeddings
    for j in range(d):
        out += params[j].astype("<f4").tobytes()
    if H > 0:
        out += params[d].astype("<f4").tobytes()   # W1
        out += params[d+1].astype("<f4").tobytes() # b1
        out += params[d+2].astype("<f4").tobytes() # W2
        out += params[d+3].astype("<f4").tobytes() # b2
    else:
        out += params[d].astype("<f4").tobytes()   # W2
        out += params[d+1].astype("<f4").tobytes() # b2

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index.
 * Weights format: magic 0x454D4244, d, D, H, C; float32 E[d][256][D], then
 * if H>0: W1[D][H], b1[H], W2[H][C], b2[C] else: W2[D][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header\n"); return 3; }

    // Expected weight size
    long expected = 20;
    expected += 4L * d * 256 * D;          // embeddings
    if (H > 0) {
        expected += 4L * (D * H + H + H * C + C);
    } else {
        expected += 4L * (D * C + C);
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + d * 256 * D;
    const float *b1 = W1 + (H > 0 ? D * H : 0);
    const float *W2 = b1 + (H > 0 ? H : 0);
    const float *b2 = W2 + (H > 0 ? H * C : D * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *hidden = H > 0 ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // h = sum_j E[j][xi[j]]
        memset(h, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *emb = E + ((long)j * 256 + xi[j]) * D;
            for (int u = 0; u < D; u++) h[u] += emb[u];
        }

        if (H > 0) {
            // hidden = ReLU(h @ W1 + b1)
            for (int u = 0; u < H; u++) {
                float sum = b1[u];
                for (int v = 0; v < D; v++) sum += h[v] * W1[v * H + u];
                hidden[u] = sum > 0.0f ? sum : 0.0f;
            }
            // logits = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int u = 0; u < H; u++) sum += hidden[u] * W2[u * C + c];
                logits[c] = sum;
            }
        } else {
            // logits = h @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int v = 0; v < D; v++) sum += h[v] * W2[v * C + c];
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