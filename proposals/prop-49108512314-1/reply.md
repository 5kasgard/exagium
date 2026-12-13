```hypothesis
Family: label-embed. Shared character embeddings across 16 positions with learned positional embeddings, followed by a small ReLU layer and linear output. Captures character similarities and positional patterns more efficiently than per-position one-hot models, and should generalize better than Kneser-Ney on this fixed-context task. Failure to beat label-kn would indicate that explicit n-gram counting with smoothing is fundamentally superior for short-context character prediction.
```

```python
"""label-embed: shared embeddings + positional embeddings + 1 ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
D = 64          # embedding dimension
H = 128         # hidden size (0 for linear)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]          # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: 256 x D
    E = (rng.normal(0, 1.0/math.sqrt(D), (256, D))).astype(np.float32)
    # Positional embeddings: d x D
    P = (rng.normal(0, 1.0/math.sqrt(D), (d, D))).astype(np.float32)

    if H:
        W1 = (rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [E, P, W1, b1, W2, b2]
    else:
        W = (rng.normal(0, math.sqrt(2.0/D), (D, C))).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [E, P, W, b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        """Compute logits for a batch of indices X_batch (m, d)"""
        m = X_batch.shape[0]
        # acc = sum_j (E[x_j] + P[j])
        acc = np.zeros((m, D), np.float32)
        for j in range(d):
            acc += E[X_batch[:, j]] + P[j]
        if H:
            hidden = np.maximum(acc @ W1 + b1, 0, dtype=np.float32)
            logits = hidden @ W2 + b2
        else:
            logits = acc @ W + b
        return logits, acc

    def softmax_grad(logits, yy):
        """Return gradient of cross-entropy w.r.t logits"""
        m = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(m), yy] -= 1.0
        return probs / m

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, acc = forward(Xb)
            g_logits = softmax_grad(logits, yb)   # (m, C)

            if H:
                # Output layer gradients
                hidden = np.maximum(acc @ W1 + b1, 0)
                g_W2 = hidden.T @ g_logits + L2 * W2
                g_b2 = g_logits.sum(axis=0)
                g_hidden = g_logits @ W2.T
                # ReLU gradient
                g_hidden *= (acc @ W1 + b1 > 0)
                # Hidden layer gradients
                g_W1 = acc.T @ g_hidden + L2 * W1
                g_b1 = g_hidden.sum(axis=0)
                g_acc = g_hidden @ W1.T
            else:
                g_W = acc.T @ g_logits + L2 * W
                g_b = g_logits.sum(axis=0)
                g_acc = g_logits @ W.T

            # Embedding gradients (E and P)
            g_E = np.zeros_like(E)
            g_P = np.zeros_like(P)
            for j in range(d):
                # g_acc flows back to E[x_j] and P[j]
                np.add.at(g_E, Xb[:, j], g_acc)
                g_P[j] += g_acc.sum(axis=0)
            g_E += L2 * E
            g_P += L2 * P

            if H:
                grads = [g_E, g_P, g_W1, g_b1, g_W2, g_b2]
            else:
                grads = [g_E, g_P, g_W, g_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x454D4244 ("EMBD" little-endian)
    magic = 0x454D4244
    header = struct.pack("<5i", magic, d, D, H, C)
    out = header
    out += E.astype("<f4").tobytes()
    out += P.astype("<f4").tobytes()
    if H:
        out += W1.astype("<f4").tobytes()
        out += b1.astype("<f4").tobytes()
        out += W2.astype("<f4").tobytes()
        out += b2.astype("<f4").tobytes()
    else:
        out += W.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embed inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256 || D < 1) { fprintf(stderr, "bad header values\n"); return 3; }

    // Expected weight size
    long expected_floats = (long)256 * D + (long)d * D;
    if (H) {
        expected_floats += (long)D * H + H + (long)H * C + C;
    } else {
        expected_floats += (long)D * C + C;
    }
    if (nw != 20 + 4 * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 20 + 4 * expected_floats);
        return 3;
    }

    const float *E = (const float *)(wb + 20);
    const float *P = E + (long)256 * D;
    const float *W1, *b1, *W2, *b2, *W, *b;
    if (H) {
        W1 = P + (long)d * D;
        b1 = W1 + (long)D * H;
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    } else {
        W = P + (long)d * D;
        b = W + (long)D * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc = sum_j (E[xi[j]] + P[j])
        memset(acc, 0, D * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            for (int k = 0; k < D; k++) acc[k] += e[k] + p[k];
        }

        if (H) {
            // hidden = ReLU(acc @ W1 + b1)
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int k = 0; k < D; k++) sum += acc[k] * W1[(long)k * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            // scores = hidden @ W2 + b2
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                scores[c] = sum;
            }
        } else {
            // scores = acc @ W + b
            for (int c = 0; c < C; c++) {
                float sum = b[c];
                for (int k = 0; k < D; k++) sum += acc[k] * W[(long)k * C + c];
                scores[c] = sum;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc); free(hidden); free(scores); free(wb); if (x) free(x);
    return 0;
}
```