```hypothesis
Family: label-rnn (Elman RNN with shared embeddings).
Why: The task is sequential character prediction; RNNs naturally model sequences with parameter sharing across positions, capturing n-gram statistics more efficiently than position-specific models. With 16-byte context, a small RNN (H=64) has ~25k parameters, fitting the 24k training examples, and can learn longer-range dependencies than fixed-window linear models.
Failure indicator: If dev accuracy ≤ 0.5157 or training loss does not decrease significantly below validation loss, the model may be underfitting or overfitting.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H = 64          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x524E4E31  # "RNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    """Return gradient of cross-entropy w.r.t. logits (batch, C)."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(targets)), targets] -= 1.0
    return probs / len(targets)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 16

    rng = np.random.default_rng(SEED)

    # Parameters
    E = (rng.normal(0, 0.01, (256, H))).astype(np.float32)   # embeddings
    W = (rng.normal(0, 0.01, (H, H))).astype(np.float32)     # recurrent
    b = np.zeros(H, np.float32)
    V = (rng.normal(0, 0.01, (C, H))).astype(np.float32)     # output
    c = np.zeros(C, np.float32)

    params = [E, W, b, V, c]
    names  = ['E', 'W', 'b', 'V', 'c']
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    order = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (batch, 16)
            yb = y[idx]          # (batch,)
            batch_size = len(yb)

            # Forward pass
            h = np.zeros((batch_size, H), np.float32)
            hs = [h.copy()]      # store h_0..h_15 for backprop
            for step in range(16):
                emb = E[xb[:, step]]          # (batch, H)
                h = np.maximum(0, emb + h @ W.T + b)  # ReLU
                hs.append(h.copy())
            logits = h @ V.T + c              # (batch, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)   # (batch, C)

            # Backward pass
            dV = dlogits.T @ h + L2 * V       # (C, H)
            dc = dlogits.sum(axis=0)
            dh = dlogits @ V                  # (batch, H)

            dW = np.zeros((H, H), np.float32)
            db = np.zeros(H, np.float32)
            dE = np.zeros((256, H), np.float32)

            for step in reversed(range(16)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                # ReLU derivative
                dh_relu = dh * (h_cur > 0)
                db += dh_relu.sum(axis=0)
                dW += dh_relu.T @ h_prev
                # embedding gradient
                np.add.at(dE, xb[:, step], dh_relu)
                dh = dh_relu @ W

            dW += L2 * W
            dE += L2 * E

            grads = [dE, dW, db, dV, dc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    out = struct.pack("<3i", MAGIC, H, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x524E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int H = hdr[1], C = hdr[2];
    if (H <= 0 || H > 1024 || C != 65) { fprintf(stderr, "bad H or C\n"); return 3; }

    // Expected size: 12 + 4*(256*H + H*H + H + C*H + C)
    long expected = 12 + 4L * (256L*H + 1L*H*H + H + 1L*C*H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 12);
    const float *E = p; p += 256 * H;
    const float *W = p; p += H * H;
    const float *b = p; p += H;
    const float *V = p; p += C * H;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // h = 0
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            unsigned char ch = xi[step];
            const float *e = E + ch * H;
            // h_new = relu(e + W*h + b)
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b[j];
                for (int k = 0; k < H; k++) sum += W[j * H + k] * h[k];
                h_new[j] = sum > 0 ? sum : 0;
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = V*h + c
        for (int j = 0; j < C; j++) {
            float sum = c[j];
            for (int k = 0; k < H; k++) sum += V[j * H + k] * h[k];
            logits[j] = sum;
        }
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```