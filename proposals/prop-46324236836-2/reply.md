```hypothesis
Family: label-rnn (small recurrent network with embeddings and tanh).
Why: Next-character prediction from 16-byte context benefits from sequential modeling; an RNN captures variable-order n-grams and long-range dependencies better than linear or shallow MLP baselines. Hidden size 64 keeps parameters (~100k) and compute modest.
Failure: Dev accuracy ≤ 0.3375 (label-linear) or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (can be tuned on validation split)
SEED = 1
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS_GRID = 20
EPOCHS_FULL = 50
H_CHOICES = [32, 64, 128]  # hidden sizes to try

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def xavier_uniform(shape, rng):
    fan_in, fan_out = shape[0], shape[1]
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, shape).astype(np.float32)

def train_rnn(X, y, H, C, epochs, rng, verbose=False):
    n, d = X.shape
    # Parameters
    E = xavier_uniform((256, H), rng)      # embeddings
    W = xavier_uniform((H, H), rng)        # recurrent
    b = np.zeros(H, np.float32)
    V = xavier_uniform((H, C), rng)        # output
    c = np.zeros(C, np.float32)
    params = [E, W, b, V, c]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            hs = []              # store hidden states for BPTT
            for step in range(16):
                emb = E[xb[:, step]]          # (B, H)
                h = np.tanh(emb + h @ W.T + b)
                hs.append(h)
            logits = h @ V.T + c              # (B, C)

            # Loss and gradient on logits
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B               # (B, C)

            # Gradients for output layer
            dV = dlogits.T @ h                # (C, H)
            dc = dlogits.sum(axis=0)          # (C,)
            dh = dlogits @ V                  # (B, H)

            # Gradients for recurrent layer (BPTT)
            dW = np.zeros_like(W)
            db = np.zeros_like(b)
            dE = np.zeros_like(E)
            for step in reversed(range(16)):
                h_t = hs[step]
                h_prev = hs[step-1] if step > 0 else np.zeros((B, H), np.float32)
                dtanh = dh * (1 - h_t * h_t)  # (B, H)
                dW += dtanh.T @ h_prev
                db += dtanh.sum(axis=0)
                # embedding gradient
                np.add.at(dE, xb[:, step], dtanh)
                dh = dtanh @ W

            # Add L2 regularization
            dE += L2 * E
            dW += L2 * W
            dV += L2 * V

            grads = [dE, dW, db, dV, dc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    return params

def evaluate(X, y, params):
    E, W, b, V, c = params
    n = X.shape[0]
    correct = 0
    for i in range(n):
        h = np.zeros(params[1].shape[0], np.float32)  # H
        for step in range(16):
            emb = E[X[i, step]]
            h = np.tanh(emb + h @ W.T + b)
        logits = h @ V.T + c
        pred = np.argmax(logits)
        if pred == y[i]:
            correct += 1
    return correct / n

def write_weights(params, d, H, C, path):
    E, W, b, V, c = params
    magic = 0x524E4E31  # 'RNN1'
    # Layout: E[256*H], W[H*H], b[H], V[H*C], c[C] all float32
    total_floats = 256*H + H*H + H + H*C + C
    header = struct.pack("<3i", magic, H, C)
    body = (E.ravel().astype("<f4").tobytes() +
            W.ravel().astype("<f4").tobytes() +
            b.astype("<f4").tobytes() +
            V.ravel().astype("<f4").tobytes() +
            c.astype("<f4").tobytes())
    # Verify size
    expected = 12 + 4 * total_floats
    actual = len(header) + len(body)
    assert actual == expected, f"Size mismatch: {actual} vs {expected}"
    with open(path, "wb") as f:
        f.write(header)
        f.write(body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    val_size = n // 5
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    best_H, best_acc = H_CHOICES[0], -1.0
    for H in H_CHOICES:
        params = train_rnn(train_X, train_y, H, C, EPOCHS_GRID, rng)
        acc = evaluate(val_X, val_y, params)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Retrain on full data with best H
    final_params = train_rnn(X, y, best_H, C, EPOCHS_FULL, rng)
    write_weights(final_params, d, best_H, C, sys.argv[4])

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
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int H = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    int C = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    if (H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 12 + 4 * (256*H + H*H + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(wb + 12);
    const float *W = E + 256*H;
    const float *b = W + H*H;
    const float *V = b + H;
    const float *c = V + H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < 16; step++) {
            const float *emb = E + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = emb[j] + b[j];
                for (int k = 0; k < H; k++) sum += h[k] * W[j*H + k];
                h[j] = tanhf(sum);
            }
        }
        for (int j = 0; j < C; j++) {
            float sum = c[j];
            for (int k = 0; k < H; k++) sum += h[k] * V[j*H + k];
            logits[j] = sum;
        }
        unsigned char best = 0;
        for (int j = 1; j < C; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits);
    return 0;
}
```