```hypothesis
Family: label-rnn (simple Elman RNN with byte embeddings). Sequential processing captures dependencies in 16-byte context better than fixed-window models; a small RNN (H=128) can model character-level dynamics and beat Kneser-Ney. Failure if dev accuracy ≤ 0.5157 or inference cost > 150k Ir/item.
```

```python
"""label-rnn: simple Elman RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x524E4E31, d, H, C; float32 E[256][H], Wxh[H][H], Whh[H][H], bh[H], Why[H][C], by[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then train on all)
H = 128          # hidden size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 5.0       # gradient clipping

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
    E  = rng.normal(0, 0.01, (256, H)).astype(np.float32)
    Wxh = rng.normal(0, math.sqrt(2.0 / H), (H, H)).astype(np.float32)
    Whh = rng.normal(0, math.sqrt(2.0 / H), (H, H)).astype(np.float32)
    bh  = np.zeros(H, np.float32)
    Why = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    by  = np.zeros(C, np.float32)

    params = [E, Wxh, Whh, bh, Why, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass: embed inputs
            emb = E[xb]          # (B, d, H)
            h = np.zeros((B, H), np.float32)
            # Store hidden states for BPTT
            hs = np.zeros((B, d+1, H), np.float32)
            hs[:,0] = h
            for step in range(d):
                x = emb[:, step]                 # (B, H)
                a = x @ Wxh + h @ Whh + bh       # (B, H)
                h = np.tanh(a)
                hs[:, step+1] = h

            # Output logits
            logits = h @ Why + by                # (B, C)
            # Softmax + cross-entropy
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            epoch_loss += loss * B

            # Backward pass
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dWhy = hs[:, -1].T @ dlogits
            dby  = dlogits.sum(axis=0)
            dh = dlogits @ Why.T                 # (B, H)

            # BPTT through time
            dWxh = np.zeros_like(Wxh)
            dWhh = np.zeros_like(Whh)
            dbh  = np.zeros_like(bh)
            dE   = np.zeros_like(E)

            for step in reversed(range(d)):
                h_prev = hs[:, step]
                h_cur  = hs[:, step+1]
                x = emb[:, step]
                a = x @ Wxh + h_prev @ Whh + bh
                # derivative of tanh
                dtanh = (1 - h_cur * h_cur) * dh
                # gradients for this step
                dWxh += x.T @ dtanh
                dWhh += h_prev.T @ dtanh
                dbh  += dtanh.sum(axis=0)
                dE[xb[:, step]] += dtanh @ Wxh.T
                # propagate to previous hidden
                dh = dtanh @ Whh.T

            # Add L2 regularization gradients (except embeddings and biases)
            dWxh += L2 * Wxh
            dWhh += L2 * Whh
            dWhy += L2 * Why

            # Adam update
            grads = [dE, dWxh, dWhh, dbh, dWhy, dby]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Optional: print progress
        # print(f"epoch {epoch+1}/{EPOCHS} loss {epoch_loss/n:.4f}", file=sys.stderr)

    # Write weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<4i", magic, d, H, C)
    blob = header
    for arr in params:
        blob += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16
        + 4L * (256L * H)          // E
        + 4L * (H * H)             // Wxh
        + 4L * (H * H)             // Whh
        + 4L * H                   // bh
        + 4L * (H * C)             // Why
        + 4L * C;                  // by
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *E   = p; p += 256 * H;
    const float *Wxh = p; p += H * H;
    const float *Whh = p; p += H * H;
    const float *bh  = p; p += H;
    const float *Why = p; p += H * C;
    const float *by  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *emb = (float *)malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // reset hidden state
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            // embedding lookup
            const float *e = E + xi[step] * H;
            // h_new = tanh(e @ Wxh + h @ Whh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k = 0; k < H; k++) {
                    sum += e[k] * Wxh[k * H + j];
                    sum += h[k] * Whh[k * H + j];
                }
                h_new[j] = tanhf(sum);
            }
            // swap
            float *tmp = h; h = h_new; h_new = tmp;
        }
        // logits = h @ Why + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```