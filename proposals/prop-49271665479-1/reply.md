```hypothesis
Family: label-minirnn. A tiny Elman RNN (tanh, 64 hidden units) with shared input/hidden weights across the 16-byte context. Sequential processing captures local syntax better than fixed-window MLPs or n-grams. With ~28k parameters it fits the 24k training set and should exceed Kneser-Ney's 0.5157 dev accuracy. Failure: dev accuracy ≤ 0.5157.
```
```python
"""label-minirnn: tiny Elman RNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, last 20% of train.in)
H = 64          # hidden size
E = 64          # embedding size (== H)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 1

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

    # Xavier initialization
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    b_h  = np.zeros(H, np.float32)
    W_out = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32).T  # (H, C)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(Xb):
        """Xb: (B, d) uint8 -> logits (B, C), cache for backward"""
        B = Xb.shape[0]
        h = np.zeros((B, H), np.float32)
        cache = []
        for step in range(d):
            x = emb[Xb[:, step]]                 # (B, E)
            a = x @ W_xh.T + h @ W_hh.T + b_h    # (B, H)
            h = np.tanh(a)
            cache.append((x, h, a))
        logits = h @ W_out + b_out                # (B, C)
        return logits, cache

    def loss_grad(logits, yb):
        """Cross-entropy gradient wrt logits"""
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward_batch(Xb)
            dlogits = loss_grad(logits, yb).astype(np.float32)

            # Gradients
            dW_out = cache[-1][1].T @ dlogits          # (H, C)
            db_out = dlogits.sum(axis=0)               # (C,)
            dh = dlogits @ W_out.T                     # (B, H)

            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h  = np.zeros_like(b_h)
            demb  = np.zeros_like(emb)

            for step in reversed(range(d)):
                x, h_t, a_t = cache[step]
                h_prev = cache[step-1][1] if step > 0 else np.zeros((Xb.shape[0], H), np.float32)
                dtanh = (1.0 - h_t * h_t) * dh        # (B, H)

                db_h  += dtanh.sum(axis=0)
                dW_xh += dtanh.T @ x
                dW_hh += dtanh.T @ h_prev

                dx = dtanh @ W_xh
                dh = dtanh @ W_hh

                # scatter-add embedding gradients
                np.add.at(demb, Xb[:, step], dx)

            # L2 regularization gradients
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh
            dW_out += L2 * W_out
            # no L2 on biases or embeddings

            grads = [demb, dW_xh, dW_hh, db_h, dW_out, db_out]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Header: magic(4), version(4), d(4), H(4), E(4), C(4) = 24 bytes
    magic = 0x524E494D  # 'MINR' little-endian
    version = 1
    header = struct.pack("<6i", magic, version, d, H, E, C)
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-minirnn inference: ./infer weights.bin in.rec N
 * Reads N records of 16 bytes each, writes N single-byte class records. */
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x524E494D || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int d = hd[2], H = hd[3], E = hd[4], C = hd[5];
    if (d != 16 || H != 64 || E != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 24
        + 256 * E * sizeof(float)
        + H * E * sizeof(float)
        + H * H * sizeof(float)
        + H * sizeof(float)
        + H * C * sizeof(float)
        + C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 24);
    const float *emb = p; p += 256 * E;
    const float *W_xh = p; p += H * E;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_out = p; p += H * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *a = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *x_emb = emb + xi[step] * E;
            /* a = W_xh * x_emb + W_hh * h + b_h */
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += W_xh[j * E + k2] * x_emb[k2];
                for (int k2 = 0; k2 < H; k2++) sum += W_hh[j * H + k2] * h[k2];
                a[j] = sum;
                h_new[j] = tanhf(a[j]);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        /* logits = W_out^T * h + b_out (W_out stored as (H, C) row-major) */
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int j = 0; j < H; j++) sum += W_out[j * C + c] * h[j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```