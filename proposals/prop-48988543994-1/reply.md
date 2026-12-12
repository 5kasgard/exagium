```hypothesis
A small recurrent neural network (RNN) with 32-dim embeddings and 64 hidden units processes the 16-byte context sequentially, capturing long-range dependencies that n-grams and position-wise MLPs miss. The model uses tanh recurrence and a linear output layer trained with Adam on cross-entropy. On TinyShakespeare, character-level RNNs are known to surpass 4-gram Kneser-Ney; we expect dev accuracy >0.52 with ~5k Ir/item. Failure would be dev ≤0.515 or >20k Ir/item.
```

```python
"""RNN family for next-byte prediction: 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Exports weights.bin:
magic=0x524E4E31, d=16, E=32, H=64, C=65; then float32 arrays in order:
emb[256*E], W_ih[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
E = 32          # embedding dim
H = 64          # hidden size
LR = 1e-3
BATCH = 128
EPOCHS = 15
L2 = 1e-5
CLIP = 1.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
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
    # init
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_ih = (rng.normal(0, math.sqrt(2.0/(E+H)), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0/(H+H)), (H, H))).astype(np.float32)
    b_h  = np.zeros(H, np.float32)
    W_ho = (rng.normal(0, math.sqrt(2.0/(H+C)), (H, C))).astype(np.float32)
    b_o  = np.zeros(C, np.float32)
    params = [emb, W_ih, W_hh, b_h, W_ho, b_o]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(batch_x):
        # batch_x: (B, d) uint8
        B = batch_x.shape[0]
        h = np.zeros((B, H), np.float32)
        loss = 0.0
        grads = [np.zeros_like(p) for p in params]
        for step in range(d):
            x = batch_x[:, step]                     # (B,)
            e = emb[x]                               # (B, E)
            # h = tanh(e @ W_ih + h @ W_hh + b_h)
            pre = e @ W_ih + h @ W_hh + b_h
            h = np.tanh(pre, dtype=np.float32)
        # output logits
        logits = h @ W_ho + b_o                      # (B, C)
        # softmax + cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # loss
        batch_y = batch_x  # placeholder, will be replaced
        # we'll compute gradients manually for speed
        return h, logits, probs

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bx, by = X[idx], y[idx]
            B = bx.shape[0]

            # Forward pass storing intermediates for BPTT
            hs = np.zeros((d+1, B, H), np.float32)  # hs[0] = 0
            es = np.zeros((d, B, E), np.float32)
            for step in range(d):
                x = bx[:, step]
                e = emb[x]
                es[step] = e
                pre = e @ W_ih + hs[step] @ W_hh + b_h
                hs[step+1] = np.tanh(pre, dtype=np.float32)

            logits = hs[d] @ W_ho + b_o
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # cross-entropy gradient
            dlogits = probs
            dlogits[np.arange(B), by] -= 1.0
            dlogits /= B

            # Backward pass
            dW_ho = hs[d].T @ dlogits
            db_o  = dlogits.sum(axis=0)
            dh = dlogits @ W_ho.T

            dW_ih = np.zeros_like(W_ih)
            dW_hh = np.zeros_like(W_hh)
            db_h  = np.zeros_like(b_h)
            demb  = np.zeros_like(emb)

            for step in reversed(range(d)):
                # dh is gradient wrt h_{step+1}
                dtanh = dh * (1.0 - hs[step+1]**2)
                db_h += dtanh.sum(axis=0)
                dW_ih += es[step].T @ dtanh
                dW_hh += hs[step].T @ dtanh
                demb[bx[:, step]] += dtanh @ W_ih.T
                dh = dtanh @ W_hh.T

            # L2 regularization gradients
            dW_ih += L2 * W_ih
            dW_hh += L2 * W_hh
            dW_ho += L2 * W_ho

            grads = [demb, dW_ih, dW_hh, db_h, dW_ho, db_o]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x524E4E31  # 'RNN1'
    out = struct.pack("<5i", magic, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* RNN inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index).
 * Weights format: magic(0x524E4E31), d, E, H, C (int32 each), then float32:
 * emb[256*E], W_ih[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]. */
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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 32 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (256L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *W_ih = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h  = p; p += H;
    const float *W_ho = p; p += H * C;
    const float *b_o  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // h_new = tanh(e @ W_ih + h @ W_hh + b_h)
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * W_ih[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ W_ho + b_o
        for (int c = 0; c < C; c++) {
            float sum = b_o[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_ho[j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(logits);
    return 0;
}
```