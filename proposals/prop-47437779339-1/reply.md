```hypothesis
Family: label-rnn (simple Elman RNN with shared embeddings). 
Why: Character-level language modeling benefits from sequential processing; an RNN captures positional dependencies and generalizes better than fixed-context n-grams or bag-of-positions models. With 16-byte context, a small RNN (embed=32, hidden=64) should exceed the interpolated Kneser-Ney baseline (0.5157) while staying fast. 
Failure signal: Dev accuracy ≤ 0.52 or inference cost > 2× label-linear without accuracy gain.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Architecture: 16-step RNN, embedding 256->32, hidden 64, output 65. Adam lr=3e-3, L2=1e-4, batch=64, epochs=20.
Weights format (little-endian):
  int32 magic=0x524E4E4C ('LNNR'), d=16, E=32, H=64, C=65
  float32 embed[256*E], W_ih[E*H], W_hh[H*H], b_h[H], W_ho[H*C], b_o[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
E, H = 32, 64          # embedding dim, hidden size
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 20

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
    # Xavier init
    embed = (rng.normal(0, math.sqrt(1/256), (256, E))).astype(np.float32)
    W_ih  = (rng.normal(0, math.sqrt(1/E), (E, H))).astype(np.float32)
    W_hh  = (rng.normal(0, math.sqrt(1/H), (H, H))).astype(np.float32)
    b_h   = np.zeros(H, np.float32)
    W_ho  = (rng.normal(0, math.sqrt(1/H), (H, C))).astype(np.float32)
    b_o   = np.zeros(C, np.float32)
    params = [embed, W_ih, W_hh, b_h, W_ho, b_o]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            h = np.zeros((B, H), np.float32)
            hs = []              # store hidden states for BPTT
            for step in range(d):
                e = embed[xb[:, step]]          # (B, E)
                h = np.tanh(e @ W_ih + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_ho + b_o             # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                          # dL/dlogits

            # Backward
            grad_W_ho = hs[-1].T @ probs        # (H, C)
            grad_b_o  = probs.sum(axis=0)       # (C,)
            dh = probs @ W_ho.T                 # (B, H)

            grad_W_ih = np.zeros_like(W_ih)
            grad_W_hh = np.zeros_like(W_hh)
            grad_b_h  = np.zeros_like(b_h)
            grad_embed = np.zeros_like(embed)

            for step in reversed(range(d)):
                h_t = hs[step]
                tanh_grad = 1.0 - h_t * h_t
                dh *= tanh_grad                 # (B, H)
                grad_b_h += dh.sum(axis=0)
                if step == 0:
                    h_prev = np.zeros((B, H), np.float32)
                else:
                    h_prev = hs[step-1]
                grad_W_hh += h_prev.T @ dh
                e = embed[xb[:, step]]
                grad_W_ih += e.T @ dh
                # accumulate embedding gradients
                de = dh @ W_ih.T                # (B, E)
                for b in range(B):
                    grad_embed[xb[b, step]] += de[b]
                dh = dh @ W_hh.T                # propagate to previous step

            grads = [grad_embed, grad_W_ih, grad_W_hh, grad_b_h, grad_W_ho, grad_b_o]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g += L2 * p
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x524E4E4C  # 'LNNR'
    header = struct.pack("<5i", magic, d, E, H, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class 0..64). */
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
    if (nw < 20 || hd[0] != 0x524E4E4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (256L*E + (long)E*H + (long)H*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W_ih  = embed + 256L*E;
    const float *W_hh  = W_ih  + (long)E*H;
    const float *b_h   = W_hh  + (long)H*H;
    const float *W_ho  = b_h   + H;
    const float *b_o   = W_ho  + (long)H*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = embed + (long)xi[step] * E;
            // tmp = e @ W_ih
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k = 0; k < E; k++) sum += e[k] * W_ih[k * H + j];
                tmp[j] = sum;
            }
            // h = h @ W_hh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                tmp[j] += sum + b_h[j];
            }
            // tanh
            for (int j = 0; j < H; j++) h[j] = tanhf(tmp[j]);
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
    return 0;
}
```