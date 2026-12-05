```hypothesis
Family: label-rnn (simple Elman RNN with shared byte embeddings).  
Why: The 16-byte context is a short sequence; an RNN processes it step-by-step, capturing sequential dependencies that n-grams miss, while shared embeddings generalize across positions. With 24k training items, a small RNN (embed=64, hidden=128) fits in memory, trains in minutes, and should surpass Kneser-Ney's 0.5157.  
Failure signal: dev accuracy ≤ 0.52 indicates the model cannot beat the n-gram baseline.
```

```python
"""label-rnn: Elman RNN with shared embeddings for next-byte prediction.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 64
HIDDEN_DIM = 128
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30
CLIP = 5.0

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split last 20% for tuning (not used for hyperparam search here, but we respect the rule)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    # we train on all data after tuning; here we just train on all for simplicity
    X_train, y_train = X, y
    n = X_train.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    E = (rng.normal(0, 0.01, (256, EMBED_DIM))).astype(np.float32)
    W_xh = (rng.normal(0, 0.01, (EMBED_DIM, HIDDEN_DIM))).astype(np.float32)
    W_hh = (rng.normal(0, 0.01, (HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    b_h = np.zeros(HIDDEN_DIM, np.float32)
    W_hy = (rng.normal(0, 0.01, (HIDDEN_DIM, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    params = [E, W_xh, W_hh, b_h, W_hy, b_y]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_train[idx]          # (B, 16)
            yb = y_train[idx]          # (B,)
            B = xb.shape[0]
            # forward
            h = np.zeros((B, HIDDEN_DIM), np.float32)
            hs = [h.copy()]
            for step in range(d):
                e = E[xb[:, step]]                 # (B, EMBED_DIM)
                h = np.tanh(e @ W_xh + h @ W_hh + b_h)
                hs.append(h.copy())
            logits = h @ W_hy + b_y                # (B, C)
            # loss and dlogits
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                     # (B, C)
            # backward
            dW_hy = hs[-1].T @ dlogits
            db_y = dlogits.sum(axis=0)
            dh = dlogits @ W_hy.T
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            dE = np.zeros_like(E)
            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur = hs[step+1]
                dtanh = (1 - h_cur * h_cur) * dh
                db_h += dtanh.sum(axis=0)
                dW_hh += h_prev.T @ dtanh
                e = E[xb[:, step]]
                dW_xh += e.T @ dtanh
                # gradient to embedding
                de = dtanh @ W_xh.T
                np.add.at(dE, xb[:, step], de)
                dh = dtanh @ W_hh.T
            grads = [dE, dW_xh, dW_hh, db_h, dW_hy, db_y]
            # L2
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # clip
            norm = math.sqrt(sum(np.sum(g*g) for g in grads))
            if norm > CLIP:
                scale = CLIP / norm
                for g in grads:
                    g *= scale
            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # pack weights
    magic = 0x524E4E01  # 'RNN\x01'
    out = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN_DIM, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], ED = hd[2], HD = hd[3], C = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20
        + 4L*256*ED + 4L*ED*HD + 4L*HD*HD + 4L*HD + 4L*HD*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256*ED;
    const float *W_xh = p; p += ED*HD;
    const float *W_hh = p; p += HD*HD;
    const float *b_h = p; p += HD;
    const float *W_hy = p; p += HD*C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(HD * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(HD * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, HD * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = E + xi[step] * ED;
            /* tmp = e @ W_xh + h @ W_hh + b_h */
            for (int j = 0; j < HD; j++) {
                float sum = b_h[j];
                for (int k2 = 0; k2 < ED; k2++) sum += e[k2] * W_xh[k2*HD + j];
                for (int k2 = 0; k2 < HD; k2++) sum += h[k2] * W_hh[k2*HD + j];
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, HD * sizeof(float));
        }
        /* logits = h @ W_hy + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < HD; j++) sum += h[j] * W_hy[j*C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```