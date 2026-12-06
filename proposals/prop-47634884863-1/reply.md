```hypothesis
A shared-embedding vanilla RNN (tanh, 16 steps) with a single hidden layer. It should beat Kneser‑Ney by learning distributed character representations and recurrent dynamics that generalize across contexts within the 16‑byte window. If dev accuracy does not exceed 0.5157, the 24k training examples are too few for the RNN to surpass the non‑parametric n‑gram baseline, or the model capacity is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

# hyper‑parameters
E = 32          # embedding size
H = 64          # hidden size
BATCH = 64
EPOCHS = 20
LR = 1e-3
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
L2 = 1e-4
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
    V = 256                             # byte vocabulary

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters (float32)
    emb = (rng.normal(0, 1/math.sqrt(E), (V, E))).astype(np.float32)
    W_xh = (rng.normal(0, 1/math.sqrt(E), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, 1/math.sqrt(H), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p, np.float32) for p in params]
    v = [np.zeros_like(p, np.float32) for p in params]
    t = 0

    # pre‑allocate activation buffers (max batch)
    h_seq = np.zeros((d, BATCH, H), np.float32)
    x_emb = np.zeros((d, BATCH, E), np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            bsz = len(idx)
            xb = X[idx]                 # (bsz, d)
            yb = y[idx]                 # (bsz,)

            # forward
            h = np.zeros((bsz, H), np.float32)
            for step in range(d):
                x_emb[step, :bsz] = emb[xb[:, step]]
                h = np.tanh(x_emb[step, :bsz] @ W_xh + h @ W_hh + b_h)
                h_seq[step, :bsz] = h
            logits = h @ W_hy + b_y     # (bsz, C)

            # softmax + cross‑entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz                # dlogits

            # output layer gradients
            dW_hy = h.T @ probs
            db_y = probs.sum(axis=0)
            dh = probs @ W_hy.T         # (bsz, H)

            # backprop through time
            dW_xh = np.zeros_like(W_xh)
            dW_hh = np.zeros_like(W_hh)
            db_h = np.zeros_like(b_h)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_t = h_seq[step, :bsz]
                dh_raw = dh * (1.0 - h_t * h_t)   # tanh derivative
                x_t = x_emb[step, :bsz]
                dW_xh += x_t.T @ dh_raw
                if step == 0:
                    h_prev = np.zeros_like(h_t)
                else:
                    h_prev = h_seq[step-1, :bsz]
                dW_hh += h_prev.T @ dh_raw
                db_h += dh_raw.sum(axis=0)
                demb[xb[:, step]] += dh_raw @ W_xh.T
                dh = dh_raw @ W_hh.T

            # L2 regularization
            dW_xh += L2 * W_xh
            dW_hh += L2 * W_hh
            dW_hy += L2 * W_hy

            grads = [demb, dW_xh, dW_hh, db_h, dW_hy, db_y]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * g * g
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # pack weights: magic, d, E, H, C, then arrays in order
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<5i", magic, d, E, H, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24 & 255};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L*(256*E + E*H + H*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256*E;
    const float *W_xh = p; p += E*H;
    const float *W_hh = p; p += H*H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H*C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));
            // tmp = x_emb @ W_xh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < E; k2++) sum += x_emb[k2] * W_xh[k2*H + j];
                tmp[j] = sum;
            }
            // tmp += h @ W_hh
            for (int j = 0; j < H; j++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2*H + j];
                tmp[j] += sum;
            }
            // tmp += b_h, tanh -> h
            for (int j = 0; j < H; j++) {
                float v = tmp[j] + b_h[j];
                h[j] = tanhf(v);
            }
        }
        // logits = h @ W_hy + b_y
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j*C + c];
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