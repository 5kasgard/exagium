```hypothesis
The anomalies (spike, level shift, frequency change) are local temporal patterns in a 64‑step sinusoid. A tiny 1D CNN with 8 filters of kernel 5, ReLU, global max‑pooling, and a linear head can capture these motifs better than a per‑position linear model. It adds only ~800 bytes of weights and ~2k FLOPs per item. If dev accuracy does not beat label‑linear by ≥0.5 pp, the extra complexity is not warranted.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed‑size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per‑position z‑score -> Conv1d(1,8,k=5,pad=2) -> ReLU -> GlobalMaxPool -> Linear(8,2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 8, 5
PAD = KERNEL // 2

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per‑position z‑score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # parameters
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    W2 = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [Wc, bc, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]                 # (b, d), (b,)
            bsz = x.shape[0]

            # forward
            # conv: (b, d) -> (b, d, FILTERS) via im2col
            col = np.lib.stride_tricks.sliding_window_view(np.pad(x, ((0,0),(PAD,PAD)), mode='constant'), KERNEL, axis=1)  # (b, d, KERNEL)
            conv = np.einsum('bdk,fk->bdf', col, Wc) + bc   # (b, d, FILTERS)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                         # (b, FILTERS)
            logits = pool @ W2 + b2                         # (b, C)

            # softmax + cross‑entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(bsz), yy] -= 1.0
            grad_logits = prob / bsz                        # (b, C)

            # backprop
            grad_W2 = pool.T @ grad_logits + L2 * W2        # (FILTERS, C)
            grad_b2 = grad_logits.sum(axis=0)               # (C,)
            grad_pool = grad_logits @ W2.T                  # (b, FILTERS)

            # max‑pool gradient: route to argmax positions
            grad_relu = np.zeros_like(relu)
            argmax = relu.argmax(axis=1)                    # (b, FILTERS)
            for f in range(FILTERS):
                grad_relu[np.arange(bsz), argmax[:, f], f] = grad_pool[:, f]

            # ReLU gradient
            grad_conv = grad_relu * (conv > 0)

            # conv gradient
            grad_Wc = np.einsum('bdk,bdf->fk', col, grad_conv) + L2 * Wc
            grad_bc = grad_conv.sum(axis=(0,1))

            grads = [grad_Wc, grad_bc, grad_W2, grad_b2]

            # Adam update
            t = 1  # we'll use a global step counter
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            t += 1

    # export: magic, d, C, FILTERS, KERNEL; then mu, sd, Wc, bc, W2, b2 (all float32 LE)
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, C, FILTERS, KERNEL)
    body = mu.tobytes() + sd.tobytes() + Wc.tobytes() + bc.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    int PAD = K / 2;
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *W2 = bc + F;
    const float *b2 = W2 + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=2, kernel=5, filters=8
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) sum += xn[idx] * Wc[f * K + kk];
                }
                conv[t * F + f] = sum;
                if (sum > maxv) maxv = sum;
            }
            pool[f] = maxv > 0 ? maxv : 0.0f;  // ReLU + global max
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < F; f++) s += pool[f] * W2[f * C + c];
            logits[c] = s;
        }

        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```