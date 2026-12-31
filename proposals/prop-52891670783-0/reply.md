```hypothesis
A tiny 1D CNN with 8 filters of kernel size 3, global max pooling, and a linear head captures local temporal patterns (spikes, level shifts, frequency changes) better than per-position linear features. It adds only ~50 learnable parameters and a few thousand operations per item. If dev accuracy does not exceed 0.988, the model is insufficiently expressive for this task.
```
```python
"""CNN1D-small family for anomaly detection: 1D conv (8 filters, kernel 3), ReLU, global max pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 50
KERNEL = 3
FILTERS = 8
PADDING = 1  # symmetric zero padding to keep length 64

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
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-score (all ordinal)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    # parameters
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    Wl = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    # Adam state
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # sliding window view for convolution (n, 64, 3)
    from numpy.lib.stride_tricks import sliding_window_view
    Xp = np.pad(Xn, ((0,0),(PADDING,PADDING)), mode='constant')  # (n, 66)
    patches = sliding_window_view(Xp, KERNEL, axis=1)  # (n, 64, 3)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = patches[idx]          # (b, 64, 3)
            yb = y[idx]                # (b,)

            # forward
            conv = np.einsum('bjk,fk->bjf', xb, Wc) + bc   # (b, 64, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                        # (b, F)
            logits = pool @ Wl.T + bl                      # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (b, C)

            # backward
            grad_pool = grad_logits @ Wl                    # (b, F)
            grad_relu = np.zeros_like(relu)
            # max-pooling gradient: route to argmax positions
            argmax = relu.argmax(axis=1)                    # (b, F)
            for f in range(FILTERS):
                grad_relu[np.arange(len(yb)), argmax[:, f], f] = grad_pool[:, f]
            grad_conv = grad_relu * (conv > 0)
            grad_Wc = np.einsum('bjf,bjk->fk', grad_conv, xb) + L2 * Wc
            grad_bc = grad_conv.sum(axis=(0,1))
            grad_Wl = grad_logits.T @ pool + L2 * Wl
            grad_bl = grad_logits.sum(axis=0)

            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* CNN1D-small inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + F * 4 + C * F * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv[64][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // convolution with zero padding (K=3, padding=1)
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f * K;
            float b = bc[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    if (idx >= 0 && idx < d) acc += xn[idx] * wf[kk];
                }
                conv[j][f] = acc > 0 ? acc : 0;  // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv[0][f];
            for (int j = 1; j < d; j++) if (conv[j][f] > m) m = conv[j][f];
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wl[c * F + f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```