```hypothesis
Family: label-conv1d. A 1D convolutional network with per-position standardization, 8 filters of kernel size 5, ReLU, global average pooling, and a linear classifier. Captures local temporal patterns (spikes, level shifts, frequency changes) that logistic regression misses. If dev accuracy does not exceed label-linear by >1%, the convolution adds no value for this task.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position z-score, then conv1d (8 filters, kernel 5, stride 1, valid), ReLU, global average pooling, linear to 2 classes.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

C_OUT = 8
KERNEL = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434F4E56  # "CONV"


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position standardization
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # conv weights: (C_OUT, KERNEL)
    Wc = (rng.uniform(-1, 1, (C_OUT, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(C_OUT, np.float32)
    # linear weights: (C_OUT, C)
    Wl = (rng.uniform(-1, 1, (C_OUT, C)) * math.sqrt(6.0 / C_OUT)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    # precompute im2col indices for valid convolution
    # Z shape (n, d) -> windows (n, d-K+1, K)
    from numpy.lib.stride_tricks import sliding_window_view
    Z_win = sliding_window_view(Z, KERNEL, axis=1)  # (n, L, K) where L = d-K+1
    L = Z_win.shape[1]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_win = Z_win[idx]          # (B, L, K)
            yy = y[idx]
            B = len(yy)

            # forward
            # conv: (B, L, K) @ (K, C_OUT) -> (B, L, C_OUT)
            h = np.einsum('blk,kc->blc', z_win, Wc) + bc  # (B, L, C_OUT)
            h_relu = np.maximum(h, 0)
            # global average pooling over L
            pool = h_relu.mean(axis=1)  # (B, C_OUT)
            logits = pool @ Wl + bl     # (B, C)

            # softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # linear gradients
            grad_Wl = pool.T @ grad_logits + L2 * Wl  # (C_OUT, C)
            grad_bl = grad_logits.sum(axis=0)         # (C,)
            grad_pool = grad_logits @ Wl.T            # (B, C_OUT)

            # pooling gradient: divide by L
            grad_h_relu = grad_pool[:, None, :] / L   # (B, 1, C_OUT) -> broadcast to (B, L, C_OUT)

            # ReLU gradient
            grad_h = grad_h_relu * (h > 0)            # (B, L, C_OUT)

            # conv gradients
            # grad_Wc: (K, C_OUT) = (z_win (B, L, K))^T @ grad_h (B, L, C_OUT) summed over B,L
            grad_Wc = np.einsum('blk,blc->kc', z_win, grad_h) + L2 * Wc
            grad_bc = grad_h.sum(axis=(0, 1))         # (C_OUT,)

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
    # layout: magic, d, KERNEL, C_OUT, C (5 int32)
    # then mu[d], sd[d] (float32)
    # then Wc[C_OUT, KERNEL], bc[C_OUT], Wl[C_OUT, C], bl[C] (all float32, row-major)
    out = struct.pack("<5i", MAGIC, d, KERNEL, C_OUT, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C_OUT = hd[3], C = hd[4];
    int L = d - K + 1;
    if (C != 2 || d != 64 || K != 5 || C_OUT != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)C_OUT * K * 4 + (long)C_OUT * 4 + (long)C_OUT * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)C_OUT * K;
    const float *Wl = bc + C_OUT;
    const float *bl = Wl + (long)C_OUT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *h = malloc(sizeof(float) * L * C_OUT);
    float *pool = malloc(sizeof(float) * C_OUT);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv + ReLU
        for (int c = 0; c < C_OUT; c++) {
            const float *wc = Wc + c * K;
            float bias = bc[c];
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += z[l + kk] * wc[kk];
                }
                h[l * C_OUT + c] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int c = 0; c < C_OUT; c++) {
            float sum = 0.0f;
            for (int l = 0; l < L; l++) sum += h[l * C_OUT + c];
            pool[c] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int u = 0; u < C_OUT; u++) sum += pool[u] * Wl[u * C + c];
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