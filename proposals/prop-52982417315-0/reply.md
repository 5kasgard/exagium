```hypothesis
Family: label-tcn (tiny 1D conv + global average pooling + linear).  
Why: Anomalies are temporal (spike, level shift, frequency change). A length-5 conv with 8 filters captures local waveforms; global pooling yields translation-invariant features. This adds only ~2k MACs/item vs label-linear's ~16k MACs, while modeling temporal structure the linear model misses.  
Fail signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item ≥ label-linear.
```

```python
"""label-tcn: 1D conv (8 filters, kernel 5) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 5          # filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd

    # params
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin  = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                 # (B, d)
            yy = y[idx]

            # forward conv (valid, no padding) -> (B, F, d-K+1)
            B = x.shape[0]
            L = d - K + 1
            conv_out = np.zeros((B, F, L), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x[:, k:k+L] * W_conv[f, k]
                conv_out[:, f, :] += b_conv[f]
            np.maximum(conv_out, 0, out=conv_out)   # ReLU

            # global average pool -> (B, F)
            pooled = conv_out.mean(axis=2)

            # linear
            logits = pooled @ W_lin + b_lin           # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grads_lin = (pooled.T @ probs / B).astype(np.float32) + L2 * W_lin
            grads_b_lin = probs.sum(axis=0).astype(np.float32) / B

            # backprop through pool (uniform) -> (B, F, L)
            grad_pool = probs @ W_lin.T / B / L        # (B, F)
            grad_conv = np.repeat(grad_pool[:, :, None], L, axis=2) * (conv_out > 0)

            # backprop through conv
            grads_W_conv = np.zeros_like(W_conv)
            grads_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                grads_b_conv[f] = grad_conv[:, f, :].sum()
                for k in range(K):
                    grads_W_conv[f, k] = (x[:, k:k+L] * grad_conv[:, f, :]).sum()
            grads_W_conv = (grads_W_conv / B).astype(np.float32) + L2 * W_conv
            grads_b_conv = (grads_b_conv / B).astype(np.float32)

            grads = [grads_W_conv, grads_b_conv, grads_lin, grads_b_lin]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                t += 1
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tcn inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1). */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int L = d - K + 1;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu   = (const float *)(hd + 5);
    const float *sd   = mu + d;
    const float *Wc   = sd + d;
    const float *bc   = Wc + (long)F * K;
    const float *Wl   = bc + F;
    const float *bl   = Wl + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc((long)F * L * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + (long)f * K;
            float bf = bc[f];
            float *out_f = conv + (long)f * L;
            for (int l = 0; l < L; l++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) acc += xn[l + kk] * wf[kk];
                out_f[l] = acc > 0 ? acc : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            const float *src = conv + (long)f * L;
            for (int l = 0; l < L; l++) sum += src[l];
            pool[f] = sum / L;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wl[(long)f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```