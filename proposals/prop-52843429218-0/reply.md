```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) on per-position z-scored bytes captures local anomaly shapes (spike, step, frequency glitch) that a linear model misses. The model has ~180 parameters, so inference is ~2k instructions/item. If dev accuracy ≤ 0.9695 (label-linear's best), the receptive field or capacity is insufficient.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(8 filters, kernel=3, ReLU) -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  magic(0x434E4E31), d, k, F, C (5 int32)
  mean[d], std[d], conv_w[F*k], conv_b[F], fc_w[F*C], fc_b[C] (all float32)
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, F, C = 3, 8, 2          # kernel, filters, classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]                     # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score on training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)         # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]                 # (B, d), (B,)
            B = z.shape[0]

            # --- forward ---
            # valid convolution: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, :, f] += z[:, kk:kk + d - K + 1] * conv_w[f, kk]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)            # ReLU
            pool = h.max(axis=1)                   # (B, F)
            logits = pool @ fc_w + fc_b             # (B, C)

            # --- loss & grad ---
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                 # (B, C)

            # fc grads
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # pool grad (max unpooling)
            grad_pool = grad_logits @ fc_w.T        # (B, F)
            grad_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)              # (B, F)
            for b in range(B):
                for f in range(F):
                    grad_h[b, max_pos[b, f], f] = grad_pool[b, f]

            # conv grads (through ReLU)
            grad_conv = grad_h * (conv_out > 0)     # (B, d-K+1, F)
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for f in range(F):
                for kk in range(K):
                    grad_conv_w[f, kk] = (z[:, kk:kk + d - K + 1] * grad_conv[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- save weights ---
    hdr = struct.pack("<5i", 0x434E4E31, d, K, F, C)
    blob = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes()   + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0/1). */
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
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd   = mean + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w   + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* per-position z-score */
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / sd[j];

        /* valid convolution + ReLU */
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += z[t + kk] * w[kk];
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }

        /* global max-pool per filter */
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < L; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        /* linear layer */
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```