```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5) on per-position z-scored inputs,
followed by global average pooling and a linear head. Sinusoidal anomalies (spikes, level shifts,
frequency changes) are local temporal patterns that convolutions capture better than position-wise
linear models. Weight sharing across positions gives strong inductive bias for shift-invariant
features. Failure sign: dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```
```python
"""label-conv1d: 1D CNN (8 filters, kernel 5) + global avg pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic, d, C, F, K; float32 mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 5          # 8 filters, kernel size 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = K // 2         # padding=2 for same-length output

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

    # Per-position z-scoring (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # Pad for same convolution: (n, d + 2*pad)
    Xp = np.pad(Xn, ((0, 0), (PAD, PAD)), mode='constant')

    # He init for conv
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Xavier init for fc
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xp[idx]                 # (b, d+2*pad)
            yy = y[idx]
            b = x.shape[0]

            # Forward: conv -> ReLU -> global avg pool -> fc
            # conv: (b, d, F)
            h = np.zeros((b, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    h[:, :, f] += x[:, k:k+d] * conv_w[f, k]
            h += conv_b
            h = np.maximum(h, 0)        # ReLU

            # Global average pool over positions: (b, F)
            g = h.mean(axis=1)

            # FC logits: (b, C)
            logits = g @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # Backprop
            grad_fc_w = g.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_g = grad_logits @ fc_w.T                    # (b, F)

            grad_h = grad_g[:, None, :] / d                  # (b, 1, F) broadcast over d
            grad_h[h == 0] = 0                               # ReLU mask

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (x[:, k:k+d] * grad_h[:, :, f]).sum()
            grad_conv_b = grad_h.sum(axis=(0, 1))

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, F, K; mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> conv1d(8 filters, kernel 5, pad 2) -> ReLU
 * -> global avg pool -> linear(8->2) -> argmax. Output: 1 byte class per record. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || F != 8 || K != 5 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * (d + 2 * PAD));
    float *h = malloc(sizeof(float) * d * F);
    float *g = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* per-position z-score into padded buffer */
        for (int j = 0; j < PAD; j++) xn[j] = 0.0f;
        for (int j = 0; j < d; j++) xn[PAD + j] = (xi[j] - mu[j]) / sd[j];
        for (int j = 0; j < PAD; j++) xn[d + PAD + j] = 0.0f;

        /* conv1d: (d, F) */
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += xn[j + kk] * w[kk];
                h[(long)j * F + f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        /* global avg pool: (F,) */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[(long)j * F + f];
            g[f] = sum / d;
        }

        /* fc: (C,) */
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += g[f] * fc_w[(long)f * C + c];
            logits[c] = acc;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```