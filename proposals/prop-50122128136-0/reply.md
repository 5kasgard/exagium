```hypothesis
Family: label-conv1d – a tiny 1D convolution (16 filters, kernel 5) + global average pooling + linear head.
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that per-position linear models miss; shared filters detect them translation-invariantly.
Failure signal: dev accuracy ≤ label-linear (≈0.95) or instructions/item > 2× label-linear.
```
```python
"""label-conv1d: 1D conv (16 filters, kernel 5) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F, K = 16, 5          # 16 filters, kernel size 5
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
MAGIC = 0x434F4E56    # 'CONV'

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

    # Per-position z-scoring on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd   # (n, d)

    # Reshape for conv: (n, 1, d)
    Xn = Xn[:, None, :]

    # Initialize conv weights (F, 1, K) and bias (F,)
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # Dense: (F, C) and (C,)
    Wd = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bd = np.zeros(C, np.float32)

    params = [Wc, bc, Wd, bd]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, 1, d)
            yy = y[idx]
            b = x.shape[0]

            # Conv forward (valid): output length L = d - K + 1
            L = d - K + 1
            conv_out = np.zeros((b, F, L), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x[:, 0, k:k+L] * Wc[f, k]
            conv_out += bc.reshape(1, F, 1)
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pool over L
            h_avg = h.mean(axis=2)          # (b, F)
            # Dense
            logits = h_avg @ Wd + bd        # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)   # (b, C)

            # Dense gradients
            grad_Wd = h_avg.T @ grad_logits + L2 * Wd
            grad_bd = grad_logits.sum(axis=0)
            grad_h_avg = grad_logits @ Wd.T                # (b, F)

            # Back through avg pool: each position gets grad_h_avg / L
            grad_h = grad_h_avg[:, :, None] / L            # (b, F, 1)
            # Back through ReLU
            grad_h *= (h > 0).astype(np.float32)

            # Conv gradients
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(F):
                grad_bc[f] = grad_h[:, f, :].sum()
                for k in range(K):
                    grad_Wc[f, k] = (x[:, 0, k:k+L] * grad_h[:, f, 0]).sum()
            grad_Wc += L2 * Wc

            grads = [grad_Wc, grad_bc, grad_Wd, grad_bd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, K, C; then mu[d], sd[d], Wc[F*K], bc[F], Wd[F*C], bd[C]
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() +
            Wd.astype("<f4").tobytes() + bd.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int L = d - K + 1;
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }

    size_t expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wd = bc + F;
    const float *bd = Wd + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * L);
    float *h_avg = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv (valid)
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + (long)f * K;
            for (int t = 0; t < L; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * wf[kk];
                conv_out[(long)f * L + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[(long)f * L + t];
            h_avg[f] = sum / L;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = bd[c];
            for (int f = 0; f < F; f++) sum += h_avg[f] * Wd[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```