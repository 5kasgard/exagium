```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head).  
Why: anomalies are local temporal patterns (spikes, frequency shifts) that per-byte linear models miss; convolutions capture them with few parameters.  
Failure sign: dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (64 samples). 
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-byte z-score → Conv1D(8 filters, kernel=5, pad=2) → ReLU → GlobalMaxPool → Linear(2).
Exported as flat float32 arrays: magic, d, F, K, C; mean[d], std[d]; conv_w[F][K], conv_b[F]; lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K, C = 8, 5, 2  # filters, kernel, classes
PAD = K // 2
MAGIC = 0x434F4E56  # 'CONV'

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-byte normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # init weights
    # conv: (F, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: (F, C)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward_batch(xb):  # xb: (b, d)
        b = xb.shape[0]
        # conv: (b, d, F)
        # manual convolution with padding
        out = np.zeros((b, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - PAD
                valid = (idx >= 0) & (idx < d)
                # vectorized for valid positions
                out[valid, f] += xb[valid, idx[valid]] * conv_w[f, k]
            out[:, f] += conv_b[f]
        # ReLU
        np.maximum(out, 0, out=out)
        # global max pool over time
        pooled = out.max(axis=1)  # (b, F)
        # linear
        logits = pooled @ lin_w + lin_b  # (b, C)
        return logits, pooled, out

    def softmax_grad(logits, yy):
        # logits: (b, C), yy: (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), yy] -= 1.0
        return probs / b  # (b, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, conv_out = forward_batch(xb)
            g_logits = softmax_grad(logits, yb)  # (b, C)

            # gradients
            g_lin_w = pooled.T @ g_logits + L2 * lin_w  # (F, C)
            g_lin_b = g_logits.sum(axis=0)              # (C,)

            # backprop to pooled
            g_pooled = g_logits @ lin_w.T  # (b, F)

            # backprop through max-pool: only max positions get gradient
            # conv_out: (b, d, F), pooled: (b, F)
            g_conv = np.zeros_like(conv_out)
            for f in range(F):
                max_pos = conv_out[:, :, f].argmax(axis=1)  # (b,)
                g_conv[np.arange(len(max_pos)), max_pos, f] = g_pooled[:, f]

            # backprop through ReLU
            g_conv[conv_out <= 0] = 0.0

            # backprop to conv weights and input (we don't need input grad)
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    idx_t = np.arange(d) + k - PAD
                    valid = (idx_t >= 0) & (idx_t < d)
                    # g_conv_w[f, k] = sum over batch and valid t of xb[t, idx_t] * g_conv[t, f]
                    # vectorized
                    g_conv_w[f, k] = np.sum(xb[valid, idx_t[valid]] * g_conv[valid, f])
                g_conv_b[f] = g_conv[:, f].sum()

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    # float32 arrays in order: mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]
    buf = struct.pack("<5i", MAGIC, d, F, K, C)
    buf += mu.tobytes() + sd.tobytes()
    buf += conv_w.tobytes() + conv_b.tobytes()
    buf += lin_w.tobytes() + lin_b.tobytes()
    open(sys.argv[4], "wb").write(buf)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format: magic(0x434F4E56), d, F, K, C; float32 mean[d], std[d],
 *   conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += F * C;
    const float *lin_b  = p; p += C;
    size_t expected = 20 + 4 * (2*d + F*K + F + F*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv_out[64][8], pooled[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;
                    if (idx >= 0 && idx < d) sum += xn[idx] * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0;
                if (conv_out[t][f] > maxv) maxv = conv_out[t][f];
            }
            pooled[f] = maxv;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```