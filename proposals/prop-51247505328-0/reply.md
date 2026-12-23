```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head).  
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model on independent bytes cannot capture well; a small convolutional layer with max-pooling detects such patterns with minimal parameters (~66) and low inference cost.  
Failure signal: if dev accuracy does not beat label-linear by ≥0.5 % the extra complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → 1D conv (8 filters, kernel 5, padding same, ReLU)
→ global max-pool → linear (2 classes). Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  magic=0x434E4E31 ('CNN1'), d=64, F=8, K=5, C=2
  mean[d], std[d] (float32)
  conv_w[F][K], conv_b[F] (float32)
  lin_w[F][C], lin_b[C] (float32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 5, 2  # filters, kernel size, classes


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
    assert d == 64 and C == card["classes"]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_norm = (X.astype(np.float64) - mu) / sd  # (n, d)

    # init parameters
    # conv: (F, K)
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: (F, C)
    scale2 = math.sqrt(6.0 / F)
    lin_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (B, d) float32
        B = x.shape[0]
        # conv1d padding same (K=5, pad=2)
        pad = K // 2
        xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')  # (B, d+2*pad)
        # output (B, d, F)
        h = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, :, f] += xp[:, k:k+d] * conv_w[f, k]
            h[:, :, f] += conv_b[f]
        h = np.maximum(h, 0)  # ReLU
        # global max pool over time -> (B, F)
        pooled = h.max(axis=1)
        # linear
        logits = pooled @ lin_w + lin_b  # (B, C)
        return logits, h, pooled

    def softmax_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B  # (B, C)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_norm[idx].astype(np.float32)
            yb = y[idx]
            logits, h, pooled = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)

            # gradients
            # linear
            grad_lin_w = pooled.T @ g + L2 * lin_w  # (F, C)
            grad_lin_b = g.sum(axis=0)              # (C,)
            # pooled gradient
            g_pooled = g @ lin_w.T  # (B, F)
            # max-pool gradient: only max positions get gradient
            g_h = np.zeros_like(h)
            for b in range(len(idx)):
                for f in range(F):
                    max_pos = np.argmax(h[b, :, f])
                    g_h[b, max_pos, f] = g_pooled[b, f]
            # ReLU gradient
            g_h[h <= 0] = 0
            # conv gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            xp = np.pad(xb, ((0, 0), (pad, pad)), mode='constant')
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = (xp[:, k:k+d] * g_h[:, :, f]).sum() + L2 * conv_w[f, k]
                grad_conv_b[f] = g_h[:, :, f].sum()

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: one byte class (0/1). */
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
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + F*4 + (size_t)F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int pad = K / 2;  // 2
    float *xp = malloc((d + 2*pad) * sizeof(float));
    float *h = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xp[pad + j] = (xi[j] - mu[j]) / sd[j];
        }
        // padding zeros (already zero-initialized)
        memset(xp, 0, pad * sizeof(float));
        memset(xp + pad + d, 0, pad * sizeof(float));

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + f * K;
            float bf = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += xp[t + kk] * wf[kk];
                }
                h[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = h[f];
            for (int t = 1; t < d; t++) {
                float v = h[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * lin_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xp); free(h); free(pooled); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```