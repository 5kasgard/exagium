```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). Anomalies are temporal patterns: spikes create sharp transients, level shifts alter local means, frequency changes modulate oscillation rate. A bank of 16 learnable 5-tap filters followed by max pooling over 60 positions can detect these localized signatures better than per-position linear models. Failure: dev accuracy ≤ label-linear or train-dev gap > 5% (overfit on 4k samples).
```
```python
import json, math, struct, sys

import numpy as np

F = 16
K = 5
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
    assert d == 64

    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0

    X_norm = ((X.astype(np.float32) - mu) / sigma)

    fan_in_conv = K
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / fan_in_conv)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)

    fan_in_dense = F
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / fan_in_dense)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    T_len = d - K + 1
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = x.shape[0]

            conv_out = np.zeros((B, F, T_len), dtype=np.float32)
            for f in range(F):
                for kk in range(K):
                    conv_out[:, f, :] += x[:, kk:kk + T_len] * W_conv[f, kk]
            conv_out += b_conv[None, :, None]

            relu_out = np.maximum(conv_out, 0)

            pool_out = np.max(relu_out, axis=2)
            pool_argmax = np.argmax(relu_out, axis=2)

            logits = pool_out @ W_dense + b_dense

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)

            grad_W_dense = pool_out.T @ grad_logits + L2 * W_dense
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T

            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    grad_relu[b, f, pool_argmax[b, f]] = grad_pool[b, f]

            grad_conv = grad_relu * (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 2))
            for f in range(F):
                for kk in range(K):
                    grad_W_conv[f, kk] = np.sum(grad_conv[:, f, :] * x[:, kk:kk + T_len])
            grad_W_conv += L2 * W_conv

            t += 1
            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, F, K, C)
    body = mu.astype("<f4").tobytes() + sigma.astype("<f4").tobytes()
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_dense.astype("<f4").tobytes()
    body += b_dense.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + body)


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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20 + 8L*d + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const unsigned char *base = wbuf + 20;
    const float *mu = (const float *)base;
    const float *sigma = mu + d;
    const float *W_conv = sigma + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    int T_len = d - K + 1;
    float *conv_out = malloc(sizeof(float) * F * T_len);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mu[j]) / sigma[j];
        }

        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < T_len; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[t + kk] * wf[kk];
                }
                conv_out[f * T_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f * T_len];
            for (int t = 1; t < T_len; t++) {
                float v = conv_out[f * T_len + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_dense[f * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```