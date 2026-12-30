```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters × width 5, ReLU, global max-pool, linear) captures local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. Expect >5% absolute accuracy gain over label-linear on dev with similar CPU cost (≈2k FLOPs/item). Fails if dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

F, K, C = 8, 5, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (X.astype(np.float32) - mean) / std

    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    src_idx = np.array([[max(0, min(d - 1, t + k - 2)) for t in range(d)] for k in range(K)], dtype=np.int32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z_batch = Z[idx]
            y_batch = y[idx]
            B = len(y_batch)

            conv_out = np.zeros((B, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += Z_batch[:, src_idx[k]] * conv_w[f, k]
                conv_out[:, f, :] += conv_b[f]
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=2)
            logits = pooled @ fc_w + fc_b

            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            grad = probs
            grad[np.arange(B), y_batch] -= 1.0
            grad /= B

            grad_fc_w = pooled.T @ grad
            grad_fc_b = grad.sum(axis=0)
            grad_pooled = grad @ fc_w.T

            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    t_max = np.argmax(relu_out[b, f])
                    grad_relu[b, f, t_max] = grad_pooled[b, f]

            grad_conv = grad_relu * (conv_out > 0)
            grad_conv_b = grad_conv.sum(axis=(0, 2))
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = np.sum(grad_conv[:, f, :] * Z_batch[:, src_idx[k]])

            grad_conv_w += L2 * conv_w
            grad_fc_w += L2 * fc_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *conv_w = (float *)(std + d);
    float *conv_b = conv_w + F * K;
    float *fc_w = conv_b + F;
    float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk;
                    if (idx >= 0 && idx < d) acc += z[idx] * conv_w[f * K + kk];
                }
                float relu = acc > 0 ? acc : 0;
                conv_out[f * d + t] = relu;
                if (relu > max_val) max_val = relu;
            }
            pooled[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[f * C + c];
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```