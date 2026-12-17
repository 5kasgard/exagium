```hypothesis
Family: label-tcn1 (tiny 1D CNN with global average pooling). Why: Anomalies are local temporal perturbations (spikes, frequency shifts) that convolutional filters can detect with shared weights across time, while global pooling provides translation invariance. The model has ~200 parameters (8 filters×5 taps + 8×2 linear) and ~2500 FLOPs/item, comparable to label-linear's ~1280 FLOPs but with inductive bias for local patterns. Failure: If dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
L = 5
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

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X - mu) / sd).astype(np.float32)

    n = X_norm.shape[0]
    rng = np.random.default_rng(SEED)

    conv_w = rng.normal(0, math.sqrt(2.0 / L), (K, L)).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / K), (K, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    T = d - L + 1

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            b = x.shape[0]

            conv_out = np.zeros((b, T, K), np.float32)
            for k in range(K):
                for p in range(T):
                    conv_out[:, p, k] = np.dot(x[:, p:p + L], conv_w[k]) + conv_b[k]
            relu_out = np.maximum(conv_out, 0)
            pool = relu_out.mean(axis=1)
            scores = pool @ linear_w + linear_b

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_scores = probs / b

            grad_linear_w = pool.T @ grad_scores + L2 * linear_w
            grad_linear_b = grad_scores.sum(axis=0)
            grad_pool = grad_scores @ linear_w.T

            grad_relu = grad_pool[:, None, :] / T
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                for p in range(T):
                    grad_conv_w[k] += np.dot(x[:, p:p + L].T, grad_conv[:, p, k])
                grad_conv_b[k] = grad_conv[:, :, k].sum()
            grad_conv_w += L2 * conv_w

            t += 1
            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x54434E31
    header = struct.pack("<5i", magic, d, K, L, C)
    out = header
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    int T = d - L + 1;
    long expected = 20L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *linear_w = conv_b + K;
    const float *linear_b = linear_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mu[j]) / sd[j];
        }

        for (int kk = 0; kk < K; kk++) pool[kk] = 0.0f;

        for (int p = 0; p < T; p++) {
            for (int kk = 0; kk < K; kk++) {
                float acc = conv_b[kk];
                for (int l = 0; l < L; l++) {
                    acc += xnorm[p + l] * conv_w[(long)kk * L + l];
                }
                if (acc > 0.0f) pool[kk] += acc;
            }
        }

        for (int kk = 0; kk < K; kk++) pool[kk] /= T;

        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            for (int kk = 0; kk < K; kk++) {
                acc += pool[kk] * linear_w[(long)kk * C + c];
            }
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```