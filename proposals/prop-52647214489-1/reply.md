```hypothesis
Family: conv1d-max (1-layer 1D CNN with global max pooling). The anomaly types (spike, level shift, frequency change) create distinctive local temporal patterns that 1D convolutions detect well. Global max pooling aggregates the strongest detector response per filter, yielding a fixed-size feature vector for a tiny classifier. Expect >0.98 dev accuracy at ~10k instructions/item. Failure: <0.97 accuracy or >25k instructions.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8
K = 5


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
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_cls = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_cls = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_cls, b_cls]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(yy)

            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k + d - K + 1] * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]

            conv_relu = np.maximum(conv_out, 0)
            pooled = np.max(conv_relu, axis=1)
            max_pos = np.argmax(conv_relu, axis=1)

            logits = pooled @ W_cls + b_cls

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            grad_W_cls = pooled.T @ grad_logits + L2 * W_cls
            grad_b_cls = grad_logits.sum(axis=0)

            grad_pooled = grad_logits @ W_cls.T

            grad_conv_relu = np.zeros_like(conv_relu)
            for f in range(F):
                grad_conv_relu[np.arange(B), max_pos[:, f], f] = grad_pooled[:, f]

            grad_conv = grad_conv_relu * (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                grad_b_conv[f] = grad_conv[:, :, f].sum()
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(x[:, k:k + d - K + 1] * grad_conv[:, :, f])
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_cls, grad_b_cls]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", 0x434E3144, d, K, F, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_cls.astype("<f4").tobytes()
    out += b_cls.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E3144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_cls = b_conv + F;
    const float *b_cls = W_cls + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[8];
    float scores[2];
    const float scale = 1.0f / 127.5f;
    const float offset = -127.5f * scale;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * scale + offset;

        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * W_conv[f * K + kk];
                }
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_cls[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_cls[f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```