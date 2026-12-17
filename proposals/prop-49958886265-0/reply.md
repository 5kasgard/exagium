```hypothesis
Family: label-conv1d — a tiny 1D CNN (filter width 5, 16 filters) with global average pooling and a linear head.
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a linear model on independent bytes cannot capture; a narrow convolution sees shape, pooling gives translation invariance, and the whole model stays <1 KB with ~2k FLOPs/item.
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference >2× label-linear cycles.
```
```python
import json, math, struct, sys

import numpy as np

# Hyper-parameters (kept identical to label-linear where comparable)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
L, K = 5, 16               # filter width, number of filters
C = 2                      # binary classes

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

    # Per-position z-score (ordinal only in this task)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)          # (n, 64)

    # Parameters
    # conv_weight: (K, L)  He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # linear_weight: (K, C)  Xavier
    lin_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / (K + C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (B, 64)
        B = z.shape[0]
        # conv1d valid, stride 1 -> (B, 60, K)
        out = np.zeros((B, 60, K), np.float32)
        for k in range(K):
            for l in range(L):
                out[:, :, k] += z[:, l:l+60] * conv_w[k, l]
        out += conv_b
        np.maximum(out, 0, out=out)                # ReLU
        # global average pool -> (B, K)
        gap = out.mean(axis=1)
        # linear
        logits = gap @ lin_w + lin_b
        return logits, gap, out

    def backward(gap, out, grad_logits):
        # grad_logits: (B, C)
        B = grad_logits.shape[0]
        # linear grads
        grad_lin_w = gap.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        grad_gap = grad_logits @ lin_w.T           # (B, K)
        # pool grad (broadcast)
        grad_out = grad_gap[:, None, :] / 60.0     # (B, 1, K)
        # ReLU grad
        grad_out *= (out > 0)
        # conv grads
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_out.sum(axis=(0,1))
        for k in range(K):
            for l in range(L):
                grad_conv_w[k, l] = (grad_out[:, :, k] * Z_batch[:, l:l+60]).sum()
        return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        s = (step % steps_per_epoch) * BATCH
        idx = order[s:s+BATCH]
        Z_batch = Z[idx]
        y_batch = y[idx]

        logits, gap, out = forward(Z_batch)
        # softmax + cross-entropy grad
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        grad_logits = probs / len(y_batch)

        grads = backward(gap, out, grad_logits)
        # L2 on conv_w and lin_w only
        grads[0] += L2 * conv_w
        grads[2] += L2 * lin_w

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights.bin
    # magic "CON1" = 0x314E4F43 little-endian
    magic = 0x314E4F43
    hdr = struct.pack("<5i", magic, d, L, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x314E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], L = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || L != 5 || K != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L*(d*2 + (size_t)K*L + K + (size_t)K*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (size_t)K * L;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], conv_out[60][16], gap[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            z[j] = (xi[j] - mu[j]) / sd[j];

        for (int t = 0; t < 60; t++)
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++)
                    sum += z[t + l] * conv_w[f * L + l];
                conv_out[t][f] = sum > 0 ? sum : 0.0f;
            }

        for (int f = 0; f < K; f++) {
            float s = 0;
            for (int t = 0; t < 60; t++) s += conv_out[t][f];
            gap[f] = s / 60.0f;
        }

        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < K; f++) s += gap[f] * lin_w[f * C + c];
            logits[c] = s;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```