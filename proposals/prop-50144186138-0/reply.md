```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The input windows are 64-sample quantized sinusoids where anomalies (spike, level shift, frequency change) manifest as local or global pattern changes. A small convolutional layer (8 filters, kernel 3) can detect local spikes and frequency shifts, while global max pooling aggregates evidence across positions. This should surpass linear models on accuracy with minimal inference cost (~500 FLOPs/item). If dev accuracy does not exceed label-linear by at least 0.5%, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np

F = 8
K = 3
EPOCHS = 50
BATCH = 64
LR = 1e-3
L2 = 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    X = (X_bytes.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    def forward(x):
        batch = x.shape[0]
        conv_out = np.zeros((batch, 62, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += x[:, k:k+62] * conv_w[f, k]
            conv_out[:, :, f] += conv_b[f]
        conv_out = np.maximum(conv_out, 0)
        pooled = conv_out.max(axis=1)
        logits = pooled @ lin_w + lin_b
        return logits, pooled, conv_out

    def backward(grad_logits, pooled, conv_out, x):
        grad_lin_w = pooled.T @ grad_logits
        grad_lin_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ lin_w.T
        grad_conv_out = np.zeros_like(conv_out)
        max_pos = conv_out.argmax(axis=1)
        for b in range(conv_out.shape[0]):
            for f in range(F):
                grad_conv_out[b, max_pos[b, f], f] = grad_pooled[b, f]
        grad_conv_out *= (conv_out > 0)
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for f in range(F):
            for k in range(K):
                grad_conv_w[f, k] = np.sum(grad_conv_out[:, :, f] * x[:, k:k+62])
            grad_conv_b[f] = grad_conv_out[:, :, f].sum()
        return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            logits, pooled, conv_out = forward(xb)
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b = backward(grad_logits, pooled, conv_out, xb)
            grad_conv_w += L2 * conv_w
            grad_lin_w += L2 * lin_w
            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, C, F, K)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *conv_w = (float *)(wbuf + 20);
    float *conv_b = conv_w + F * K;
    float *lin_w = conv_b + F;
    float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *max_act = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            in_f[j] = (xi[j] - 127.5f) / 127.5f;
        }
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p <= d - K; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += in_f[p + kk] * conv_w[f * K + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            max_act[f] = maxv > 0 ? maxv : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += max_act[f] * lin_w[f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```