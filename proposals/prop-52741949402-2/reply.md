```hypothesis
Family: label-tcn (Temporal Convolutional Network). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids; a 2-layer 1D CNN with global max-pooling captures these translation-invariant features better than per-position linear models. If dev accuracy does not exceed label-linear, the anomalies are sufficiently characterized by per-position marginal statistics alone.
```
```python
import json, math, struct, sys

import numpy as np

# Architecture
C1, K1, C2, K2, C3 = 8, 7, 8, 5, 2
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d(x, w, b, pad):  # x: (N, Cin, L), w: (Cout, Cin, K) -> (N, Cout, L)
    N, Cin, L = x.shape
    Cout, _, K = w.shape
    assert K == 2 * pad + 1
    xpad = np.pad(x, ((0,0),(0,0),(pad,pad)), mode='constant')
    out = np.zeros((N, Cout, L), np.float32)
    for i in range(L):
        window = xpad[:, :, i:i+K]  # (N, Cin, K)
        for c in range(Cout):
            out[:, c, i] = np.sum(window * w[c][None, :, :], axis=(1,2)) + b[c]
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float32)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd == 0] = 1.0
    Xn = (Xf - mu) / sd  # (N, d)
    Xn = Xn[:, None, :]  # (N, 1, d)

    # He init
    W1 = rng.normal(0, math.sqrt(2.0 / (1 * K1)), (C1, 1, K1)).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / (C1 * K2)), (C2, C1, K2)).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    W3 = rng.normal(0, math.sqrt(2.0 / C2), (C3, C2)).astype(np.float32)
    b3 = np.zeros(C3, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(600000 / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x, yy = Xn[idx], y[idx]
            # Forward
            h1 = conv1d(x, W1, b1, K1//2)
            h1 = np.maximum(h1, 0)
            h2 = conv1d(h1, W2, b2, K2//2)
            h2 = np.maximum(h2, 0)
            pooled = h2.max(axis=2)  # (B, C2)
            logits = pooled @ W3.T + b3  # (B, C3)
            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W3 = grad_logits.T @ pooled
            grad_b3 = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W3
            grad_h2 = np.zeros_like(h2)
            for c in range(C2):
                max_mask = (h2[:, c, :] == pooled[:, c][:, None])
                grad_h2[:, c, :] = grad_pooled[:, c][:, None] * max_mask
            grad_h2 *= (h2 > 0)
            # Conv2 backward
            grad_W2 = np.zeros_like(W2)
            grad_b2 = np.zeros_like(b2)
            grad_h1 = np.zeros_like(h1)
            for c_out in range(C2):
                for c_in in range(C1):
                    for k in range(K2):
                        grad_W2[c_out, c_in, k] = np.sum(grad_h2[:, c_out, :] * h1[:, c_in, k:k+h2.shape[2]])
                grad_b2[c_out] = np.sum(grad_h2[:, c_out, :])
            for c_in in range(C1):
                for k in range(K2):
                    grad_h1[:, c_in, k:k+h2.shape[2]] += grad_h2[:, :, :] @ W2[:, c_in, k][:, None].T
            grad_h1 *= (h1 > 0)
            # Conv1 backward
            grad_W1 = np.zeros_like(W1)
            grad_b1 = np.zeros_like(b1)
            for c_out in range(C1):
                for k in range(K1):
                    grad_W1[c_out, 0, k] = np.sum(grad_h1[:, c_out, :] * x[:, 0, k:k+h1.shape[2]])
                grad_b1[c_out] = np.sum(grad_h1[:, c_out, :])
            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t); v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) - LR * L2 * p

    # Export weights
    magic = 0x54434E31  # 'TCN1'
    out = struct.pack("<5i", magic, d, C1, K1, C2, K2, C3)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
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
    int d = hd[1], C1 = hd[2], K1 = hd[3], C2 = hd[4], K2 = hd[5], C3 = hd[6];
    if (d != 64 || C1 != 8 || K1 != 7 || C2 != 8 || K2 != 5 || C3 != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    int pad1 = K1 / 2, pad2 = K2 / 2;
    long expected = 20 + (long)d * 2 * 4 + (long)C1 * 1 * K1 * 4 + C1 * 4
        + (long)C2 * C1 * K2 * 4 + C2 * 4 + (long)C3 * C2 * 4 + C3 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 7);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W1 = p; p += (long)C1 * 1 * K1;
    const float *b1 = p; p += C1;
    const float *W2 = p; p += (long)C2 * C1 * K2;
    const float *b2 = p; p += C2;
    const float *W3 = p; p += (long)C3 * C2;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in_buf = malloc(sizeof(float) * d);
    float *h1 = malloc(sizeof(float) * C1 * d);
    float *h2 = malloc(sizeof(float) * C2 * d);
    float *pooled = malloc(sizeof(float) * C2);
    float *logits = malloc(sizeof(float) * C3);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mu[j]) / sd[j];
        // Conv1: (1, d) -> (C1, d)
        for (int c = 0; c < C1; c++) {
            for (int j = 0; j < d; j++) {
                float sum = b1[c];
                for (int kk = 0; kk < K1; kk++) {
                    int idx = j - pad1 + kk;
                    float v = (idx >= 0 && idx < d) ? in_buf[idx] : 0.0f;
                    sum += v * W1[(c * 1 * K1) + kk];
                }
                h1[c * d + j] = sum > 0 ? sum : 0;
            }
        }
        // Conv2: (C1, d) -> (C2, d)
        for (int c = 0; c < C2; c++) {
            for (int j = 0; j < d; j++) {
                float sum = b2[c];
                for (int c_in = 0; c_in < C1; c_in++) {
                    for (int kk = 0; kk < K2; kk++) {
                        int idx = j - pad2 + kk;
                        float v = (idx >= 0 && idx < d) ? h1[c_in * d + idx] : 0.0f;
                        sum += v * W2[((c * C1 + c_in) * K2) + kk];
                    }
                }
                h2[c * d + j] = sum > 0 ? sum : 0;
            }
        }
        // Global max pool
        for (int c = 0; c < C2; c++) {
            float m = h2[c * d];
            for (int j = 1; j < d; j++) if (h2[c * d + j] > m) m = h2[c * d + j];
            pooled[c] = m;
        }
        // Dense
        for (int c = 0; c < C3; c++) {
            float sum = b3[c];
            for (int j = 0; j < C2; j++) sum += pooled[j] * W3[c * C2 + j];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C3; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```