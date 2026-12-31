```hypothesis
Family: haar (Haar wavelet features + logistic regression).
Why: The Haar wavelet efficiently captures localized anomalies (spikes, level shifts) and frequency changes at multiple scales. Logistic regression on wavelet coefficients is extremely fast at inference (O(N) with small constant) and should achieve high accuracy on this synthetic anomaly detection task.
Failure: If dev accuracy is below 0.98 or inference cost exceeds 10k instructions/item, the approach is not competitive.
```

```python
import json, math, struct, sys

import numpy as np

# Haar wavelet transform (orthonormal, in-place on a copy)
def haar_transform(x):
    n = 64
    coeffs = np.zeros(64, dtype=np.float32)
    temp = x.astype(np.float32).copy()
    out_idx = 0
    while n > 1:
        half = n // 2
        for i in range(half):
            even = temp[2*i]
            odd = temp[2*i+1]
            temp[i] = (even + odd) * 0.7071067811865475
            coeffs[out_idx] = (even - odd) * 0.7071067811865475
            out_idx += 1
        n = half
    coeffs[out_idx] = temp[0]
    return coeffs

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_logistic(X, y, C, max_iter, lr, seed):
    """Binary logistic regression with Adam, L2 regularization 1/(2C) * ||w||^2.
       X: (n, d), y: (n,) in {0,1}. Returns w (d,), b (scalar)."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    batch_size = 64
    for _ in range(max_iter):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            xb, yb = X[idx], y[idx]
            t += 1
            # scores
            scores = xb @ w + b
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-scores))
            # gradient of loss = mean((p - y) * x) + w / C
            diff = p - yb
            grad_w = (xb.T @ diff) / len(yb) + w / C
            grad_b = diff.mean()
            # Adam update
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= lr * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
    return w, b

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    # read data
    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)

    # dequantize: (byte/255)*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # compute Haar features
    X_feat = np.zeros((X_float.shape[0], 64), dtype=np.float32)
    for i in range(X_float.shape[0]):
        X_feat[i] = haar_transform(X_float[i])

    # split: last 20% for tuning
    n = X_feat.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X_feat[:split], X_feat[split:]
    y_tr, y_val = y[:split], y[split:]

    # grid search over C (inverse regularization)
    best_acc = -1
    best_C = 1.0
    for C in [0.01, 0.1, 1.0, 10.0, 100.0]:
        w, b = train_logistic(X_tr, y_tr, C, max_iter=2000, lr=0.1, seed=1)
        scores = X_val @ w + b
        preds = (scores > 0).astype(np.int64)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_C = C

    # retrain on all data
    w, b = train_logistic(X_feat, y, best_C, max_iter=2000, lr=0.1, seed=1)

    # write weights.bin
    magic = 0x57415645  # "WAVE"
    num_features = 64
    num_classes = 2
    # We store weights as [num_features, num_classes] but we have binary -> one weight vector.
    # For consistency with infer.c (which expects two classes), we store w for class 1 and -w for class 0? 
    # Actually, we can store a single weight vector and bias for class 1, and infer.c will compute score1 = x@w + b, score0 = 0.
    # But the infer.c expects two classes with weights and bias. We'll store W of shape (64,2) where column 0 is zeros, column 1 is w.
    # And bias [0, b]. Then argmax works.
    W = np.zeros((64, 2), dtype=np.float32)
    W[:, 1] = w
    bias = np.array([0.0, b], dtype=np.float32)

    header = struct.pack("<3i", magic, num_features, num_classes)
    body = W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(weights_out, "wb").write(header + body)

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

/* Haar wavelet transform (orthonormal) on 64 floats.
   Input: x[64], Output: coeffs[64] (details from finest to coarsest, then final approx). */
static void haar_transform(const float *x, float *coeffs) {
    float temp[64];
    memcpy(temp, x, 64 * sizeof(float));
    int n = 64;
    int out_idx = 0;
    const float inv_sqrt2 = 0.7071067811865475f;
    while (n > 1) {
        int half = n / 2;
        for (int i = 0; i < half; i++) {
            float even = temp[2*i];
            float odd = temp[2*i+1];
            temp[i] = (even + odd) * inv_sqrt2;
            coeffs[out_idx++] = (even - odd) * inv_sqrt2;
        }
        n = half;
    }
    coeffs[out_idx] = temp[0];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x57415645) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1];
    int num_classes = hd[2];
    if (num_features != 64 || num_classes != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)num_features * num_classes * 4 + (long)num_classes * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wbuf + 12);
    const float *bias = W + (long)num_features * num_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[64];
    float deq[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize
        for (int j = 0; j < 64; j++) {
            deq[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // Haar features
        haar_transform(deq, feat);
        // compute scores for two classes
        float score0 = bias[0];
        float score1 = bias[1];
        for (int j = 0; j < 64; j++) {
            score0 += feat[j] * W[j * 2 + 0];
            score1 += feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```