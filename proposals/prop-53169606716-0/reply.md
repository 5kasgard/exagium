```hypothesis
Family: label-cnn1d (1D CNN for time-series anomaly detection).
Why: The anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that 1D convolutions capture efficiently; label-linear ignores temporal structure by treating each byte independently. A tiny 2-layer CNN (8 channels, kernel 3) has ~250 params, fits in cache, and runs in ~2k cycles/item.
Failure signal: Dev accuracy ≤ label-linear, or CPU cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

C1, C2, K = 8, 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b):
    B, L, C_in = x.shape
    C_out, _, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros((B, L, C_out), dtype=np.float32)
    for c_out in range(C_out):
        for c_in in range(C_in):
            for k in range(K):
                out[:, :, c_out] += x_pad[:, k:k + L, c_in] * w[c_out, c_in, k]
        out[:, :, c_out] += b[c_out]
    return out


def conv1d_backward(dout, x, w):
    B, L, C_in = x.shape
    C_out, _, K = w.shape
    pad = K // 2
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    dw = np.zeros_like(w)
    db = dout.sum(axis=(0, 1))
    dx_pad = np.zeros_like(x_pad)
    for c_out in range(C_out):
        for c_in in range(C_in):
            for k in range(K):
                dw[c_out, c_in, k] = np.sum(dout[:, :, c_out] * x_pad[:, k:k + L, c_in])
                dx_pad[:, k:k + L, c_in] += dout[:, :, c_out] * w[c_out, c_in, k]
    dx = dx_pad[:, pad:pad + L, :]
    return dx, dw, db


def relu_forward(x):
    return np.maximum(x, 0)


def relu_backward(dout, x):
    return dout * (x > 0)


def gap_forward(x):
    return x.mean(axis=1)


def gap_backward(dout, x):
    B, L, C = x.shape
    return dout[:, None, :] / L


def linear_forward(x, w, b):
    return x @ w + b


def linear_backward(dout, x, w):
    dw = x.T @ dout
    db = dout.sum(axis=0)
    dx = dout @ w.T
    return dx, dw, db


def softmax_crossentropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1
    grad /= len(y)
    return loss, grad.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, L = X_bytes.shape
    assert L == 64

    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, :, None]

    rng = np.random.default_rng(SEED)

    scale1 = math.sqrt(6.0 / (1 * K))
    W1 = (rng.uniform(-1, 1, (C1, 1, K)) * scale1).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    scale2 = math.sqrt(6.0 / (C1 * K))
    W2 = (rng.uniform(-1, 1, (C2, C1, K)) * scale2).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    scale3 = math.sqrt(6.0 / C2)
    W3 = (rng.uniform(-1, 1, (C2, 2)) * scale3).astype(np.float32)
    b3 = np.zeros(2, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]

            c1 = conv1d_forward(x, W1, b1)
            r1 = relu_forward(c1)
            c2 = conv1d_forward(r1, W2, b2)
            r2 = relu_forward(c2)
            gap = gap_forward(r2)
            logits = linear_forward(gap, W3, b3)

            _, grad = softmax_crossentropy(logits, yy)

            dgap, dW3, db3 = linear_backward(grad, gap, W3)
            dr2 = gap_backward(dgap, r2)
            dc2 = relu_backward(dr2, c2)
            dr1, dW2, db2 = conv1d_backward(dc2, r1, W2)
            dc1 = relu_backward(dr1, c1)
            _, dW1, db1 = conv1d_backward(dc1, x, W1)

            grads = [dW1, db1, dW2, db2, dW3, db3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                if p.ndim > 1:
                    p -= LR * L2 * p

    magic = 0x434E4E31
    out = struct.pack("<6i", magic, L, C1, C2, K, 2)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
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

static inline float relu(float x) { return x > 0 ? x : 0; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);

    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int L = hd[1], C1 = hd[2], C2 = hd[3], K = hd[4], C = hd[5];
    if (L != 64 || C != 2 || K != 3 || C1 != 8 || C2 != 8) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }

    long expected = 24 + 4L * (C1 * 1 * K + C1 + C2 * C1 * K + C2 + C2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 6);
    float *W1 = ptr; ptr += C1 * 1 * K;
    float *b1 = ptr; ptr += C1;
    float *W2 = ptr; ptr += C2 * C1 * K;
    float *b2 = ptr; ptr += C2;
    float *W3 = ptr; ptr += C2 * C;
    float *b3 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *buf1 = malloc(sizeof(float) * L * C1);
    float *buf2 = malloc(sizeof(float) * L * C2);
    float *gap = malloc(sizeof(float) * C2);
    float *logits = malloc(sizeof(float) * C);

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        for (int l = 0; l < L; l++) {
            for (int c1 = 0; c1 < C1; c1++) {
                float sum = b1[c1];
                for (int ki = 0; ki < K; ki++) {
                    int li = l - pad + ki;
                    float w = W1[(c1 * 1 + 0) * K + ki];
                    if (li >= 0 && li < L) {
                        float x_val = (xi[li] - 127.5f) / 127.5f;
                        sum += x_val * w;
                    }
                }
                buf1[l * C1 + c1] = relu(sum);
            }
        }

        for (int l = 0; l < L; l++) {
            for (int c2 = 0; c2 < C2; c2++) {
                float sum = b2[c2];
                for (int c1 = 0; c1 < C1; c1++) {
                    for (int ki = 0; ki < K; ki++) {
                        int li = l - pad + ki;
                        float w = W2[((c2 * C1 + c1) * K) + ki];
                        if (li >= 0 && li < L) {
                            sum += buf1[li * C1 + c1] * w;
                        }
                    }
                }
                buf2[l * C2 + c2] = relu(sum);
            }
        }

        for (int c2 = 0; c2 < C2; c2++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += buf2[l * C2 + c2];
            gap[c2] = sum / L;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int c2 = 0; c2 < C2; c2++) sum += gap[c2] * W3[c2 * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(buf1); free(buf2); free(gap); free(logits);
    return 0;
}
```