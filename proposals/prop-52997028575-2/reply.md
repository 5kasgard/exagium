```hypothesis
Family: dilated-cnn-1d (dilated 1D CNN with global pooling). The 64-sample quantized sinusoids carry anomalies (spikes, level shifts, frequency changes) that are local or change periodic structure. Two dilated conv layers (dilation 1 then 4, kernel 3, 8 channels each) capture multi-scale temporal patterns with ~1k params. Global average pooling + linear head yields a tiny, fast model. If dev accuracy ≤ label-linear (~0.9695) or instructions/item > 10k, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

C1, C2 = 8, 8
K = 3
D1, D2 = 1, 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 32, 300000, 100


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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0
    X = X[:, :, None]
    rng = np.random.default_rng(SEED)

    W1 = (rng.uniform(-1, 1, (K, 1, C1)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    W2 = (rng.uniform(-1, 1, (K, C1, C2)) * math.sqrt(6.0 / (K * C1))).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    W3 = (rng.uniform(-1, 1, (C2, C)) * math.sqrt(6.0 / C2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        B = x.shape[0]
        out1 = np.zeros((B, 62, C1), np.float32)
        for i in range(62):
            out1[:, i, :] = x[:, i:i+3, 0] @ W1[:, 0, :] + b1
        out1 = np.maximum(out1, 0)

        out2 = np.zeros((B, 54, C2), np.float32)
        for i in range(54):
            patch = out1[:, [i, i+4, i+8], :]
            out2[:, i, :] = np.einsum('bkc,kco->bo', patch, W2) + b2
        out2 = np.maximum(out2, 0)

        pooled = out2.mean(axis=1)
        logits = pooled @ W3 + b3
        return logits, (out1, out2, pooled)

    def softmax_grad(logits, y):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            logits, (out1, out2, pooled) = forward(x_batch)
            grad_logits = softmax_grad(logits, y_batch)

            grad_W3 = pooled.T @ grad_logits + L2 * W3
            grad_b3 = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W3.T

            grad_out2 = grad_pooled[:, None, :] / 54.0
            grad_out2 *= (out2 > 0)

            grad_W2 = np.zeros_like(W2)
            grad_b2 = np.zeros_like(b2)
            grad_out1 = np.zeros_like(out1)
            for i in range(54):
                patch = out1[:, [i, i+4, i+8], :]
                g = grad_out2[:, i, :]
                for k in range(3):
                    grad_W2[k] += patch[:, k, :].T @ g
                grad_b2 += g.sum(axis=0)
                for k in range(3):
                    grad_out1[:, i + k*4, :] += g @ W2[k].T
            grad_W2 += L2 * W2

            grad_out1 *= (out1 > 0)

            grad_W1 = np.zeros_like(W1)
            grad_b1 = np.zeros_like(b1)
            for i in range(62):
                patch = x_batch[:, i:i+3, 0]
                g = grad_out1[:, i, :]
                grad_W1[:, 0, :] += patch.T @ g
                grad_b1 += g.sum(axis=0)
            grad_W1 += L2 * W1

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x44434E31
    out = struct.pack("<8i", magic, d, C1, C2, K, D1, D2, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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

    if (nw < 32 || hd[0] != 0x44434E31) { fprintf(stderr, "bad weights\n"); return 3; }

    int d = hd[1], C1 = hd[2], C2 = hd[3], K = hd[4], D1 = hd[5], D2 = hd[6], C = hd[7];
    if (d != 64 || K != 3 || D1 != 1 || D2 != 4 || C != 2 || C1 <= 0 || C2 <= 0) {
        fprintf(stderr, "bad weights config\n"); return 3;
    }

    long expected = 32 +
                    (long)K * 1 * C1 * 4 +
                    (long)C1 * 4 +
                    (long)K * C1 * C2 * 4 +
                    (long)C2 * 4 +
                    (long)C2 * C * 4 +
                    (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 8);
    const float *W1 = p; p += K * 1 * C1;
    const float *b1 = p; p += C1;
    const float *W2 = p; p += K * C1 * C2;
    const float *b2 = p; p += C2;
    const float *W3 = p; p += C2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *out1 = malloc(62 * C1 * sizeof(float));
    float *out2 = malloc(54 * C2 * sizeof(float));
    float *pooled = malloc(C2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        for (int t = 0; t < 62; t++) {
            for (int c = 0; c < C1; c++) {
                float sum = b1[c];
                for (int kk = 0; kk < 3; kk++) sum += xf[t + kk] * W1[kk * C1 + c];
                out1[t * C1 + c] = sum > 0 ? sum : 0;
            }
        }

        for (int t = 0; t < 54; t++) {
            for (int c = 0; c < C2; c++) {
                float sum = b2[c];
                for (int kk = 0; kk < 3; kk++) {
                    int src = t + kk * 4;
                    for (int c1 = 0; c1 < C1; c1++)
                        sum += out1[src * C1 + c1] * W2[(kk * C1 + c1) * C2 + c];
                }
                out2[t * C2 + c] = sum > 0 ? sum : 0;
            }
        }

        for (int c = 0; c < C2; c++) {
            float sum = 0;
            for (int t = 0; t < 54; t++) sum += out2[t * C2 + c];
            pooled[c] = sum / 54.0f;
        }

        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int c2 = 0; c2 < C2; c2++) sum += pooled[c2] * W3[c2 * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```