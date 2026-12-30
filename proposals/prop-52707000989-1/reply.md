```hypothesis
Family: label-cnn1d (1D CNN with shared embedding, two conv layers, global max pooling). Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) in 64-sample windows; a CNN with small kernels learns translation-invariant detectors, while label-linear treats each position independently. Failure signal: dev accuracy ≤ label-linear, or training diverges / fails reproducibility.
```
```python
import json, math, struct, sys

import numpy as np

E = 4
C1 = 8
K1 = 5
C2 = 8
K2 = 3
POOL = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 32, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b, stride=1, padding=0):
    L, Cin = x.shape
    Cout, _, K = w.shape
    L_out = (L + 2 * padding - K) // stride + 1
    out = np.zeros((L_out, Cout), dtype=np.float32)
    for i in range(L_out):
        start = i * stride - padding
        for c_out in range(Cout):
            val = b[c_out]
            for k in range(K):
                pos = start + k
                if 0 <= pos < L:
                    for c_in in range(Cin):
                        val += x[pos, c_in] * w[c_out, c_in, k]
            out[i, c_out] = val
    return out


def maxpool1d_forward(x, kernel, stride):
    L, C = x.shape
    L_out = (L - kernel) // stride + 1
    out = np.zeros((L_out, C), dtype=np.float32)
    for i in range(L_out):
        start = i * stride
        out[i] = x[start:start + kernel].max(axis=0)
    return out


def global_maxpool_forward(x):
    return x.max(axis=0)


def relu(x):
    return np.maximum(x, 0)


def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    w1 = (rng.uniform(-1, 1, (C1, E, K1)) * math.sqrt(6.0 / (E * K1))).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    w2 = (rng.uniform(-1, 1, (C2, C1, K2)) * math.sqrt(6.0 / (C1 * K2))).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    w3 = (rng.uniform(-1, 1, (C, C2)) * math.sqrt(6.0 / C2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, w1, b1, w2, b2, w3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            x_emb = emb[x_batch]

            conv1_out = np.zeros((B, d, C1), dtype=np.float32)
            for i in range(B):
                conv1_out[i] = conv1d_forward(x_emb[i], w1, b1, stride=1, padding=2)
            conv1_out = relu(conv1_out)

            pool_len = d // POOL
            pool1_out = np.zeros((B, pool_len, C1), dtype=np.float32)
            for i in range(B):
                pool1_out[i] = maxpool1d_forward(conv1_out[i], POOL, POOL)

            conv2_out = np.zeros((B, pool_len, C2), dtype=np.float32)
            for i in range(B):
                conv2_out[i] = conv1d_forward(pool1_out[i], w2, b2, stride=1, padding=1)
            conv2_out = relu(conv2_out)

            gmp_out = np.zeros((B, C2), dtype=np.float32)
            for i in range(B):
                gmp_out[i] = global_maxpool_forward(conv2_out[i])

            logits = gmp_out @ w3.T + b3
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)

            grad_w3 = grad_logits.T @ gmp_out + L2 * w3
            grad_b3 = grad_logits.sum(axis=0)
            grad_gmp = grad_logits @ w3

            grad_conv2 = np.zeros_like(conv2_out)
            for i in range(B):
                max_pos = conv2_out[i].argmax(axis=0)
                for c in range(C2):
                    grad_conv2[i, max_pos[c], c] = grad_gmp[i, c]
            grad_conv2 *= (conv2_out > 0)

            grad_w2 = np.zeros_like(w2)
            grad_b2 = np.zeros_like(b2)
            grad_pool1 = np.zeros_like(pool1_out)
            for i in range(B):
                for c2 in range(C2):
                    grad_b2[c2] += grad_conv2[i, :, c2].sum()
                    for pos in range(pool_len):
                        start = pos - 1
                        for k in range(K2):
                            p = start + k
                            if 0 <= p < pool_len:
                                for c1 in range(C1):
                                    grad_w2[c2, c1, k] += grad_conv2[i, pos, c2] * pool1_out[i, p, c1]
                                    grad_pool1[i, p, c1] += grad_conv2[i, pos, c2] * w2[c2, c1, k]
            grad_w2 += L2 * w2

            grad_conv1 = np.zeros_like(conv1_out)
            for i in range(B):
                for pos in range(pool_len):
                    start = pos * POOL
                    window = conv1_out[i, start:start + POOL]
                    max_idx = window.argmax(axis=0)
                    for c1 in range(C1):
                        grad_conv1[i, start + max_idx[c1], c1] += grad_pool1[i, pos, c1]
            grad_conv1 *= (conv1_out > 0)

            grad_w1 = np.zeros_like(w1)
            grad_b1 = np.zeros_like(b1)
            grad_emb = np.zeros_like(emb)
            for i in range(B):
                for c1 in range(C1):
                    grad_b1[c1] += grad_conv1[i, :, c1].sum()
                    for pos in range(d):
                        start = pos - 2
                        for k in range(K1):
                            p = start + k
                            if 0 <= p < d:
                                for e in range(E):
                                    grad_w1[c1, e, k] += grad_conv1[i, pos, c1] * x_emb[i, p, e]
                                    grad_emb[x_batch[i, p], e] += grad_conv1[i, pos, c1] * w1[c1, e, k]
            grad_w1 += L2 * w1

            grads = [grad_emb, grad_w1, grad_b1, grad_w2, grad_b2, grad_w3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    out = struct.pack("<9i", magic, d, E, C1, K1, C2, K2, POOL, C)
    out += emb.astype("<f4").tobytes()
    out += w1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += w2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += w3.astype("<f4").tobytes()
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

#define MAX_D 64
#define E 4
#define C1 8
#define K1 5
#define C2 8
#define K2 3
#define POOL 4
#define MAX_C 2

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], e = hd[2], c1 = hd[3], k1 = hd[4], c2 = hd[5], k2 = hd[6], pool = hd[7], C = hd[8];
    if (d != MAX_D || e != E || c1 != C1 || k1 != K1 || c2 != C2 || k2 != K2 || pool != POOL || C != MAX_C) {
        fprintf(stderr, "unexpected architecture params\n"); return 3; }
    long expected = 36 + 4L * (256*E + C1*E*K1 + C1 + C2*C1*K2 + C2 + C*C2 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 9);
    const float *emb = ptr; ptr += 256 * E;
    const float *w1 = ptr; ptr += C1 * E * K1;
    const float *b1 = ptr; ptr += C1;
    const float *w2 = ptr; ptr += C2 * C1 * K2;
    const float *b2 = ptr; ptr += C2;
    const float *w3 = ptr; ptr += C * C2;
    const float *b3 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_emb[MAX_D][E];
    float conv1_out[MAX_D][C1];
    float pool1_out[MAX_D/POOL][C1];
    float conv2_out[MAX_D/POOL][C2];
    float gmp_out[C2];
    float logits[MAX_C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *eptr = emb + xi[j] * E;
            for (int ee = 0; ee < E; ee++) x_emb[j][ee] = eptr[ee];
        }

        for (int j = 0; j < d; j++) {
            for (int oc = 0; oc < C1; oc++) {
                float val = b1[oc];
                for (int kk = 0; kk < K1; kk++) {
                    int p = j - 2 + kk;
                    if (p >= 0 && p < d) {
                        for (int ic = 0; ic < E; ic++) {
                            val += x_emb[p][ic] * w1[((oc * E + ic) * K1 + kk)];
                        }
                    }
                }
                conv1_out[j][oc] = val > 0 ? val : 0;
            }
        }

        int pool_len = d / POOL;
        for (int j = 0; j < pool_len; j++) {
            int start = j * POOL;
            for (int oc = 0; oc < C1; oc++) {
                float maxv = conv1_out[start][oc];
                for (int p = 1; p < POOL; p++) {
                    float v = conv1_out[start + p][oc];
                    if (v > maxv) maxv = v;
                }
                pool1_out[j][oc] = maxv;
            }
        }

        for (int j = 0; j < pool_len; j++) {
            for (int oc = 0; oc < C2; oc++) {
                float val = b2[oc];
                for (int kk = 0; kk < K2; kk++) {
                    int p = j - 1 + kk;
                    if (p >= 0 && p < pool_len) {
                        for (int ic = 0; ic < C1; ic++) {
                            val += pool1_out[p][ic] * w2[((oc * C1 + ic) * K2 + kk)];
                        }
                    }
                }
                conv2_out[j][oc] = val > 0 ? val : 0;
            }
        }

        for (int oc = 0; oc < C2; oc++) {
            float maxv = conv2_out[0][oc];
            for (int j = 1; j < pool_len; j++) {
                float v = conv2_out[j][oc];
                if (v > maxv) maxv = v;
            }
            gmp_out[oc] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float val = b3[c];
            for (int oc = 0; oc < C2; oc++) {
                val += gmp_out[oc] * w3[c * C2 + oc];
            }
            logits[c] = val;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```