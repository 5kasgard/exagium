```hypothesis
Family: label-tinycnn. A 1D CNN with 8 filters of kernel size 5, global average pooling, and a linear head. The per-position z-scoring from label-linear is kept, then a tiny convolution captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. The model has ~200 float32 weights, so inference is a few hundred FLOPs per item. If dev accuracy does not exceed label-linear by at least 1%, the family is not justified.
```

```python
"""label-tinycnn: 1D CNN (8 filters, kernel 5) + global avg pool + linear head.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x54494E59, d=64, C=2, K=8, ksize=5
  float32 mean[d], std[d]
  float32 conv_w[K][ksize], conv_b[K]
  float32 fc_w[K][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, KSIZE = 8, 5  # filters, kernel size
PAD = KSIZE // 2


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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2 and card["task"] == "anomaly"

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (N, d)

    # He init for conv, Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / KSIZE), (K, KSIZE))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad_width = ((0, 0), (PAD, PAD))
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # pad for same convolution
            xp = np.pad(x, pad_width, mode='constant')  # (B, d+2*pad)

            # forward conv
            conv_out = np.zeros((B, d, K), np.float32)
            for f in range(K):
                w = conv_w[f]
                for i in range(d):
                    conv_out[:, i, f] = np.dot(xp[:, i:i+KSIZE], w) + conv_b[f]
            relu = np.maximum(conv_out, 0)

            # global average pooling
            pool = relu.mean(axis=1)  # (B, K)

            # linear
            logits = pool @ fc_w + fc_b  # (B, C)

            # softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B  # (B, C)

            # backward linear
            g_fc_w = pool.T @ probs + L2 * fc_w
            g_fc_b = probs.sum(axis=0)
            g_pool = probs @ fc_w.T  # (B, K)

            # backward pooling
            g_relu = g_pool[:, None, :] / d  # (B, 1, K) -> broadcast to (B, d, K)

            # backward ReLU
            g_relu[relu == 0] = 0

            # backward conv
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(K):
                gf = g_relu[:, :, f]  # (B, d)
                g_conv_b[f] = gf.sum()
                for k in range(KSIZE):
                    g_conv_w[f, k] = np.dot(gf.T, xp[:, k:k+d]).sum() + L2 * conv_w[f, k]

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54494E59  # 'YNIT' little-endian
    header = struct.pack("<5i", magic, d, C, K, KSIZE)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], KSIZE = hd[4];
    if (d != 64 || C != 2 || K != 8 || KSIZE != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = KSIZE / 2;
    long expected = 20L + 4L*(2*d + K*KSIZE + K + K*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float*)(wb + 20);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + K*KSIZE;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xp = malloc((d + 2*PAD) * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        for (int j = 0; j < d; j++) {
            xp[PAD + j] = (xi[j] - mu[j]) / sd[j];
        }
        for (int j = 0; j < PAD; j++) xp[j] = xp[d + PAD + j] = 0.0f;

        // convolution + ReLU
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + f*KSIZE;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < KSIZE; kk++) sum += xp[t+kk] * w[kk];
                conv_out[t*K + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t*K + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += pool[f] * fc_w[f*C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```