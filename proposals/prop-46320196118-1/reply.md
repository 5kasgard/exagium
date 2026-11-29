```hypothesis
Family: label-poly (linear on selected polynomial features). Quadratic pixel interactions capture stroke junctions and curves critical for 8x8 digits. Correlation-based selection keeps inference cheap (320 features vs 64). If dev accuracy ≤ 0.9613, the selected interactions are not more informative than raw pixels.
```
```python
"""label-poly: linear model on z-scored pixels + top-K quadratic features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

K = 256                # number of quadratic features to keep
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C59     # 'POLY' little-endian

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
    rng = np.random.default_rng(SEED)

    # z-score each pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # compute all quadratic features (i<=j) and their max absolute correlation with any class
    n = Z.shape[0]
    Y_onehot = np.zeros((n, C), np.float32)
    Y_onehot[np.arange(n), y] = 1.0
    quad_idx = []
    quad_corr = []
    for i in range(d):
        for j in range(i, d):
            q = Z[:, i] * Z[:, j]
            # correlation with each class
            corr = np.abs(q @ Y_onehot) / n         # (C,)
            max_corr = corr.max()
            quad_idx.append((i, j))
            quad_corr.append(max_corr)
    quad_idx = np.array(quad_idx, dtype=np.uint8)
    quad_corr = np.array(quad_corr, dtype=np.float32)
    topk = np.argsort(quad_corr)[-K:][::-1]
    sel_idx = quad_idx[topk]                        # (K, 2)

    # build design matrix [Z, quadratic]
    Q = (Z[:, sel_idx[:, 0]] * Z[:, sel_idx[:, 1]]).astype(np.float32)
    D = np.concatenate([Z, Q], axis=1)              # (n, d+K)
    m = D.shape[1]

    # linear model with Adam
    W = (rng.uniform(-1, 1, (m, C)) * math.sqrt(6.0 / m)).astype(np.float32)
    b = np.zeros(C, np.float32)
    m_state = np.zeros_like(W); v_state = np.zeros_like(W)
    mb_state = np.zeros_like(b); vb_state = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            d_batch, y_batch = D[idx], y[idx]
            # softmax gradient
            logits = d_batch @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            probs /= len(y_batch)
            # gradients
            grad_W = d_batch.T @ probs + L2 * W
            grad_b = probs.sum(axis=0)
            t += 1
            # Adam update
            m_state = 0.9 * m_state + 0.1 * grad_W
            v_state = 0.999 * v_state + 0.001 * grad_W * grad_W
            m_hat = m_state / (1 - 0.9 ** t)
            v_hat = v_state / (1 - 0.999 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            mb_state = 0.9 * mb_state + 0.1 * grad_b
            vb_state = 0.999 * vb_state + 0.001 * grad_b * grad_b
            mb_hat = mb_state / (1 - 0.9 ** t)
            vb_hat = vb_state / (1 - 0.999 ** t)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # pack weights: magic, d, K, C; mu[d], sd[d]; sel_idx[K,2]; W[(d+K),C]; b[C]
    header = struct.pack("<4i", MAGIC, d, K, C)
    body = header
    body += mu.astype("<f4").tobytes()
    body += sd.astype("<f4").tobytes()
    body += sel_idx.astype("<B").tobytes()
    body += W.astype("<f4").tobytes()
    body += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(body)

if __name__ == "__main__":
    main()
```
```c
/* label-poly infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x504F4C59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const uint8_t *sel_idx = (const uint8_t *)(sd + d);
    const float *W = (const float *)(sel_idx + 2*K);
    const float *b = W + (long)(d + K) * C;

    long expected = 16 + 4L*d*2 + 2L*K + 4L*((long)(d+K)*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * (d + K));
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-scored pixels
        for (int j = 0; j < d; j++) feat[j] = (xi[j] - mu[j]) / sd[j];
        // selected quadratic features
        for (int q = 0; q < K; q++) {
            int i1 = sel_idx[2*q], i2 = sel_idx[2*q+1];
            feat[d + q] = feat[i1] * feat[i2];
        }
        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < d+K; f++) {
            float v = feat[f];
            if (v == 0.0f) continue;
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += v * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```