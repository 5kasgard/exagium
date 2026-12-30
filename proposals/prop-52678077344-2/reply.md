```hypothesis
Family: label-cnn1d (1D convolutional net with weight sharing across time).
Why: The anomaly signal is temporal; a small 1D CNN (embed→conv3→ReLU→global avg pool→linear) shares weights across the 64 steps, capturing local spike/shift/frequency patterns that a per-position linear model misses, while staying tiny (≈2.5k params) and fast (one convolution pass).
Failure signal: dev accuracy ≤ label-linear (≈0.95) or instructions/item ≥ 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-byte embedding (E=8) -> 1D conv (K=16 filters, kernel=3, pad=1) -> ReLU
-> global average pooling -> linear (2 classes). Adam, L2, deterministic seed 1."""
import json, math, struct, sys

import numpy as np

E, K, KERNEL = 8, 16, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = KERNEL // 2  # 1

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
    d = X.shape[1]          # 64
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (K, E, KERNEL)) * math.sqrt(6.0 / (E * KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_w = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # forward
            # embed: (B, d, E)
            x_emb = emb[xb]             # (B, d, E)
            # conv: pad then slide
            x_pad = np.pad(x_emb, ((0,0),(PAD,PAD),(0,0)), mode='constant')  # (B, d+2, E)
            conv_out = np.zeros((B, d, K), np.float32)
            for k in range(K):
                for kk in range(KERNEL):
                    conv_out[:, :, k] += x_pad[:, kk:kk+d, :] @ conv_w[k, :, kk]
            conv_out += conv_b
            h = np.maximum(conv_out, 0)                 # ReLU
            # global average pooling over time
            pool = h.mean(axis=1)                       # (B, K)
            logits = pool @ lin_w + lin_b               # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = (probs / B).astype(np.float32)   # (B, C)

            # backward
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T                # (B, K)
            grad_h = grad_pool[:, None, :] / d               # (B, 1, K) broadcast over time
            grad_h = grad_h * (h > 0)                        # ReLU mask
            grad_conv_b = grad_h.sum(axis=(0,1))
            grad_conv_w = np.zeros_like(conv_w)
            for k in range(K):
                for kk in range(KERNEL):
                    grad_conv_w[k, :, kk] = x_pad[:, kk:kk+d, :].transpose(0,2,1) @ grad_h[:, :, k]
            grad_conv_w += L2 * conv_w
            # embedding gradient
            grad_emb = np.zeros_like(emb)
            for k in range(K):
                for kk in range(KERNEL):
                    # x_pad[:, kk:kk+d, :] gets gradient from grad_h[:, :, k]
                    # scatter-add into grad_emb at indices xb
                    g = grad_h[:, :, k]                      # (B, d)
                    # for each position, add g[b, pos] * conv_w[k, :, kk] to emb[xb[b, pos]]
                    # vectorized via np.add.at
                    for pos in range(d):
                        np.add.at(grad_emb, xb[:, pos], g[:, pos, None] * conv_w[k, :, kk])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights.bin
    # magic 0x434E4E31 ("CNN1"), d, E, K, KERNEL, C
    hdr = struct.pack("<6i", 0x434E4E31, d, E, K, KERNEL, C)
    blob = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], KERNEL = hd[4], C = hd[5];
    int PAD = KERNEL / 2;
    long expected = 24L
        + 4L * 256 * E
        + 4L * K * E * KERNEL
        + 4L * K
        + 4L * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + K * E * KERNEL;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embed */
        for (int t = 0; t < d; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        /* conv1d with padding */
        for (int t = 0; t < d; t++) {
            for (int kk = 0; kk < K; kk++) {
                float sum = conv_b[kk];
                for (int kp = 0; kp < KERNEL; kp++) {
                    int src = t + kp - PAD;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (kk * E * KERNEL + kp * E);
                        const float *xe = x_emb + src * E;
                        for (int ee = 0; ee < E; ee++) sum += xe[ee] * w[ee];
                    }
                }
                conv_out[t * K + kk] = sum > 0 ? sum : 0;  /* ReLU */
            }
        }

        /* global average pooling */
        for (int kk = 0; kk < K; kk++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * K + kk];
            pool[kk] = sum / d;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int kk = 0; kk < K; kk++) sum += pool[kk] * lin_w[kk * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```