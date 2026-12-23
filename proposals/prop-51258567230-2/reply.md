```hypothesis
Family: label-cnn1d. A 1D CNN with 8 filters of kernel size 5, ReLU, global max pooling, and a linear classifier. It captures local temporal patterns (spikes, frequency shifts) better than a linear model while staying small (≈1KB weights). Expect higher dev accuracy than label-linear; if not, the anomalies may be too global or the model overfits the small training set.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1, K=8, L=5, stride=1, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs min(100, ceil(600000/n)). Deterministic (seed 1)."""
import json, math, struct, sys

import numpy as np

K, L = 8, 5          # conv filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31   # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score
    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)   # (n, d)

    T = d - L + 1  # conv output length

    # parameters
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / K), (C, K))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # pre-allocate buffers for forward/backward
    conv_out = np.zeros((BATCH, T, K), np.float32)
    relu_out = np.zeros((BATCH, T, K), np.float32)
    pooled = np.zeros((BATCH, K), np.float32)
    argmax_idx = np.zeros((BATCH, K), np.int32)
    logits = np.zeros((BATCH, C), np.float32)
    probs = np.zeros((BATCH, C), np.float32)

    # im2col matrix for batch: (BATCH*T, L)
    patches = np.zeros((BATCH * T, L), np.float32)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bsz = len(idx)
            xb = Xn[idx]          # (bsz, d)
            yb = y[idx]           # (bsz,)

            # ----- forward -----
            # im2col
            for i in range(bsz):
                for t_i in range(T):
                    patches[i * T + t_i] = xb[i, t_i:t_i + L]
            # conv
            np.dot(patches[:bsz * T], conv_w.T, out=conv_out[:bsz].reshape(bsz * T, K))
            conv_out[:bsz] += conv_b
            # ReLU
            np.maximum(conv_out[:bsz], 0, out=relu_out[:bsz])
            # global max pool
            for i in range(bsz):
                for k in range(K):
                    am = 0
                    mv = relu_out[i, 0, k]
                    for t_i in range(1, T):
                        v = relu_out[i, t_i, k]
                        if v > mv:
                            mv = v
                            am = t_i
                    pooled[i, k] = mv
                    argmax_idx[i, k] = am
            # linear
            np.dot(pooled[:bsz], lin_w.T, out=logits[:bsz])
            logits[:bsz] += lin_b
            # softmax + cross-entropy gradient
            maxlog = logits[:bsz].max(axis=1, keepdims=True)
            exp = np.exp(logits[:bsz] - maxlog)
            probs[:bsz] = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs[:bsz] /= bsz

            # ----- backward -----
            # linear
            dlin_w = probs[:bsz].T @ pooled[:bsz] + L2 * lin_w
            dlin_b = probs[:bsz].sum(axis=0)
            dpooled = probs[:bsz] @ lin_w

            # max pool backprop
            drelu = np.zeros((bsz, T, K), np.float32)
            for i in range(bsz):
                for k in range(K):
                    drelu[i, argmax_idx[i, k], k] = dpooled[i, k]

            # ReLU backprop
            dconv = drelu * (conv_out[:bsz] > 0)

            # conv backprop
            dconv_flat = dconv.reshape(bsz * T, K)
            dconv_w = dconv_flat.T @ patches[:bsz * T] + L2 * conv_w
            dconv_b = dconv_flat.sum(axis=0)

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- export weights -----
    # layout: magic, d, K, L, C, mu[d], sd[d], conv_w[K][L], conv_b[K], lin_w[C][K], lin_b[C]
    hdr = struct.pack("<5i", MAGIC, d, K, L, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1d(K=8, L=5) -> ReLU -> GlobalMaxPool -> Linear(2).
 * Weights: magic, d, K, L, C, mu[d], sd[d], conv_w[K][L], conv_b[K], lin_w[C][K], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C < 1 || C > 256 || K < 1 || L < 1 || d < L) { fprintf(stderr, "bad dims\n"); return 3; }
    int T = d - L + 1;
    long expected = 20L + 4L * (d + d + (long)K * L + K + (long)C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *lin_w = conv_b + K;
    const float *lin_b = lin_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * T * K);
    float *maxv = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];
        // conv + ReLU + max pool
        for (int f = 0; f < K; f++) maxv[f] = -INFINITY;
        for (int t = 0; t < T; t++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                const float *w = conv_w + (long)f * L;
                for (int l = 0; l < L; l++) sum += norm[t + l] * w[l];
                if (sum < 0) sum = 0;
                if (sum > maxv[f]) maxv[f] = sum;
            }
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < K; f++) sum += maxv[f] * lin_w[(long)c * K + f];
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