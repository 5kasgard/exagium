```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embeddings, ReLU, global max-pooling, and a linear classifier.
Why: Character-level sequences exhibit strong local patterns (n-grams); convolution with weight sharing captures these efficiently while keeping parameters small. The model learns distributed representations that generalize better than fixed n-gram counts.
Failure signal: If dev accuracy ≤ 0.5157 (Kneser-Ney), it shows that pure neural local features without explicit count-based smoothing cannot surpass classical LM interpolation on this data scale.
```

```python
"""label-conv1d: 1D CNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed(256->E), conv1d(E->F, kernel K, ReLU), global max-pool, linear(F->C).
Hyperparameters: E=16, K=3, F=32, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E5631, d, E, K, F, C (int32); then float32 arrays in order:
emb[256*E], conv_w[F*E*K], conv_b[F], dense_w[F*C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

E, K, F = 16, 3, 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k):  # x: (n, d, E) -> (n, d-k+1, E*k)
    n, d, e = x.shape
    cols = []
    for i in range(d - k + 1):
        cols.append(x[:, i:i + k].reshape(n, e * k))
    return np.stack(cols, axis=1)  # (n, d-k+1, E*k)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # init
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (b, d)
            yb = y[idx]  # (b,)
            b = xb.shape[0]

            # forward
            xe = emb[xb]  # (b, d, E)
            xc = im2col(xe, K)  # (b, d-K+1, E*K)
            conv_out = xc @ conv_w.T + conv_b  # (b, d-K+1, F)
            h = np.maximum(conv_out, 0)  # ReLU
            pooled = h.max(axis=1)  # (b, F)
            logits = pooled @ dense_w + dense_b  # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backward
            grad_dense_w = pooled.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_w.T  # (b, F)

            # max-pool backward: only max positions get gradient
            max_mask = (h == pooled[:, None, :])  # (b, d-K+1, F)
            grad_h = max_mask * grad_pooled[:, None, :]  # (b, d-K+1, F)
            grad_relu = grad_h * (conv_out > 0)

            # conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_relu.sum(axis=(0, 1))
            for i in range(d - K + 1):
                grad_conv_w += grad_relu[:, i].T @ xc[:, i]
            grad_conv_w += L2 * conv_w

            # embedding backward via im2col gradient
            grad_xc = grad_relu @ conv_w  # (b, d-K+1, E*K)
            grad_xe = np.zeros_like(xe)
            for i in range(d - K + 1):
                grad_xe[:, i:i + K] += grad_xc[:, i].reshape(b, K, E)
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, xb.ravel(), grad_xe.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<6i", magic, d, E, K, F, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: int32 magic(0x434E5631), d, E, K, F, C; then float32 arrays:
 * emb[256*E], conv_w[F*E*K], conv_b[F], dense_w[F*C], dense_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 24
        + 256L * E * 4
        + (long)F * E * K * 4
        + (long)F * 4
        + (long)F * C * 4
        + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xe = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(xe + p * E, e, E * sizeof(float));
        }

        // conv1d + ReLU
        int out_len = d - K + 1;
        for (int t = 0; t < out_len; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *xek = xe + (t + kk) * E;
                    const float *w = conv_w + f * E * K + kk * E;
                    for (int e = 0; e < E; e++) sum += xek[e] * w[e];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * dense_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xe); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```