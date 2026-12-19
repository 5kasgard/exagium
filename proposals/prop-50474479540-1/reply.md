```hypothesis
Family: label-conv1d – a tiny 1D CNN (16 filters, kernel 5, valid conv + global average pooling + linear).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small CNN learns
translation-invariant detectors for them while adding only ~130 parameters. It should beat the linear baseline
on accuracy with negligible CPU overhead.
Failure: Dev accuracy ≤ label-linear or inference instructions/item > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-normalization -> Conv1D(16 filters, kernel=5, valid) -> ReLU ->
GlobalAveragePool -> Linear(2) -> Softmax. Adam lr=1e-3, L2=1e-4, batch=64, epochs=50.
Weights format: magic 0x434E5631, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
F, K = 16, 5  # filters, kernel size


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
    assert C == 2 and d == 64

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # valid convolution output length
    L = d - K + 1  # 60

    # parameters
    conv_w = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    conv_b = np.zeros(F, np.float32)
    dense_w = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):  # x: (batch, d)
        # conv valid
        batch = x.shape[0]
        conv_out = np.zeros((batch, L, F), np.float32)
        for f in range(F):
            for i in range(L):
                conv_out[:, i, f] = (x[:, i:i+K] @ conv_w[f]) + conv_b[f]
        h = np.maximum(conv_out, 0)  # ReLU
        # global average pool
        pooled = h.mean(axis=1)  # (batch, F)
        logits = pooled @ dense_w + dense_b
        return logits, h, pooled

    def loss_grad(logits, y_batch):
        # softmax cross-entropy gradient
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs / len(y_batch)  # (batch, C)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = Xn[idx]
            y_batch = y[idx]

            logits, h, pooled = forward(x_batch)
            g = loss_grad(logits, y_batch)  # (batch, C)

            # dense gradients
            g_dense_w = pooled.T @ g + L2 * dense_w
            g_dense_b = g.sum(axis=0)

            # backprop through pool (average)
            g_pooled = g @ dense_w.T  # (batch, F)

            # backprop through ReLU
            g_h = g_pooled[:, None, :] / L  # (batch, 1, F) broadcast to (batch, L, F)
            g_h = g_h * (h > 0)

            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for i in range(L):
                    g_conv_w[f] += (x_batch[:, i:i+K].T @ g_h[:, i, f]).astype(np.float32)
                g_conv_b[f] = g_h[:, i, f].sum()

            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights: magic, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int L = d - K + 1;  // 60

    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv valid + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < L; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[t + kk] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < L; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / L;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```