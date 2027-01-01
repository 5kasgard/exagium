```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The 64-sample windows are time series where anomalies (spikes, level shifts, frequency changes) manifest as local or global temporal deviations. A small 1D CNN with multiple kernel sizes can detect these patterns better than per-position linear models. Expected win: >0.98 dev accuracy at <30k instructions/item. Failure sign: accuracy ≤ label-linear (0.9695) or >50k instructions.
```
```python
"""label-cnn1d: 1D CNN for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position byte normalization -> Conv1d(F filters, K kernel, padding) -> ReLU ->
GlobalMaxPool -> Dense(C=2). Exported as lookup tables + weights for fast C inference.
Deterministic (seed=1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 5, 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
PAD = K // 2
MAGIC = 0x434E4E31  # 'CNN1'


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

    # Per-position normalization lookup: [d, 256] -> float32
    lookup = np.zeros((d, 256), dtype=np.float32)
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        lookup[j] = ((np.arange(256, dtype=np.float64) - mu) / sd).astype(np.float32)

    # Normalized input: [n, d]
    Z = np.zeros((n, d), dtype=np.float32)
    for j in range(d):
        Z[:, j] = lookup[j, X[:, j]]

    # Conv weights: [F, K], bias: [F]
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)

    # Dense weights: [F, C], bias: [C]
    W_dense = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_dense = np.zeros(C, dtype=np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: [B, C], y_idx: [B]
        max_logit = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logit)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            B = len(yy)

            # Forward: conv + ReLU
            # z: [B, d] -> conv -> [B, d, F] (with padding)
            conv_out = np.zeros((B, d, F), dtype=np.float32)
            for f in range(F):
                for k in range(K):
                    pos = k - PAD
                    if pos < 0:
                        src = z[:, :d + pos]
                        dst = conv_out[:, -pos:, f]
                    elif pos > 0:
                        src = z[:, pos:]
                        dst = conv_out[:, :-pos, f]
                    else:
                        src = z
                        dst = conv_out[:, :, f]
                    dst += src * W_conv[f, k]
                conv_out[:, :, f] += b_conv[f]

            # ReLU
            h = np.maximum(conv_out, 0)

            # Global max pool over time: [B, F]
            pool = h.max(axis=1)

            # Dense
            logits = pool @ W_dense + b_dense  # [B, C]

            # Backward
            g_logits = softmax_grad(logits, yy)  # [B, C]

            g_W_dense = pool.T @ g_logits + L2 * W_dense  # [F, C]
            g_b_dense = g_logits.sum(axis=0)              # [C]

            g_pool = g_logits @ W_dense.T                 # [B, F]
            g_h = g_pool[:, None, :] * (h > 0)            # [B, d, F]

            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                g_b_conv[f] = g_h[:, :, f].sum()
                for k in range(K):
                    pos = k - PAD
                    if pos < 0:
                        g_W_conv[f, k] = (z[:, :d + pos] * g_h[:, -pos:, f]).sum() + L2 * W_conv[f, k]
                    elif pos > 0:
                        g_W_conv[f, k] = (z[:, pos:] * g_h[:, :-pos, f]).sum() + L2 * W_conv[f, k]
                    else:
                        g_W_conv[f, k] = (z * g_h[:, :, f]).sum() + L2 * W_conv[f, k]

            grads = [g_W_conv, g_b_conv, g_W_dense, g_b_dense]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # header: magic, d, F, K, C
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    # lookup: [d, 256] float32
    lookup_bytes = lookup.astype("<f4").tobytes()
    # conv weights: [F, K], conv bias: [F]
    conv_w_bytes = W_conv.astype("<f4").tobytes()
    conv_b_bytes = b_conv.astype("<f4").tobytes()
    # dense weights: [F, C], dense bias: [C]
    dense_w_bytes = W_dense.astype("<f4").tobytes()
    dense_b_bytes = b_dense.astype("<f4").tobytes()

    out = header + lookup_bytes + conv_w_bytes + conv_b_bytes + dense_w_bytes + dense_b_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * 1D CNN with global max pooling for 64-byte anomaly detection.
 * Format: magic(0x434E4E31), d, F, K, C; lookup[d][256]; W_conv[F][K]; b_conv[F]; W_dense[F][C]; b_dense[C] */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 256 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *lookup = (const float *)(hd + 5);
    const float *W_conv = lookup + (size_t)d * 256;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (size_t)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < d; t++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int src_pos = t + kk - PAD;
                    if (src_pos >= 0 && src_pos < d) {
                        float val = lookup[(size_t)src_pos * 256 + xi[src_pos]];
                        acc += val * wf[kk];
                    }
                }
                conv_out[(size_t)t * F + f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global max pool over time
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[(size_t)t * F + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = b_dense[c];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * W_dense[(size_t)f * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```