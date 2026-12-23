```hypothesis
Family: label-conv1d (tiny 1D CNN). Anomalies are local temporal patterns (spikes, level shifts, freq changes) that convolution detects better than linear per-byte weights. A 5-tap conv with 8 filters + global max-pool + 2-class linear head has ~66 params, trains in <1s, and inference is a few hundred FLOPs/item. If dev accuracy ≤ label-linear, the inductive bias adds no value here.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64,1) -> Conv1D(8 filters, kernel=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(8->2).
Exported weights: magic 0x434E5631, d=64, F=8, K=5, C=2; float32 W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

F, K, C = 8, 5, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 200000, 50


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # z-score per position (ordinal types)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[..., None]  # (n, 64, 1)

    n = Xn.shape[0]
    rng = np.random.default_rng(SEED)

    # He init for conv
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    # Xavier for fc
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, 64, 1)
        B = x.shape[0]
        # conv: (B, 64, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - K // 2
                idx = np.clip(idx, 0, d - 1)
                conv_out[:, :, f] += x[:, idx, 0] * W_conv[f, k]
        conv_out += b_conv
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pool over time
        pooled = h.max(axis=1)  # (B, F)
        # fc
        logits = pooled @ W_fc + b_fc
        return logits, pooled, h

    def softmax_grad(logits, y_idx):
        # logits: (B, C), y_idx: (B,)
        m = logits.max(axis=1, keepdims=True)
        e = np.exp(logits - m)
        p = e / e.sum(axis=1, keepdims=True)
        p[np.arange(len(y_idx)), y_idx] -= 1.0
        return p / len(y_idx)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, h = forward(xb)
            g = softmax_grad(logits, yb)  # (B, C)

            # fc grads
            dW_fc = pooled.T @ g + L2 * W_fc
            db_fc = g.sum(axis=0)

            # backprop through pool (max)
            # pooled = max over time of h; gradient flows to argmax positions
            dh = np.zeros_like(h)
            pool_idx = h.argmax(axis=1)  # (B, F)
            for b in range(len(yb)):
                for f in range(F):
                    dh[b, pool_idx[b, f], f] = (g[b] @ W_fc[f])[0]  # scalar

            # backprop through ReLU
            dh[h <= 0] = 0

            # conv grads
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    idx_t = np.arange(d) + k - K // 2
                    idx_t = np.clip(idx_t, 0, d - 1)
                    dW_conv[f, k] = (xb[:, idx_t, 0] * dh[:, :, f]).sum() + L2 * W_conv[f, k]
                db_conv[f] = dh[:, :, f].sum()

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: store conv weights as [F][K], but infer expects per-position lookup?
    # We'll export the trained params directly; infer will do the conv.
    # Also store mu, sd for input normalization.
    out = struct.pack("<5i", 0x434E5631, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x434E5631, d, F, K, C; float32 mu[d], sd[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t offset = 20;
    float *mu = (float *)(wb + offset); offset += d * 4;
    float *sd = (float *)(wb + offset); offset += d * 4;
    float *W_conv = (float *)(wb + offset); offset += F * K * 4;
    float *b_conv = (float *)(wb + offset); offset += F * 4;
    float *W_fc = (float *)(wb + offset); offset += F * C * 4;
    float *b_fc = (float *)(wb + offset);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xn[64];
    float conv_out[64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // conv + ReLU + global max pool (fused)
        for (int f = 0; f < F; f++) pooled[f] = -INFINITY;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - K / 2;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    sum += xn[idx] * W_conv[f * K + kk];
                }
                float h = sum > 0.0f ? sum : 0.0f;
                if (h > pooled[f]) pooled[f] = h;
            }
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```