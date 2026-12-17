```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global average pool, 2-class logits) with per-position z-score normalization fused into the first layer. Anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions detect better than per-position linear weights. The model has ~100 parameters, so it trains fast and infers in ~2k cycles/item. If dev accuracy ≤ label-linear, the inductive bias doesn't help here.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input(64,1) -> z-score per position -> Conv1D(8 filters, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Dense(2)
Exported weights: magic 0x434E4E31, d=64, F=8, K=5, C=2; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C], mu[d], sd[d].
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1, deterministic."""
import json, math, struct, sys

import numpy as np

F, K, C = 8, 5, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = K // 2
MAGIC = 0x434E4E31  # 'CNN1' little-endian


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # per-position z-score (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # [n, d]

    # init conv weights: [F, K], fc weights: [F, C]
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: [B, d]
        B = xb.shape[0]
        # conv: [B, d, F]
        h = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                h[:, :, f] += np.roll(xb, -k + PAD, axis=1) * conv_w[f, k]
        h += conv_b
        h = np.maximum(h, 0)  # ReLU
        # global avg pool: [B, F]
        h = h.mean(axis=1)
        # fc: [B, C]
        out = h @ fc_w + fc_b
        return out, h

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs / len(yy), probs

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h = forward(xb)
            g, _ = softmax_grad(logits, yb)  # [B, C]

            # fc grads
            g_fc_w = h.T @ g + L2 * fc_w
            g_fc_b = g.sum(axis=0)

            # backprop through pool: [B, F] -> [B, d, F]
            gh_pool = g @ fc_w.T  # [B, F]
            gh_pool = gh_pool[:, None, :] / d  # [B, 1, F]

            # ReLU grad
            gh_pool = gh_pool * (h[:, None, :] > 0)  # h is [B, F], need [B, d, F] -> use original conv out
            # Actually need conv output before ReLU. Recompute or store.
            # Let's recompute conv out for this batch:
            conv_out = np.zeros((len(xb), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += np.roll(xb, -k + PAD, axis=1) * conv_w[f, k]
            conv_out += conv_b
            gh_relu = gh_pool * (conv_out > 0)  # [B, d, F]

            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                g_conv_b[f] = gh_relu[:, :, f].sum()
                for k in range(K):
                    rolled = np.roll(xb, -k + PAD, axis=1)
                    g_conv_w[f, k] = (rolled * gh_relu[:, :, f]).sum()
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Fuse per-position normalization into conv weights for faster inference:
    # (x - mu)/sd -> conv: sum_k w[k] * (x[j+k] - mu[j+k])/sd[j+k]
    # = sum_k (w[k]/sd[j+k]) * x[j+k] - sum_k w[k]*mu[j+k]/sd[j+k]
    # This depends on position j, so we can't fuse into a single conv kernel.
    # Instead, store mu, sd and normalize in inference (cheap: 64 sub + 64 mul).
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Architecture: z-score per position -> Conv1D(8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Dense(2) -> argmax
 * Weights format: magic 0x434E4E31, d, F, K, C; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C], mu[d], sd[d]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected arch params\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C + d + d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p; p += C;
    const float *mu = p; p += d;
    const float *sd = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score normalization
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1D with padding (pad=2 for K=5)
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            for (int j = 0; j < d; j++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    if (idx >= 0 && idx < d) acc += xn[idx] * w[kk];
                }
                conv_out[j * F + f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xn); free(conv_out); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```