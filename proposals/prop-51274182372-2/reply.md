```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5, global average pooling + linear head).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; weight-sharing convolutions detect them better than per-byte linear models while staying extremely small (~68 params, ~3k FLOPs/item).
Failure signal: If dev accuracy does not exceed label-linear, the inductive bias (locality + pooling) is mismatched or capacity too low.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> norm -> Conv1d(1->8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=50, seed=1. Exports norm stats + weights."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 50
F, K = 8, 5  # filters, kernel size
PAD = K // 2
MAGIC = 0x434E5631  # 'CNV1'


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
    n, d = X.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # normalization (global over all train bytes)
    x_flat = X.astype(np.float32).ravel()
    x_mean = x_flat.mean()
    x_std = x_flat.std() or 1.0
    Xn = (X.astype(np.float32) - x_mean) / x_std  # (n, 64)

    # init weights
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))  # He init for ReLU
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (B, 64)
        B = xb.shape[0]
        # conv: (B, 64, F)
        conv_out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            w = W_conv[f]
            for k in range(K):
                idx = k - PAD
                if idx < 0:
                    # left pad: zero (since normalized mean=0)
                    conv_out[:idx + K, f] += xb[:idx + K, -idx:] * w[k]  # wrong, simpler: loop positions
        # Let's do efficient vectorized conv with padding
        # Pad input: (B, 64 + 2*PAD)
        xpad = np.pad(xb, ((0, 0), (PAD, PAD)), mode='constant')  # (B, 74)
        # im2col: (B, 64, K)
        cols = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1)  # (B, 64, K)
        conv_out = np.einsum('bik,fk->bif', cols, W_conv) + b_conv  # (B, 64, F)
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global average pool over time
        pooled = h.mean(axis=1)  # (B, F)
        # Linear
        logits = pooled @ W_lin.T + b_lin  # (B, C)
        return logits, h, pooled

    def backward(xb, yb, logits, h, pooled):
        B = xb.shape[0]
        # softmax + cross-entropy grad
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B  # (B, C)
        # linear grad
        g_W_lin = probs.T @ pooled + L2 * W_lin
        g_b_lin = probs.sum(axis=0)
        # pool grad
        g_pooled = probs @ W_lin  # (B, F)
        # ReLU grad
        g_h = g_pooled[:, None, :] / d  # (B, 1, F) -> broadcast to (B, 64, F)
        g_h[h == 0] = 0
        # conv grad
        xpad = np.pad(xb, ((0, 0), (PAD, PAD)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(xpad, K, axis=1)  # (B, 64, K)
        g_W_conv = np.einsum('bik,bif->fk', cols, g_h) + L2 * W_conv
        g_b_conv = g_h.sum(axis=(0, 1))
        return [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, h, pooled = forward(xb)
            grads = backward(xb, yb, logits, h, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    # struct: magic, d, C, F, K, x_mean, x_std, W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]
    out = struct.pack("<5i2f", MAGIC, d, C, F, K, x_mean, x_std)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: norm -> Conv1d(1->8, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(8->2).
 * Weights layout (little-endian): magic, d, C, F, K, mean, std, W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    float *hdr = (float *)wb;
    int32_t *ihdr = (int32_t *)wb;
    if (nw < 24 || ihdr[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = ihdr[1], C = ihdr[2], F = ihdr[3], K = ihdr[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float x_mean = hdr[5], x_std = hdr[6];
    float *ptr = hdr + 7;
    float *W_conv = ptr; ptr += F * K;
    float *b_conv = ptr; ptr += F;
    float *W_lin = ptr; ptr += C * F;
    float *b_lin = ptr; ptr += C;
    long expected = 24 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], h[64][8], pooled[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - x_mean) / x_std;
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float b = b_conv[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk;  // pad=2
                    if (idx >= 0 && idx < d) sum += xn[idx] * w[kk];
                }
                h[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global average pool
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += h[t][f];
            pooled[f] = s / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            const float *w = W_lin + c * F;
            for (int f = 0; f < F; f++) s += pooled[f] * w[f];
            logits[c] = s;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```