```hypothesis
Family: label-tcn1 (tiny 1D CNN). Why: anomalies are local temporal patterns (spike, level shift, freq change) that per-byte linear models miss; a 4-filter kernel-3 conv + global pooling captures these with ~600 bytes weights and ~1K ops/item. Failure: if dev accuracy <= label-linear, the temporal structure isn't exploitable at this scale.
```
```python
"""label-tcn1: tiny 1D CNN for fixed-size byte sequences. python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Exports: magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], W[F][K], b[F], W2[F][C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 30
K = 3          # kernel size
F = 4          # filters
PAD = K // 2   # same padding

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and K == 3 and F == 4

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init conv weights
    W_conv = rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):  # x: (B, d)
        B = x.shape[0]
        # conv1d same padding
        x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')  # (B, d+2)
        # im2col: (B, d, K)
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, d, K)
        # conv: (B, d, F)
        conv_out = np.einsum('bdk,fk->bdf', cols, W_conv) + b_conv
        h = np.maximum(conv_out, 0)  # ReLU
        # global average pooling
        pooled = h.mean(axis=1)  # (B, F)
        logits = pooled @ W_fc + b_fc  # (B, C)
        return logits, pooled, h, cols

    def softmax_grad(logits, y_idx):
        B = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B  # (B, C)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, h, cols = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)
            # fc grads
            g_W_fc = pooled.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)
            # pool grad
            g_pooled = g_logits @ W_fc.T  # (B, F)
            # ReLU grad
            g_h = g_pooled[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)
            g_h = g_h * (h > 0)
            # conv grads
            g_W_conv = np.einsum('bdk,bdf->fk', cols, g_h) + L2 * W_conv
            g_b_conv = g_h.sum(axis=(0,1))
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    W_conv, b_conv, W_fc, b_fc = params
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, F, C)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Tiny 1D CNN: per-pos normalize -> conv1d(K=3,F=4,pad=1) -> ReLU -> global avg pool -> linear -> argmax.
 * Weights: magic 0x434E4E31, d, K, F, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 4 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d same padding (pad=1)
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[f * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```