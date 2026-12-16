```hypothesis
Family: label-tcn1 (1-layer Temporal ConvNet with global pooling). The 64-sample windows are time series where anomalies (spikes, level shifts, frequency changes) manifest as local temporal patterns. A small 1D convolution (kernel=3, 8 filters) + ReLU + global average pooling + linear head captures these shift-invariant patterns better than per-position linear features, while adding only ~2K FLOPs/item. If dev accuracy doesn't exceed label-linear by ≥1%, the anomalies lack useful local structure or the linear per-position baselines already suffice.
```
```python
"""label-tcn1: 1D ConvNet (kernel=3, K filters) + ReLU + GlobalAvgPool + Linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54434E31, d=64, K, kernel=3, C=2; float32 mean[d], std[d], conv_w[K][3], conv_b[K], fc_w[K][2], fc_b[2]."""
import json, math, struct, sys

import numpy as np

K = 8
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    assert d == 64 and KERNEL == 3 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (like label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, d)

    # He init for conv: (K, KERNEL)
    Wc = (rng.uniform(-1, 1, (K, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(K, np.float32)
    # Xavier init for fc: (K, C)
    Wf = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    pad = KERNEL // 2  # 1 for kernel=3
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    def softmax_grad(logits, yy):
        # logits: (B, C), yy: (B,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Pad: (B, d+2)
            xp = np.pad(x, ((0, 0), (pad, pad)), mode='edge')

            # Conv forward: (B, d, K)
            # h[b, i, k] = sum_j xp[b, i+j, 0] * Wc[k, j] + bc[k]
            h = np.zeros((B, d, K), np.float32)
            for k in range(K):
                for j in range(KERNEL):
                    h[:, :, k] += xp[:, j:j+d] * Wc[k, j]
            h += bc

            # ReLU
            a = np.maximum(h, 0)

            # Global average pool: (B, K)
            gap = a.mean(axis=1)

            # FC forward: (B, C)
            logits = gap @ Wf + bf

            # Loss gradient
            g_logits = softmax_grad(logits, yy)  # (B, C)

            # FC gradients
            g_Wf = gap.T @ g_logits + L2 * Wf   # (K, C)
            g_bf = g_logits.sum(axis=0)          # (C,)

            # GAP gradient: (B, K)
            g_gap = g_logits @ Wf.T

            # ReLU gradient: (B, d, K)
            g_a = g_gap[:, None, :] / d          # broadcast over positions
            g_h = g_a * (h > 0)

            # Conv gradients
            g_Wc = np.zeros_like(Wc)
            g_bc = np.zeros_like(bc)
            for k in range(K):
                for j in range(KERNEL):
                    g_Wc[k, j] = np.sum(xp[:, j:j+d] * g_h[:, :, k]) + L2 * Wc[k, j]
                g_bc[k] = np.sum(g_h[:, :, k])

            grads = [g_Wc, g_bc, g_Wf, g_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, K, kernel, C
    hdr = struct.pack("<5i", 0x54434E31, d, K, KERNEL, C)
    out = hdr
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * 1D ConvNet (kernel=3, K filters) + ReLU + GlobalAvgPool + Linear.
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + K * kernel + K + K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std + d;                    // [K][3]
    const float *bc   = Wc + K * kernel;            // [K]
    const float *Wf   = bc + K;                     // [K][2]
    const float *bf   = Wf + K * C;                 // [2]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * K * sizeof(float)); // reused buffer
    float *gap = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1D with padding='edge', kernel=3
        // Output: conv_out[pos*K + filt]
        for (int j = 0; j < d; j++) {
            float xjm1 = (j == 0) ? xn[0] : xn[j-1];
            float xj   = xn[j];
            float xjp1 = (j == d-1) ? xn[d-1] : xn[j+1];
            for (int f = 0; f < K; f++) {
                const float *w = Wc + f * 3;
                float v = xjm1 * w[0] + xj * w[1] + xjp1 * w[2] + bc[f];
                conv_out[j * K + f] = v > 0.0f ? v : 0.0f; // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < K; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv_out[j * K + f];
            gap[f] = sum / d;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < K; f++) sum += gap[f] * Wf[f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```