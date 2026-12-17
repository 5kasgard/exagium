```hypothesis
Family: label-tinycnn (multi-scale 1D CNN with global pooling). The 64-step quantized sinusoids have
temporal structure that per-position linear models miss: spikes are local high-frequency bursts,
level shifts are sustained offsets, frequency changes alter the period. A tiny CNN with kernels
3/5/7 (4 filters each) + global average pooling + linear head captures these at ~110 parameters.
Train: numpy Adam, deterministic, exports raw weights. Infer: direct convolution in C, no LUTs.
Fails if dev accuracy <= label-linear (linear already captures mean/variance well) or latency > 2x.
```
```python
"""label-tinycnn: Multi-scale 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: Input(64,1) -> 3 parallel Conv1D(k=3,5,7, 4 filters each, pad=same) -> ReLU
-> GlobalAvgPool -> Concat(12) -> Linear(2) -> logits.
Exports raw weights (C-order float32): magic, d=64, C=2, n_filters=4, kernels=[3,5,7];
conv_w[3][4][k], conv_b[3][4], fc_w[12][2], fc_b[2]. Deterministic (seed=1), Adam lr=3e-3."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNELS = [3, 5, 7]
N_FILTERS = 4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def conv1d_forward(x, w, b):  # x: (B, L, 1), w: (F, K, 1), b: (F,) -> (B, L, F)
    B, L, _ = x.shape
    F, K, _ = w.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    out = np.zeros((B, L, F), np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + L, 0] * w[f, k, 0]
        out[:, :, f] += b[f]
    return out


def conv1d_backward(dy, x, w):  # dy: (B, L, F), x: (B, L, 1), w: (F, K, 1)
    B, L, _ = x.shape
    F, K, _ = w.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    dw = np.zeros_like(w)
    db = dy.sum(axis=(0, 1))
    dx = np.zeros_like(x)
    for f in range(F):
        for k in range(K):
            dw[f, k, 0] = (dy[:, :, f] * xp[:, k:k + L, 0]).sum()
            dx[:, :, 0] += dy[:, :, f] * w[f, k, 0]
    return dx, dw, db


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Normalize to [-1, 1] roughly: (x - 127.5) / 127.5
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5
    X = X[:, :, None]  # (N, 64, 1)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize conv weights: 3 branches, each (F, K, 1)
    conv_w = []
    conv_b = []
    for K in KERNELS:
        scale = math.sqrt(6.0 / (K * 1))
        w = rng.uniform(-scale, scale, (N_FILTERS, K, 1)).astype(np.float32)
        b = np.zeros(N_FILTERS, np.float32)
        conv_w.append(w)
        conv_b.append(b)

    # FC: (12,) -> (2,)
    fc_w = rng.uniform(-math.sqrt(6.0 / 12), math.sqrt(6.0 / 12), (12, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = []
    for i in range(3):
        params.append(conv_w[i])
        params.append(conv_b[i])
    params.append(fc_w)
    params.append(fc_b)

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            B = len(idx)

            # Forward
            branch_outs = []
            for i in range(3):
                h = conv1d_forward(x, conv_w[i], conv_b[i])
                h = np.maximum(h, 0)  # ReLU
                # Global average pool
                gap = h.mean(axis=1)  # (B, F)
                branch_outs.append(gap)
            feat = np.concatenate(branch_outs, axis=1)  # (B, 12)
            logits = feat @ fc_w + fc_b
            g = softmax_grad(logits, yy)  # (B, C)

            # Backward
            grads = []
            # FC
            dfc_w = feat.T @ g + L2 * fc_w
            dfc_b = g.sum(axis=0)
            grads.append(dfc_w)
            grads.append(dfc_b)
            # Backprop to branches
            dfeat = g @ fc_w.T  # (B, 12)
            for i in range(3):
                dgap = dfeat[:, i * N_FILTERS:(i + 1) * N_FILTERS]  # (B, F)
                # GAP backward: (B, F) -> (B, L, F) uniform
                dh = dgap[:, None, :] / 64.0  # (B, 1, F) broadcast to (B, L, F)
                # ReLU backward
                h_pre = conv1d_forward(x, conv_w[i], conv_b[i])
                dh *= (h_pre > 0).astype(np.float32)
                # Conv backward
                dx, dw, db = conv1d_backward(dh, x, conv_w[i])
                grads.append(dw)
                grads.append(db)
                # Note: dx not used further (input is not learned)

            # Adam update
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[j]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic: 0x54434E31 ('T','C','N','1')
    out = struct.pack("<5i", 0x54434E31, d, C, N_FILTERS, len(KERNELS))
    for K in KERNELS:
        out += struct.pack("<i", K)
    # Conv weights: for each branch, F*K floats (filter-major: f, then k)
    for i in range(3):
        out += conv_w[i].transpose(0, 1, 2).astype("<f4").tobytes()  # (F, K, 1) -> flat
        out += conv_b[i].astype("<f4").tobytes()
    # FC weights: (12, C) row-major, then bias (C,)
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1).
 * Weights format (little-endian):
 *   int32 magic=0x54434E31, d=64, C=2, F=4, n_kernels=3
 *   int32 kernels[3] = {3,5,7}
 *   For each kernel: float conv_w[F][K], float conv_b[F]
 *   float fc_w[12][C], float fc_b[C]
 * Convolution: valid padding with symmetric zero-pad (K//2 each side) to keep length 64.
 * ReLU -> GlobalAvgPool -> concat -> Linear -> argmax.
 * Single-threaded, no allocations in hot loop. */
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
    int d = hd[1], C = hd[2], F = hd[3], n_kernels = hd[4];
    if (d != 64 || C != 2 || F != 4 || n_kernels != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int32_t *kernels = hd + 5;
    float *ptr = (float *)(kernels + n_kernels);
    // Expected size: 3*(F*K + F) + 12*C + C = 3*(4*K+4) + 24 + 2, K=3,5,7 -> 3*(12+20+28)+26 = 180+26=206 floats
    long expected = 20 + 4 * (3 * (4 * (3 + 5 + 7) + 4 * 3) + 12 * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float conv_w[3][4][7];  // max K=7
    float conv_b[3][4];
    for (int ki = 0; ki < 3; ki++) {
        int K = kernels[ki];
        for (int f = 0; f < F; f++) {
            for (int k = 0; k < K; k++) {
                conv_w[ki][f][k] = *ptr++;
            }
        }
        for (int f = 0; f < F; f++) conv_b[ki][f] = *ptr++;
    }
    float fc_w[12][2];
    for (int i = 0; i < 12; i++) for (int c = 0; c < 2; c++) fc_w[i][c] = *ptr++;
    float fc_b[2];
    for (int c = 0; c < 2; c++) fc_b[c] = *ptr++;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12];
    float logits[2];
    float h_buf[64];  // temp for conv output per filter

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1] in registers
        float xnorm[64];
        for (int j = 0; j < 64; j++) xnorm[j] = (xi[j] - 127.5f) / 127.5f;

        int feat_idx = 0;
        for (int ki = 0; ki < 3; ki++) {
            int K = kernels[ki];
            int pad = K / 2;
            for (int f = 0; f < F; f++) {
                // Convolution with same padding
                for (int j = 0; j < 64; j++) {
                    float acc = conv_b[ki][f];
                    for (int kk = 0; kk < K; kk++) {
                        int idx = j + kk - pad;
                        float xv = (idx >= 0 && idx < 64) ? xnorm[idx] : 0.0f;
                        acc += xv * conv_w[ki][f][kk];
                    }
                    h_buf[j] = acc > 0.0f ? acc : 0.0f;  // ReLU
                }
                // Global average pool
                float sum = 0.0f;
                for (int j = 0; j < 64; j++) sum += h_buf[j];
                feat[feat_idx++] = sum / 64.0f;
            }
        }
        // FC
        for (int c = 0; c < 2; c++) {
            float acc = fc_b[c];
            for (int j = 0; j < 12; j++) acc += feat[j] * fc_w[j][c];
            logits[c] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```