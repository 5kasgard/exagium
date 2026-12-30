```hypothesis
The anomaly detection task involves local temporal patterns (spikes, level shifts, frequency changes) that are translation-invariant. A 1D convolutional network with weight sharing across time captures these patterns more efficiently than per-position linear models. The proposed label-conv1d family uses a single convolutional layer (8 filters, kernel 5) followed by global average pooling and a linear classifier, totaling only 66 parameters. It should achieve higher dev accuracy than label-linear at lower inference cost due to fewer operations per item. If dev accuracy does not improve, it indicates the anomalies are not locally structured or the model capacity is insufficient.
```

```python
"""label-conv1d: 1D convolutional network for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: dequantize bytes to [-4,4] -> Conv1d(1,8,k=5,pad=2) -> ReLU
-> GlobalAvgPool -> Linear(8,2). Exported as float32 little-endian."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL = 5
OUT_CH = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(X_bytes):
    # (byte * 8.0 / 255.0) - 4.0  maps 0->-4, 255->4
    return (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    X = dequantize(X_bytes)  # (N, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (OUT_CH, KERNEL), bias: (OUT_CH,)
    Wc = (rng.uniform(-1, 1, (OUT_CH, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(OUT_CH, np.float32)
    # FC weights: (OUT_CH, C), bias: (C,)
    Wf = (rng.uniform(-1, 1, (OUT_CH, C)) * math.sqrt(6.0 / OUT_CH)).astype(np.float32)
    bf = np.zeros(C, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute padded windows for all samples (N, d, KERNEL)
    # We'll compute on the fly per batch to save memory, but N=4000 is small.
    # Instead, we'll use sliding_window_view per batch.
    from numpy.lib.stride_tricks import sliding_window_view

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = x.shape[0]

            # Pad and create windows
            xpad = np.pad(x, ((0,0),(2,2)), mode='constant')  # (B, d+4)
            windows = sliding_window_view(xpad, KERNEL, axis=1)  # (B, d, KERNEL)

            # Forward
            # Conv: (B, d, KERNEL) @ (KERNEL, OUT_CH) -> (B, d, OUT_CH)
            Z = np.einsum('bpk,ck->bpc', windows, Wc) + bc  # (B, d, OUT_CH)
            A = np.maximum(Z, 0)                            # ReLU
            P = A.mean(axis=1)                              # (B, OUT_CH)
            L = P @ Wf + bf                                 # (B, C)

            # Softmax cross-entropy
            L = L - L.max(axis=1, keepdims=True)
            expL = np.exp(L)
            probs = expL / expL.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dL = (probs / B).astype(np.float32)             # (B, C)

            # Backward
            dWf = P.T @ dL + L2 * Wf                        # (OUT_CH, C)
            dbf = dL.sum(axis=0)                            # (C,)
            dP = dL @ Wf.T                                  # (B, OUT_CH)
            dA = dP[:, None, :] / d                         # (B, 1, OUT_CH)
            dZ = dA * (Z > 0)                               # (B, d, OUT_CH)
            dWc = np.einsum('bpk,bpc->ck', windows, dZ) + L2 * Wc  # (OUT_CH, KERNEL)
            dbc = dZ.sum(axis=(0,1))                        # (OUT_CH,)
            dwindows = np.einsum('bpc,ck->bpk', dZ, Wc)     # (B, d, KERNEL)
            # Accumulate gradient to xpad
            dxpad = np.zeros_like(xpad)
            for k in range(KERNEL):
                dxpad[:, k:k+d] += dwindows[:, :, k]
            dx = dxpad[:, 2:-2]                             # (B, d)  (not used further)

            grads = [dWc, dbc, dWf, dbf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434F4E31  # 'CON1'
    header = struct.pack("<5i", magic, d, C, KERNEL, OUT_CH)
    body = (Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wf.astype("<f4").tobytes() +
            bf.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0 or 1).
 * Weights format: magic(0x434F4E31), d, C, kernel, out_ch; then float32
 * Wc[out_ch][kernel], bc[out_ch], Wf[out_ch][C], bf[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], kernel = hd[3], out_ch = hd[4];
    if (d != 64 || C != 2 || kernel != 5 || out_ch != 8) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 20L + 4L * (out_ch * kernel + out_ch + out_ch * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Wc = (const float *)(hd + 5);
    const float *bc = Wc + out_ch * kernel;
    const float *Wf = bc + out_ch;
    const float *bf = Wf + out_ch * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize: (byte * 8.0/255.0) - 4.0
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        // Conv + ReLU + GlobalAvgPool
        for (int c = 0; c < out_ch; c++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) {
                float acc = bc[c];
                for (int kk = 0; kk < kernel; kk++) {
                    int idx = p + kk - 2;  // padding=2
                    if (idx >= 0 && idx < d) acc += xf[idx] * Wc[c * kernel + kk];
                }
                if (acc > 0.0f) sum += acc;
            }
            pooled[c] = sum / d;
        }

        // Linear
        for (int cl = 0; cl < C; cl++) {
            float sc = bf[cl];
            for (int c = 0; c < out_ch; c++) sc += pooled[c] * Wf[c * C + cl];
            scores[cl] = sc;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```