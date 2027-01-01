```hypothesis
Family: tiny1dcnn — a minimal 2-layer 1D CNN (8 ch @ k=5, 16 ch @ k=3, GAP, linear) with per-position z-score normalization. The sinusoidal anomalies (spikes, level shifts, frequency changes) create localized spectral/temporal signatures that small convolutions can detect better than per-position linear models. Expect >0.975 dev accuracy at ~15k insn/item. Failure: <0.97 accuracy or >30k insn/item due to C implementation overhead.
```

```python
"""tiny1dcnn: 2-layer 1D CNN for 64-sample anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture
C1_OUT, C1_K = 8, 5
C2_OUT, C2_K = 16, 3
SEED = 1
LR, L2 = 1e-3, 1e-4
BATCH = 32
EPOCHS = 50
MAGIC = 0x54494E59  # 'TINY'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def im2col_1d(x, k, pad):
    """x: [B, T, C_in] -> [B*T, C_in*k] with zero padding."""
    B, T, C_in = x.shape
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    cols = np.zeros((B*T, C_in*k), dtype=np.float32)
    for t in range(T):
        cols[t::T, :] = x_pad[:, t:t+k, :].reshape(B, C_in*k)
    return cols

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-score on all training data
    rng = np.random.default_rng(SEED)
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd).reshape(n, d, 1)  # [n, 64, 1]

    # Init weights
    # Conv1: [C1_OUT, 1, C1_K] -> flat [C1_OUT, C1_K]
    scale1 = math.sqrt(6.0 / (1 * C1_K))
    W1 = (rng.uniform(-1, 1, (C1_OUT, C1_K)) * scale1).astype(np.float32)
    b1 = np.zeros(C1_OUT, np.float32)
    # Conv2: [C2_OUT, C1_OUT, C2_K] -> flat [C2_OUT, C1_OUT*C2_K]
    scale2 = math.sqrt(6.0 / (C1_OUT * C2_K))
    W2 = (rng.uniform(-1, 1, (C2_OUT, C1_OUT * C2_K)) * scale2).astype(np.float32)
    b2 = np.zeros(C2_OUT, np.float32)
    # Linear: [C, C2_OUT]
    scale3 = math.sqrt(6.0 / C2_OUT)
    W3 = (rng.uniform(-1, 1, (C, C2_OUT)) * scale3).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]           # [B, 64, 1]
            yy = y[idx]          # [B]
            B = x.shape[0]

            # Forward
            # Conv1: im2col -> [B*64, 5] @ [5, 8] -> [B*64, 8] -> [B, 64, 8]
            col1 = im2col_1d(x, C1_K, C1_K//2)          # [B*64, 5]
            conv1 = col1 @ W1.T + b1                     # [B*64, 8]
            relu1 = np.maximum(conv1, 0)
            h1 = relu1.reshape(B, 64, C1_OUT)

            # Conv2: im2col -> [B*64, 8*3] @ [8*3, 16] -> [B*64, 16] -> [B, 64, 16]
            col2 = im2col_1d(h1, C2_K, C2_K//2)         # [B*64, 24]
            conv2 = col2 @ W2.T + b2                     # [B*64, 16]
            relu2 = np.maximum(conv2, 0)
            h2 = relu2.reshape(B, 64, C2_OUT)

            # Global Average Pool over time -> [B, 16]
            gap = h2.mean(axis=1)

            # Linear -> [B, 2]
            logits = gap @ W3.T + b3

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # [B, 2]

            # Backprop
            # Linear
            grad_W3 = grad_logits.T @ gap + L2 * W3       # [2, 16]
            grad_b3 = grad_logits.sum(axis=0)             # [2]
            grad_gap = grad_logits @ W3                   # [B, 16]

            # GAP: broadcast grad to each time step
            grad_h2 = grad_gap[:, None, :] / 64.0         # [B, 64, 16]
            grad_relu2 = grad_h2.reshape(B*64, C2_OUT)    # [B*64, 16]
            grad_relu2[conv2.reshape(B*64, C2_OUT) <= 0] = 0

            # Conv2
            grad_W2 = grad_relu2.T @ col2 + L2 * W2       # [16, 24]
            grad_b2 = grad_relu2.sum(axis=0)              # [16]
            grad_col2 = grad_relu2 @ W2                   # [B*64, 24]

            # Unpool col2 -> grad_h1 [B, 64, 8]
            grad_h1 = np.zeros((B, 64, C1_OUT), np.float32)
            for tt in range(64):
                for kk in range(C2_K):
                    c_in = tt + kk - C2_K//2
                    if 0 <= c_in < 64:
                        grad_h1[:, c_in, :] += grad_col2[tt::64, kk*C1_OUT:(kk+1)*C1_OUT]

            # ReLU1
            grad_relu1 = grad_h1.reshape(B*64, C1_OUT)
            grad_relu1[conv1 <= 0] = 0

            # Conv1
            grad_W1 = grad_relu1.T @ col1 + L2 * W1       # [8, 5]
            grad_b1 = grad_relu1.sum(axis=0)              # [8]
            # grad_col1 not needed (input is fixed)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, mu[64], sd[64], W1[8*5], b1[8], W2[16*24], b2[16], W3[2*16], b3[2]
    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* tiny1dcnn inference: ./infer weights.bin in.rec N
 * 1D CNN: 2 conv layers (8@5, 16@3) + GAP + Linear(2). Per-position z-score input. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

#define D 64
#define C1_OUT 8
#define C1_K 5
#define C1_PAD 2
#define C2_OUT 16
#define C2_K 3
#define C2_PAD 1
#define CLASSES 2

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x54494E59 || hd[1] != D || hd[2] != CLASSES) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    float *p = (float*)(hd + 3);
    float *mu = p; p += D;
    float *sd = p; p += D;
    float *W1 = p; p += C1_OUT * C1_K;
    float *b1 = p; p += C1_OUT;
    float *W2 = p; p += C2_OUT * (C1_OUT * C2_K);
    float *b2 = p; p += C2_OUT;
    float *W3 = p; p += CLASSES * C2_OUT;
    float *b3 = p; p += CLASSES;
    if ((char*)p - (char*)wb != nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf1 = malloc(D * C1_OUT * sizeof(float));
    float *buf2 = malloc(D * C2_OUT * sizeof(float));
    float gap[C2_OUT];
    float logits[CLASSES];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Normalize + Conv1 (im2col on the fly)
        for (int t = 0; t < D; t++) {
            float xn = (xi[t] - mu[t]) / sd[t];
            for (int oc = 0; oc < C1_OUT; oc++) {
                float acc = b1[oc];
                for (int kk = 0; kk < C1_K; kk++) {
                    int ti = t + kk - C1_PAD;
                    if (ti >= 0 && ti < D) {
                        float xin = (xi[ti] - mu[ti]) / sd[ti];
                        acc += xin * W1[oc * C1_K + kk];
                    }
                }
                buf1[t * C1_OUT + oc] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Conv2
        for (int t = 0; t < D; t++) {
            for (int oc = 0; oc < C2_OUT; oc++) {
                float acc = b2[oc];
                for (int kk = 0; kk < C2_K; kk++) {
                    int ti = t + kk - C2_PAD;
                    if (ti >= 0 && ti < D) {
                        for (int ic = 0; ic < C1_OUT; ic++) {
                            acc += buf1[ti * C1_OUT + ic] * W2[oc * (C1_OUT*C2_K) + kk * C1_OUT + ic];
                        }
                    }
                }
                buf2[t * C2_OUT + oc] = acc > 0 ? acc : 0; // ReLU
            }
        }

        // Global Average Pool
        for (int oc = 0; oc < C2_OUT; oc++) {
            float sum = 0;
            for (int t = 0; t < D; t++) sum += buf2[t * C2_OUT + oc];
            gap[oc] = sum / D;
        }

        // Linear
        for (int c = 0; c < CLASSES; c++) {
            float acc = b3[c];
            for (int oc = 0; oc < C2_OUT; oc++) acc += gap[oc] * W3[c * C2_OUT + oc];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < CLASSES; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```