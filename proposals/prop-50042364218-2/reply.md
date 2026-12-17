```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (kernel=3, 8 channels, ReLU, global average pooling, linear) with global input normalization.  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; weight-sharing convolutions detect them with far fewer parameters than a per-position linear model.  
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost >2× label-linear.
```

```python
"""label-conv1d: 1D conv (K=3, C=8) + GAP + linear for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

KERNEL = 3
CHANNELS = 8
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):            # x: (N, L) -> (N*L, k) with padding=1
    N, L = x.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (N, L, k)
    return cols.reshape(N*L, k)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]                     # 64
    rng = np.random.default_rng(SEED)

    # Global normalization
    Xf = X.astype(np.float64)
    gmean = Xf.mean()
    gstd = Xf.std() or 1.0
    Xn = (Xf - gmean) / gstd           # (N, d)

    # Parameters
    conv_w = (rng.standard_normal((CHANNELS, KERNEL)) * math.sqrt(2.0 / KERNEL)).astype(np.float32)
    conv_b = np.zeros(CHANNELS, np.float32)
    fc_w = (rng.standard_normal((C, CHANNELS)) * math.sqrt(2.0 / CHANNELS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)          # (B, d)
            yb = y[idx]

            # Forward
            col = im2col(xb, KERNEL)                 # (B*d, KERNEL)
            conv_out = col @ conv_w.T + conv_b       # (B*d, CHANNELS)
            relu_out = np.maximum(conv_out, 0)
            gap = relu_out.reshape(-1, d, CHANNELS).mean(axis=1)   # (B, CHANNELS)
            logits = gap @ fc_w.T + fc_b             # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)

            # Backprop
            grad_fc_w = grad_logits.T @ gap + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ fc_w
            grad_relu = np.repeat(grad_gap, d, axis=0) * (conv_out > 0)
            grad_conv_w = grad_relu.T @ col + L2 * conv_w
            grad_conv_b = grad_relu.sum(axis=0)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, KERNEL, CHANNELS, C, gmean, gstd, then arrays
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<6i2f", magic, d, KERNEL, 1, CHANNELS, C, float(gmean), float(gstd))
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 32) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], in_ch = hd[3], C_out = hd[4], C = hd[5];
    if (d != 64 || K != 3 || in_ch != 1 || C_out != 8 || C != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    float *pf = (float*)(hd + 6);
    float gmean = pf[0], gstd = pf[1];
    pf += 2;
    float *conv_w = pf; pf += C_out * K;
    float *conv_b = pf; pf += C_out;
    float *fc_w = pf; pf += C * C_out;
    float *fc_b = pf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float gap_sum[8];          // C_out
    float logits[2];           // C

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and convolve with padding=1
        for (int c = 0; c < C_out; c++) gap_sum[c] = 0.0f;
        for (int t = 0; t < d; t++) {
            // window indices t-1, t, t+1
            float win[3];
            for (int kk = 0; kk < 3; kk++) {
                int idx = t - 1 + kk;
                if (idx < 0 || idx >= d) win[kk] = 0.0f;
                else win[kk] = (xi[idx] - gmean) / gstd;
            }
            for (int c = 0; c < C_out; c++) {
                float acc = conv_b[c];
                for (int kk = 0; kk < 3; kk++) acc += win[kk] * conv_w[c*3 + kk];
                if (acc > 0) gap_sum[c] += acc;
            }
        }
        for (int c = 0; c < C_out; c++) gap_sum[c] /= d;

        // Linear layer
        for (int cl = 0; cl < C; cl++) {
            float acc = fc_b[cl];
            for (int c = 0; c < C_out; c++) acc += gap_sum[c] * fc_w[cl*C_out + c];
            logits[cl] = acc;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```