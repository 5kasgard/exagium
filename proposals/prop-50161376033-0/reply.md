```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5) with global average pooling and a linear head.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a 1D CNN captures them with translation invariance while staying extremely small (~200 params) and fast (≈2.5k FLOPs/item).
Failure signal: Dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```
```python
"""label-cnn1d: 1D CNN (K=8, L=5) + global average pooling + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1')
  int32 d=64, K=8, L=5, C=2
  float32 mean[64], std[64]
  float32 W_conv[K*L], b_conv[K]
  float32 W_out[K*C], b_out[C]"""
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

K, L, PAD = 8, 5, 2          # filters, kernel, padding (L//2)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]; C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # per-column z-score
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64); sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, 64)

    # parameters (float32)
    W_conv = (rng.normal(0, math.sqrt(2.0/L), (K, L))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    W_out  = (rng.normal(0, math.sqrt(2.0/K), (K, C))).astype(np.float32)
    b_out  = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_out, b_out]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]                    # (B, 64)
            yy = y[idx]
            B = len(yy)

            # ---- forward ----
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, 64+2*PAD)
            win = sliding_window_view(x_pad, L, axis=1)             # (B, 64, L)
            conv = win @ W_conv.T + b_conv                          # (B, 64, K)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                                # (B, K)
            logits = pool @ W_out + b_out                           # (B, 2)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                                     # (B, 2)

            # ---- backward ----
            dW_out = pool.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dpool = dlogits @ W_out.T                               # (B, K)

            drelu = (dpool[:, None, :] / 64) * (conv > 0)           # (B, 64, K)
            # dW_conv: (K, L) = sum_{b,p} drelu[b,p,k] * win[b,p,l]
            dW_conv = drelu.reshape(-1, K).T @ win.reshape(-1, L) / B + L2 * W_conv
            db_conv = drelu.sum(axis=(0,1)) / B

            dwin = drelu @ W_conv                                   # (B, 64, L)
            # add gradients back to dx (account for overlap)
            dx_pad = np.zeros_like(x_pad)
            # sliding_window_view is a view, so we can use np.add.at on the padded array
            # but easier: use the same window view to accumulate
            # np.add.at doesn't work with views directly; we'll loop over L (small)
            for l in range(L):
                dx_pad[:, l:l+64] += dwin[:, :, l]
            dx = dx_pad[:, PAD:PAD+64]                              # (B, 64)
            # dx not used further (normalization params fixed)

            grads = [dW_conv, db_conv, dW_out, db_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- export ----
    out = struct.pack("<5i", 0x434E4E31, d, K, L, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int32_t *hd = (int32_t*)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || K != 8 || L != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + 4*(d*2 + K*L + K + K*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + K*L;
    const float *W_out  = b_conv + K;
    const float *b_out  = W_out + K*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xnorm[64];
    float conv[64][8];   // [pos][filter]
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld: %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with zero padding (PAD=2)
        for (int f = 0; f < K; f++) {
            for (int p = 0; p < d; p++) {
                float acc = b_conv[f];
                for (int l = 0; l < L; l++) {
                    int idx = p - 2 + l;
                    if (idx >= 0 && idx < d) acc += xnorm[idx] * W_conv[f*L + l];
                }
                conv[p][f] = acc > 0 ? acc : 0;   // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < K; f++) {
            float sum = 0;
            for (int p = 0; p < d; p++) sum += conv[p][f];
            pool[f] = sum / d;
        }

        // linear head
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < K; f++) sum += pool[f] * W_out[f*C + c];
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```