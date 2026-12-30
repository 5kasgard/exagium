```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network). A 1D convolution (8 filters, kernel 5) with ReLU and global average pooling captures local spike/level-shift patterns and frequency changes better than a linear model. The non-linear ReLU allows detection of asymmetric anomalies (spikes ±8σ). If dev accuracy does not exceed label-linear, the convolution adds no value for this task.
```
```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 100
F, K, C = 8, 5, 2          # filters, kernel, classes
D = 64                     # input length (from card)
PAD = K // 2               # 2
MAGIC = 0x54434E31         # 'TCN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Convert quantized bytes back to approximate float signal: (x+4)/8*255 -> x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0   # (N, D)

    # Pad and extract patches once: (N, D, K)
    X_pad = np.pad(X, ((0,0), (PAD, PAD)), mode='constant')
    patches = sliding_window_view(X_pad, window_shape=K, axis=1)   # (N, D, K)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            pat = patches[idx]          # (B, D, K)
            yy  = y[idx]                # (B,)

            # Forward
            # conv: (B, D, K) @ (K, F) -> (B, D, F)
            conv_out = np.einsum('bdk,kf->bdf', pat, conv_w) + conv_b   # (B, D, F)
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)                                    # (B, F)
            logits = pool @ fc_w + fc_b                                 # (B, C)

            # Softmax cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)              # (B, C)

            # Backward
            dfc_w = (pool.T @ dlogits).astype(np.float32) + L2 * fc_w
            dfc_b = dlogits.sum(axis=0).astype(np.float32)
            dpool = (dlogits @ fc_w.T).astype(np.float32)               # (B, F)

            # global average pool gradient
            drelu = (dpool[:, None, :] / D).astype(np.float32)          # (B, D, F)
            drelu[relu == 0] = 0.0

            # conv gradient
            dconv_w = np.einsum('bdk,bdf->kf', pat, drelu).astype(np.float32).T + L2 * conv_w  # (F, K)
            dconv_b = drelu.sum(axis=(0,1)).astype(np.float32)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, D, F, K, C; then conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C] as float32 LE
    out = struct.pack("<5i", MAGIC, D, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)F*K*4 + (long)F*4 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w   + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Convert bytes to float: (byte/255)*8 - 4
        float in[64];
        for (int j = 0; j < D; j++) in[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Convolution + ReLU + global average pooling
        for (int f = 0; f < F; f++) {
            float sum_pool = 0.0f;
            for (int p = 0; p < D; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 2;  // PAD=2
                    if (idx >= 0 && idx < D) acc += in[idx] * conv_w[(long)f * K + kk];
                }
                if (acc > 0.0f) sum_pool += acc;
            }
            pool[f] = sum_pool / D;
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[(long)f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```