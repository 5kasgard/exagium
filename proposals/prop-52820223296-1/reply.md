```hypothesis
Family: label-tcn1d (1D temporal CNN with per-position z-scoring).  
Why: Anomalies are local (spike) or global (shift, freq) in a 64-step quantized sinusoid. A small 1D convolution (kernel=5, 8 filters) after per-position normalization captures translation-invariant spike shapes and frequency shifts, while global average pooling summarizes the whole window. This adds only ~200 float parameters over label-linear, so CPU cost stays low.  
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are not localizable by short convolutions or the linear sufficient statistics are already optimal.
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H, KERNEL = 8, 5          # conv filters, kernel size
PAD = KERNEL // 2
MAGIC = 0x54434E31        # 'TCN1'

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
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # model parameters
    W_conv = (rng.uniform(-1, 1, (H, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_lin  = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                    # (B, d)
            yy = y[idx]

            # forward: pad -> conv -> ReLU -> global avg pool -> linear
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')          # (B, d+2*pad)
            win = sliding_window_view(x_pad, KERNEL, axis=1)                # (B, d, KERNEL)
            conv = win @ W_conv.T + b_conv                                  # (B, d, H)
            h = np.maximum(conv, 0)
            pool = h.mean(axis=1)                                           # (B, H)
            logits = pool @ W_lin + b_lin                                   # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)                        # (B, C)

            # backprop
            grad_W_lin = pool.T @ g + L2 * W_lin
            grad_b_lin = g.sum(axis=0)
            g_pool = g @ W_lin.T                                            # (B, H)
            g_h = g_pool * (h > 0)                                          # (B, d, H)
            g_win = g_h @ W_conv                                            # (B, d, KERNEL)
            # accumulate conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            for k in range(KERNEL):
                grad_W_conv += g_h[:, :, k].T @ win[:, :, k]                # (H, KERNEL)
            grad_W_conv += L2 * W_conv
            grad_b_conv = g_h.sum(axis=(0,1))

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, H, C, kernel, mu[d], sd[d], W_conv[H*KERNEL], b_conv[H], W_lin[H*C], b_lin[C]
    out = struct.pack("<5i", MAGIC, d, H, C, KERNEL)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], KERNEL = hd[4];
    int PAD = KERNEL / 2;
    long expected = 20L + 4L * (2L * d + (long)H * KERNEL + H + (long)H * C + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (long)H * KERNEL;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * H * sizeof(float));
    float *pool = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding
        for (int t = 0; t < d; t++) {
            for (int h = 0; h < H; h++) {
                float sum = b_conv[h];
                for (int kk = 0; kk < KERNEL; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * W_conv[h * KERNEL + kk];
                }
                conv_out[t * H + h] = sum > 0 ? sum : 0;   // ReLU
            }
        }

        // global average pooling
        for (int h = 0; h < H; h++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[t * H + h];
            pool[h] = s / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = b_lin[c];
            for (int h = 0; h < H; h++) s += pool[h] * W_lin[h * C + c];
            logits[c] = s;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```