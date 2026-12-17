```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head).
Why: anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows; a small CNN captures translation-invariant motifs better than a linear model on per-position one-hots.
Failure signal: dev accuracy ≤ label-linear or inference cost > 2× label-linear without accuracy gain.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,1) -> Conv1D(8 filters, kernel=5, padding=same) -> ReLU -> GlobalMaxPool -> Linear(2)
Exported weights: magic=0x434E4E31, d=64, C=2, F=8, K=5; float32 mean[64], std[64], conv_w[8,5], conv_b[8], fc_w[8,2], fc_b[2]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # filters, kernel size
PAD = K // 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b):          # x: (N, L, 1), w: (F, K), b: (F)
    N, L, _ = x.shape
    x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (N, L, K)
    return np.einsum('nlk,fk->nlf', windows, w) + b  # (N, L, F)

def conv1d_backward(dout, x, w):      # dout: (N, L, F), x: (N, L, 1)
    N, L, _ = x.shape
    x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    windows = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (N, L, K)
    dw = np.einsum('nlf,nlk->fk', dout, windows) / N
    db = dout.mean(axis=(0,1))
    # dx: (N, L, 1)
    dx_pad = np.zeros((N, L + 2*PAD, 1), dtype=np.float32)
    for f in range(w.shape[0]):
        dx_pad[:, PAD:PAD+L, 0] += np.einsum('nl,fk->nk', dout[:,:,f], w[f])
    return dx_pad[:, PAD:PAD+L, :], dw, db

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, d = X.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32); sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[..., None]   # (N, 64, 1)

    # init weights
    scale = math.sqrt(6.0 / K)
    conv_w = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / F)
    fc_w = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits); probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            # forward
            h = conv1d_forward(xb, conv_w, conv_b)       # (B, 64, F)
            h = np.maximum(h, 0)
            pooled = h.max(axis=1)                       # (B, F)
            logits = pooled @ fc_w + fc_b                # (B, C)
            # loss grad
            g = softmax_grad(logits, yb)                 # (B, C)
            # backprop
            g_fc_w = pooled.T @ g + L2 * fc_w
            g_fc_b = g.sum(axis=0)
            g_pooled = g @ fc_w.T                        # (B, F)
            # max-pool gradient: route to max positions
            g_h = np.zeros_like(h)
            max_pos = h.argmax(axis=1)                   # (B, F)
            for b in range(len(yb)):
                for f in range(F):
                    g_h[b, max_pos[b, f], f] = g_pooled[b, f]
            g_h[h <= 0] = 0                              # ReLU
            _, g_conv_w, g_conv_b = conv1d_backward(g_h, xb, conv_w)
            g_conv_w += L2 * conv_w
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L*d*2 + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F*K;
    const float *fc_w   = conv_b + F;
    const float *fc_b   = fc_w + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], h[64][8], pooled[8], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld len %u != %d\n", i, k, d); return 3; }
        /* normalize */
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];
        /* conv1d (valid on padded) -> ReLU */
        for (int f = 0; f < F; f++) conv_b[f];  // silence unused warning in some builds
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 2 + kk;           // PAD = 2
                    float xv = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    acc += xv * conv_w[f*K + kk];
                }
                h[t][f] = acc > 0.0f ? acc : 0.0f;
            }
        }
        /* global max pool */
        for (int f = 0; f < F; f++) {
            float mx = h[0][f];
            for (int t = 1; t < d; t++) if (h[t][f] > mx) mx = h[t][f];
            pooled[f] = mx;
        }
        /* linear head */
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[f*C + c];
            logits[c] = acc;
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```