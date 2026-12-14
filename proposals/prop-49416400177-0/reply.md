```hypothesis
Family: label-tinycnn. A tiny CNN (one 3x3 conv, 8 filters, ReLU, global average pooling, linear) exploits the 8x8 spatial structure of optdigits. It should beat label-linear (0.9613) because convolutions capture local stroke patterns that per-pixel linear models miss, while staying fast (≈10k Ir/item). Failure: dev accuracy ≤ 0.9613 or Ir/item > 20k.
```

```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input 8x8x1 (0..16 scaled to 0..1) -> Conv2d(8, 3x3, pad=1) -> ReLU -> GAP -> Linear(10).
Training: Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  int32 magic=0x434E4E31 ('1NNC'), d=64, C=10, F=8, K=3
  float32 conv_w[F][1][K][K] (row-major), conv_b[F]
  float32 fc_w[C][F], fc_b[C]
"""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3  # filters, kernel size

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
    n, d = X.shape
    assert d == 64
    # scale to [0,1] and reshape to NCHW
    X = (X.astype(np.float32) / 16.0).reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # He init for conv
    fan_in = 1 * K * K
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (F, 1, K, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # Linear init
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv_forward(x):
        # x: (N, 1, 8, 8) -> (N, F, 8, 8) with padding 1
        N = x.shape[0]
        out = np.zeros((N, F, 8, 8), np.float32)
        # naive convolution (small enough)
        for i in range(8):
            for j in range(8):
                # window indices with padding
                h_start, h_end = i - 1, i + 2
                w_start, w_end = j - 1, j + 2
                # valid window in input
                hs, he = max(h_start, 0), min(h_end, 8)
                ws, we = max(w_start, 0), min(w_end, 8)
                # corresponding kernel indices
                khs, khe = hs - h_start, he - h_start
                kws, kwe = ws - w_start, we - w_start
                patch = x[:, :, hs:he, ws:we]  # (N, 1, kh, kw)
                for f in range(F):
                    w = conv_w[f, 0, khs:khe, kws:kwe]  # (kh, kw)
                    out[:, f, i, j] = np.sum(patch * w, axis=(1,2,3))
        out += conv_b[None, :, None, None]
        return out

    def forward(x):
        h = conv_forward(x)
        h = np.maximum(h, 0)  # ReLU
        h = h.mean(axis=(2,3))  # GAP -> (N, F)
        logits = h @ fc_w.T + fc_b  # (N, C)
        return logits, h

    def softmax_grad(logits, y):
        N = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # (N, C)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, h = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)
            # fc grads
            g_fc_w = g_logits.T @ h + L2 * fc_w  # (C, F)
            g_fc_b = g_logits.sum(0)              # (C,)
            # backprop through GAP and ReLU
            g_h = g_logits @ fc_w                 # (B, F)
            # GAP: each h[:,f] = mean over 8x8 of relu_out[:,f,:,:]
            # so grad to relu_out is g_h[:,f] / 64 broadcasted
            g_relu = np.repeat(np.repeat(g_h[:, :, None, None] / 64.0, 8, axis=2), 8, axis=3)  # (B, F, 8, 8)
            # ReLU mask
            # we need the pre-relu conv output; recompute or store. Recompute for simplicity.
            conv_out = conv_forward(xb)
            g_conv = g_relu * (conv_out > 0)
            # conv grads
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = g_conv.sum(axis=(0,2,3))
            for f in range(F):
                for i in range(8):
                    for j in range(8):
                        hs, he = max(i-1,0), min(i+2,8)
                        ws, we = max(j-1,0), min(j+2,8)
                        khs, khe = hs - (i-1), he - (i-1)
                        kws, kwe = ws - (j-1), we - (j-1)
                        patch = xb[:, :, hs:he, ws:we]  # (B, 1, kh, kw)
                        g = g_conv[:, f, i, j]  # (B,)
                        g_conv_w[f, 0, khs:khe, kws:kwe] += np.sum(patch * g[:, None, None, None], axis=0)
            g_conv_w += L2 * conv_w

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434E4E31  # '1NNC'
    hdr = struct.pack("<5i", magic, d, C, F, K)
    out = hdr
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8, 0..16). Output record: 1 byte (class 0..9).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, C=10, F=8, K=3
 *   float conv_w[F][1][K][K], conv_b[F], fc_w[C][F], fc_b[C]
 */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 10 || F != 8 || K != 3) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L*(F*1*K*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F*1*K*K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += C*F;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * 8 * 8 * sizeof(float));
    float *gap = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // scale input to [0,1] in a small buffer
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r*8 + c] / 16.0f;

        // convolution with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f*9; // 3x3
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = conv_b[f];
                    for (int kr = 0; kr < 3; kr++) {
                        int ir = r + kr - 1;
                        if (ir < 0 || ir >= 8) continue;
                        for (int kc = 0; kc < 3; kc++) {
                            int ic = c + kc - 1;
                            if (ic < 0 || ic >= 8) continue;
                            sum += in[ir][ic] * w[kr*3 + kc];
                        }
                    }
                    conv_out[(f*8 + r)*8 + c] = sum > 0 ? sum : 0; // ReLU fused
                }
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            const float *ch = conv_out + f*64;
            for (int idx = 0; idx < 64; idx++) sum += ch[idx];
            gap[f] = sum / 64.0f;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += gap[f] * fc_w[c*F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```