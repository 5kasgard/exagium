```hypothesis
A tiny CNN (3x3 conv, 16 filters, ReLU, global average pooling, linear) exploits the 2D spatial structure of 8x8 digits. With per-pixel z-score normalization stored in weights, it should reach >0.98 dev accuracy at <10k Ir/item, beating label-gbdt (0.9791, 41k). Failure: <0.975 accuracy or >20k Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
CONV_K, CONV_C, FC_H = 3, 16, 10
IN_H, IN_W, IN_C = 8, 8, 1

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
    n, d = X.shape
    assert d == 64 and card["classes"] == 10

    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)

    # Per-pixel normalization (store for inference)
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mu) / sd

    # Reshape to NHWC
    Xnhwc = Xn.reshape(n, IN_H, IN_W, IN_C)

    # He init for conv
    fan_in = CONV_K * CONV_K * IN_C
    Wc = rng.normal(0, math.sqrt(2.0 / fan_in), (CONV_C, IN_C, CONV_K, CONV_K)).astype(np.float32)
    bc = np.zeros(CONV_C, np.float32)
    # Xavier init for FC
    Wf = rng.normal(0, math.sqrt(2.0 / CONV_C), (CONV_C, FC_H)).astype(np.float32)
    bf = np.zeros(FC_H, np.float32)

    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    OH = IN_H - CONV_K + 1  # 6
    OW = IN_W - CONV_K + 1  # 6

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xnhwc[idx]          # (b, 8, 8, 1)
            yy = y[idx]             # (b,)
            b = x.shape[0]

            # Forward: conv
            # im2col: (b, 6, 6, 1, 3, 3) -> (b*36, 9)
            cols = np.lib.stride_tricks.sliding_window_view(x, (CONV_K, CONV_K), axis=(1,2))
            cols = cols.reshape(b, OH, OW, -1)  # (b, 6, 6, 9)
            cols = cols.transpose(0, 1, 2, 3).reshape(-1, 9)  # (b*36, 9)
            Wc_flat = Wc.reshape(CONV_C, -1)   # (16, 9)
            conv_out = cols @ Wc_flat.T + bc    # (b*36, 16)
            conv_out = conv_out.reshape(b, OH, OW, CONV_C)
            # ReLU
            relu_out = np.maximum(conv_out, 0)
            # Global average pooling
            gap = relu_out.mean(axis=(1, 2))    # (b, 16)
            # FC
            logits = gap @ Wf + bf                # (b, 10)

            # Softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b

            # Backprop FC
            grad_Wf = gap.T @ grad_logits + L2 * Wf
            grad_bf = grad_logits.sum(axis=0)
            grad_gap = grad_logits @ Wf.T        # (b, 16)

            # Backprop GAP
            grad_relu = grad_gap[:, None, None, :] / (OH * OW)  # (b, 1, 1, 16) broadcast to (b, 6, 6, 16)

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_conv_flat = grad_conv.reshape(-1, CONV_C)      # (b*36, 16)
            grad_Wc_flat = cols.T @ grad_conv_flat + L2 * Wc_flat
            grad_Wc = grad_Wc_flat.reshape(Wc.shape)
            grad_bc = grad_conv_flat.sum(axis=0)

            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, dims, mu[64], sd[64], Wc[16,1,3,3], bc[16], Wf[16,10], bf[10]
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<8i", magic, IN_H, IN_W, IN_C, CONV_K, CONV_C, OH, FC_H)
    out = hdr
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 32 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int IN_H = hd[1], IN_W = hd[2], IN_C = hd[3];
    int CONV_K = hd[4], CONV_C = hd[5], OH = hd[6], FC_H = hd[7];
    int IN_D = IN_H * IN_W * IN_C;
    if (IN_D != 64 || FC_H != 10 || IN_C != 1 || CONV_K != 3) { fprintf(stderr, "bad dims\n"); return 3; }
    int OW = OH;
    long expected = 32 + 4L*(64 + 64 + CONV_C*IN_C*CONV_K*CONV_K + CONV_C + CONV_C*FC_H + FC_H);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 8);
    const float *mu = p; p += 64;
    const float *sd = p; p += 64;
    const float *Wc = p; p += CONV_C * IN_C * CONV_K * CONV_K;
    const float *bc = p; p += CONV_C;
    const float *Wf = p; p += CONV_C * FC_H;
    const float *bf = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_img = malloc(IN_H * IN_W * sizeof(float));
    float *conv_out = malloc(OH * OW * CONV_C * sizeof(float));
    float *gap = malloc(CONV_C * sizeof(float));
    float *logits = malloc(FC_H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != IN_D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, IN_D); return 3; }

        // Normalize and reshape to (H, W)
        for (int idx = 0; idx < IN_D; idx++) {
            in_img[idx] = (xi[idx] - mu[idx]) / sd[idx];
        }

        // Conv: (H, W) -> (OH, OW, CONV_C), valid padding, stride 1
        for (int c = 0; c < CONV_C; c++) {
            const float *wc = Wc + c * CONV_K * CONV_K;
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++) {
                    float sum = bc[c];
                    for (int ky = 0; ky < CONV_K; ky++) {
                        for (int kx = 0; kx < CONV_K; kx++) {
                            int iy = oy + ky;
                            int ix = ox + kx;
                            float v = in_img[iy * IN_W + ix];
                            sum += v * wc[ky * CONV_K + kx];
                        }
                    }
                    conv_out[(oy * OW + ox) * CONV_C + c] = sum > 0 ? sum : 0; // ReLU fused
                }
            }
        }

        // Global average pooling
        for (int c = 0; c < CONV_C; c++) {
            float sum = 0;
            for (int oy = 0; oy < OH; oy++) {
                for (int ox = 0; ox < OW; ox++) {
                    sum += conv_out[(oy * OW + ox) * CONV_C + c];
                }
            }
            gap[c] = sum / (OH * OW);
        }

        // FC
        for (int c = 0; c < FC_H; c++) {
            float sum = bf[c];
            for (int u = 0; u < CONV_C; u++) {
                sum += gap[u] * Wf[u * FC_H + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < FC_H; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```