```hypothesis
Family: label-cnn (small 1-conv-layer CNN). The 8x8 digit images have local spatial structure that a 3x3 convolution can exploit better than per-pixel linear models. With 16 filters, global average pooling, and a linear head, the model has ~330 parameters — tiny enough for fast C inference. It should beat label-linear (0.9613) on dev; if it does not reach ~0.97, the spatial inductive bias is not helping here.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed architecture
FILTERS = 16
KERNEL = 3
PADDING = 1
STRIDE = 1
CLASSES = 10
SEED = 1
LR = 0.01
MOMENTUM = 0.9
BATCH = 64
EPOCHS = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Normalize to [0,1] float32, shape (N, 1, 8, 8)
    X = (X.astype(np.float32) / 16.0).reshape(n, 1, 8, 8)

    rng = np.random.default_rng(SEED)
    # Conv weights: (filters, in_ch, kh, kw)
    Wc = rng.standard_normal((FILTERS, 1, KERNEL, KERNEL), dtype=np.float32) * math.sqrt(2.0 / (KERNEL * KERNEL))
    bc = np.zeros(FILTERS, dtype=np.float32)
    # Linear weights: (classes, filters)
    Wl = rng.standard_normal((CLASSES, FILTERS), dtype=np.float32) * math.sqrt(2.0 / FILTERS)
    bl = np.zeros(CLASSES, dtype=np.float32)

    # Momentum buffers
    vWc, vbc, vWl, vbl = np.zeros_like(Wc), np.zeros_like(bc), np.zeros_like(Wl), np.zeros_like(bl)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            t = y[idx]
            m = x.shape[0]

            # Forward conv
            # Output size: 8x8 (padding=1, stride=1)
            out_h = 8
            out_w = 8
            conv_out = np.zeros((m, FILTERS, out_h, out_w), dtype=np.float32)
            for f in range(FILTERS):
                for c in range(1):
                    w = Wc[f, c]
                    b = bc[f]
                    # naive convolution
                    for i in range(out_h):
                        for j in range(out_w):
                            h_start = i - PADDING
                            w_start = j - PADDING
                            patch = x[:, c, max(0,h_start):min(8,h_start+KERNEL), max(0,w_start):min(8,w_start+KERNEL)]
                            kh = patch.shape[2]
                            kw = patch.shape[3]
                            w_patch = w[0, (KERNEL-kh):, (KERNEL-kw):] if kh < KERNEL or kw < KERNEL else w[0]
                            conv_out[:, f, i, j] += np.sum(patch * w_patch, axis=(1,2,3))
                conv_out[:, f] += b

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Global average pooling
            gap = relu_out.mean(axis=(2,3))  # (m, FILTERS)

            # Linear
            logits = gap @ Wl.T + bl  # (m, CLASSES)

            # Softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(m), t] -= 1.0
            probs /= m

            # Backward linear
            dWl = probs.T @ gap
            dbl = probs.sum(axis=0)
            dgap = probs @ Wl

            # Backward ReLU
            drelu = dgap[:, :, None, None] * (relu_out > 0)

            # Backward conv (naive)
            dWc = np.zeros_like(Wc)
            dbc = np.zeros_like(bc)
            for f in range(FILTERS):
                dbc[f] = drelu[:, f].sum()
                for c in range(1):
                    grad = np.zeros((KERNEL, KERNEL), dtype=np.float32)
                    for i in range(out_h):
                        for j in range(out_w):
                            h_start = i - PADDING
                            w_start = j - PADDING
                            patch = x[:, c, max(0,h_start):min(8,h_start+KERNEL), max(0,w_start):min(8,w_start+KERNEL)]
                            kh = patch.shape[2]
                            kw = patch.shape[3]
                            if kh == KERNEL and kw == KERNEL:
                                grad += (patch * drelu[:, f, i:i+1, j:j+1]).sum(axis=0)[0]
                            else:
                                # handle padding
                                ph = KERNEL - kh
                                pw = KERNEL - kw
                                padded_drelu = drelu[:, f, i:i+1, j:j+1]
                                # accumulate only valid part
                                grad[ph:, pw:] += (patch * padded_drelu).sum(axis=0)[0]
                    dWc[f, c] = grad

            # SGD with momentum
            for param, grad, vel in [(Wc, dWc, vWc), (bc, dbc, vbc), (Wl, dWl, vWl), (bl, dbl, vbl)]:
                vel *= MOMENTUM
                vel += grad
                param -= LR * vel

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, FILTERS, KERNEL, 1, CLASSES)
    body = Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() + Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int FILTERS = hd[1], KERNEL = hd[2], IN_CH = hd[3], CLASSES = hd[4];
    if (FILTERS != 16 || KERNEL != 3 || IN_CH != 1 || CLASSES != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const float *p = (const float *)(hd + 5);
    const float *Wc = p; p += FILTERS * IN_CH * KERNEL * KERNEL;
    const float *bc = p; p += FILTERS;
    const float *Wl = p; p += CLASSES * FILTERS;
    const float *bl = p; p += CLASSES;
    size_t expected = 20 + 4*(FILTERS*IN_CH*KERNEL*KERNEL + FILTERS + CLASSES*FILTERS + CLASSES);
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float conv_out[16][8][8];
    float relu_out[16][8][8];
    float gap[16];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1] float
        float in[1][8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[0][r][c] = xi[r*8 + c] / 16.0f;

        // Convolution + bias
        for (int f = 0; f < FILTERS; f++) {
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = bc[f];
                    for (int kr = 0; kr < KERNEL; kr++) {
                        int ir = r + kr - 1; // padding=1
                        if (ir < 0 || ir >= 8) continue;
                        for (int kc = 0; kc < KERNEL; kc++) {
                            int ic = c + kc - 1;
                            if (ic < 0 || ic >= 8) continue;
                            sum += in[0][ir][ic] * Wc[f*9 + kr*3 + kc];
                        }
                    }
                    conv_out[f][r][c] = sum;
                }
            }
        }

        // ReLU and global average pooling
        for (int f = 0; f < FILTERS; f++) {
            float s = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++) {
                    float v = conv_out[f][r][c];
                    relu_out[f][r][c] = v > 0.0f ? v : 0.0f;
                    s += relu_out[f][r][c];
                }
            gap[f] = s / 64.0f;
        }

        // Linear layer
        for (int cl = 0; cl < CLASSES; cl++) {
            float sum = bl[cl];
            for (int f = 0; f < FILTERS; f++)
                sum += gap[f] * Wl[cl*FILTERS + f];
            logits[cl] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < CLASSES; cl++)
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```