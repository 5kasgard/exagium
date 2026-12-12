```hypothesis
Family: label-cnn1 (tiny 1-conv-layer CNN with global average pooling).
Why: The 8x8 digit images have strong local spatial structure that linear models ignore.
A 5-filter 3x3 conv + ReLU + GAP + linear layer has only ~110 weights, trains in seconds,
and exploits translation invariance. It should beat label-linear (0.9613) while keeping
inference cost very low (~2k ops/item). If dev accuracy ≤ 0.96, the hypothesis fails.
```

```python
"""label-cnn1: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Architecture: input 1x8x8 -> conv 5x3x3 stride1 -> ReLU -> GAP (6x6->1) -> linear 5->10.
Exports: magic, d, C, nf, fs, mean[64], std[64], conv_W[nf*fs*fs], conv_b[nf], lin_W[C*nf], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 100
NF, FS = 5, 3  # 5 filters, 3x3
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def im2col(x, fs):
    # x: (N,1,8,8) -> (N, fs*fs, 6,6) but we want (N*36, fs*fs)
    N = x.shape[0]
    col = np.zeros((N, 6*6, fs*fs), dtype=np.float32)
    for i in range(6):
        for j in range(6):
            patch = x[:, 0, i:i+fs, j:j+fs].reshape(N, -1)
            col[:, i*6+j, :] = patch
    return col.reshape(-1, fs*fs)  # (N*36, fs*fs)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # per-pixel normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = ((X_bytes - mean) / std).astype(np.float32).reshape(N, 1, 8, 8)

    # init weights
    fan_in = FS * FS
    conv_W = (rng.uniform(-1, 1, (NF, fan_in)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NF, np.float32)
    lin_W = (rng.uniform(-1, 1, (C, NF)) * math.sqrt(6.0 / NF)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x, yy = X[idx], y[idx]
            bsz = len(yy)

            # forward
            col = im2col(x, FS)                       # (bsz*36, 9)
            conv_out = col @ conv_W.T + conv_b          # (bsz*36, NF)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.reshape(bsz, 36, NF).mean(axis=1)  # (bsz, NF)
            logits = pool_out @ lin_W.T + lin_b         # (bsz, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)

            # backward linear
            grad_lin_W = grad_logits.T @ pool_out + L2 * lin_W
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_W

            # backward pool (average)
            grad_relu = np.repeat(grad_pool[:, None, :], 36, axis=1).reshape(-1, NF) / 36.0

            # backward ReLU
            grad_relu *= (conv_out > 0).astype(np.float32)

            # backward conv
            grad_conv_W = grad_relu.T @ col + L2 * conv_W
            grad_conv_b = grad_relu.sum(axis=0)

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, C, NF, FS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_W.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8). Output record: 1 byte class index. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], NF = hd[3], FS = hd[4];
    if (d != 64 || C != 10 || NF != 5 || FS != 3) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20 + 64*2*4 + NF*FS*FS*4 + NF*4 + C*NF*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *ptr = (float*)(wb + 20);
    float *mean = ptr; ptr += 64;
    float *std  = ptr; ptr += 64;
    float *conv_W = ptr; ptr += NF*FS*FS;
    float *conv_b = ptr; ptr += NF;
    float *lin_W = ptr; ptr += C*NF;
    float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], conv_out[5][6][6], pool_out[5], scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int p = 0; p < 64; p++) in_f[p] = (xi[p] - mean[p]) / std[p];

        // conv + ReLU
        for (int f = 0; f < NF; f++) {
            for (int y = 0; y < 6; y++) {
                for (int x_ = 0; x_ < 6; x_++) {
                    float sum = conv_b[f];
                    for (int dy = 0; dy < FS; dy++) {
                        for (int dx = 0; dx < FS; dx++) {
                            int idx = (y+dy)*8 + (x_+dx);
                            int w_idx = f*FS*FS + dy*FS + dx;
                            sum += in_f[idx] * conv_W[w_idx];
                        }
                    }
                    conv_out[f][y][x_] = sum > 0 ? sum : 0;
                }
            }
        }

        // global average pooling
        for (int f = 0; f < NF; f++) {
            float sum = 0;
            for (int y = 0; y < 6; y++)
                for (int x_ = 0; x_ < 6; x_++)
                    sum += conv_out[f][y][x_];
            pool_out[f] = sum / 36.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < NF; f++)
                sum += pool_out[f] * lin_W[c*NF + f];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```