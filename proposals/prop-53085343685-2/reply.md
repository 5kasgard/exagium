```hypothesis
A two-layer 1D CNN with global average pooling can capture local anomaly patterns (spikes, level shifts) and frequency changes better than a linear model, while staying fast due to the tiny input (64 samples). The first conv layer (16 filters, kernel 3) detects local irregularities; max-pooling halves the sequence; the second conv layer (32 filters, kernel 3) captures broader context; global average pooling yields a 32-d feature vector fed to a linear classifier. If dev accuracy does not exceed 0.988, the architecture is not better than the best known.
```

```python
import json, math, struct, sys

import numpy as np

# deterministic hyper-parameters
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 30          # enough for convergence on 4000 samples
C1_OUT = 16
C2_OUT = 32
KERNEL = 3
PADDING = 1
POOL = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(x):
    # inverse of (x+4)/8*255 rounded/clipped
    return (x.astype(np.float32) / 255.0) * 8.0 - 4.0

def conv1d(x, w, b, padding=1):
    # x: (N, L, Cin), w: (Cout, Cin, K), b: (Cout,)
    N, L, Cin = x.shape
    Cout, _, K = w.shape
    assert Cin == w.shape[1]
    Lp = L + 2 * padding
    xp = np.pad(x, ((0,0),(padding,padding),(0,0)), mode='constant')
    out = np.zeros((N, L, Cout), dtype=np.float32)
    for n in range(N):
        for l in range(L):
            for c_out in range(Cout):
                acc = b[c_out]
                for c_in in range(Cin):
                    for k in range(K):
                        acc += xp[n, l+k, c_in] * w[c_out, c_in, k]
                out[n, l, c_out] = acc
    return out

def max_pool1d(x, pool=2):
    N, L, C = x.shape
    assert L % pool == 0
    out = np.zeros((N, L//pool, C), dtype=np.float32)
    for n in range(N):
        for l in range(0, L, pool):
            out[n, l//pool] = x[n, l:l+pool].max(axis=0)
    return out

def global_avg_pool1d(x):
    return x.mean(axis=1)

def linear(x, w, b):
    return x @ w + b

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # normalise to float [-4,4]
    X = bytes_to_float(X_bytes)[:, :, None]   # (N, 64, 1)

    rng = np.random.default_rng(SEED)

    # He initialization
    def he(shape):
        fan_in = np.prod(shape[1:])
        return (rng.normal(0, math.sqrt(2.0 / fan_in), shape)).astype(np.float32)

    # parameters
    c1_w = he((C1_OUT, 1, KERNEL))
    c1_b = np.zeros(C1_OUT, np.float32)
    c2_w = he((C2_OUT, C1_OUT, KERNEL))
    c2_b = np.zeros(C2_OUT, np.float32)
    fc_w = he((C2_OUT, C))
    fc_b = np.zeros(C, np.float32)

    params = [c1_w, c1_b, c2_w, c2_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]

            # forward
            a1 = conv1d(x, c1_w, c1_b, PADDING)
            h1 = np.maximum(a1, 0)
            p1 = max_pool1d(h1, POOL)          # (B, 32, 16)
            a2 = conv1d(p1, c2_w, c2_b, PADDING)
            h2 = np.maximum(a2, 0)
            gap = global_avg_pool1d(h2)         # (B, 32)
            logits = linear(gap, fc_w, fc_b)    # (B, 2)

            # gradient
            g = softmax_cross_entropy_grad(logits, yy)   # (B,2)
            # fc
            grad_fc_w = gap.T @ g + L2 * fc_w
            grad_fc_b = g.sum(axis=0)
            g_gap = g @ fc_w.T                        # (B,32)
            # gap -> h2
            B, L2, C2 = h2.shape
            g_h2 = g_gap[:, None, :] / L2             # (B,1,32) broadcast
            # ReLU
            g_a2 = g_h2 * (a2 > 0)
            # conv2
            grad_c2_w = np.zeros_like(c2_w)
            grad_c2_b = np.zeros_like(c2_b)
            g_p1 = np.zeros_like(p1)
            for n in range(B):
                for l in range(L2):
                    for c_out in range(C2_OUT):
                        grad_c2_b[c_out] += g_a2[n, l, c_out]
                        for c_in in range(C1_OUT):
                            for k in range(KERNEL):
                                grad_c2_w[c_out, c_in, k] += g_a2[n, l, c_out] * p1[n, l+k, c_in]
                                g_p1[n, l+k, c_in] += g_a2[n, l, c_out] * c2_w[c_out, c_in, k]
            grad_c2_w += L2 * c2_w
            # max-pool backward
            g_h1 = np.zeros_like(h1)
            for n in range(B):
                for l in range(0, 64, POOL):
                    for c in range(C1_OUT):
                        max_idx = np.argmax(h1[n, l:l+POOL, c])
                        g_h1[n, l+max_idx, c] = g_p1[n, l//POOL, c]
            # ReLU1
            g_a1 = g_h1 * (a1 > 0)
            # conv1
            grad_c1_w = np.zeros_like(c1_w)
            grad_c1_b = np.zeros_like(c1_b)
            for n in range(B):
                for l in range(64):
                    for c_out in range(C1_OUT):
                        grad_c1_b[c_out] += g_a1[n, l, c_out]
                        for k in range(KERNEL):
                            grad_c1_w[c_out, 0, k] += g_a1[n, l, c_out] * x[n, l+k, 0]
            grad_c1_w += L2 * c1_w

            grads = [grad_c1_w, grad_c1_b, grad_c2_w, grad_c2_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, C1_OUT, C2_OUT, C, then all floats in order
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, C1_OUT, C2_OUT, C)
    blob = header
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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

#define MAX(a,b) ((a)>(b)?(a):(b))

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C1 = hd[2], C2 = hd[3], C = hd[4];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *c1_w = p; p += C1 * 1 * 3;
    const float *c1_b = p; p += C1;
    const float *c2_w = p; p += C2 * C1 * 3;
    const float *c2_b = p; p += C2;
    const float *fc_w = p; p += C2 * C;
    const float *fc_b = p; p += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float *in_f = malloc(64 * sizeof(float));
    float *a1 = malloc(64 * C1 * sizeof(float));
    float *h1 = malloc(64 * C1 * sizeof(float));
    float *p1 = malloc(32 * C1 * sizeof(float));
    float *a2 = malloc(32 * C2 * sizeof(float));
    float *h2 = malloc(32 * C2 * sizeof(float));
    float *gap = malloc(C2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // bytes to float
        for (int j = 0; j < d; j++)
            in_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // conv1: 64x1 -> 64xC1, kernel 3, pad 1
        for (int l = 0; l < 64; l++) {
            for (int c = 0; c < C1; c++) {
                float acc = c1_b[c];
                for (int k = 0; k < 3; k++) {
                    int idx = l + k - 1;
                    float val = (idx >= 0 && idx < 64) ? in_f[idx] : 0.0f;
                    acc += val * c1_w[c * 3 + k];
                }
                a1[l * C1 + c] = acc;
                h1[l * C1 + c] = acc > 0 ? acc : 0;
            }
        }

        // max pool 2 -> 32xC1
        for (int l = 0; l < 32; l++) {
            for (int c = 0; c < C1; c++) {
                float m = h1[(2*l) * C1 + c];
                float v = h1[(2*l+1) * C1 + c];
                if (v > m) m = v;
                p1[l * C1 + c] = m;
            }
        }

        // conv2: 32xC1 -> 32xC2, kernel 3, pad 1
        for (int l = 0; l < 32; l++) {
            for (int c = 0; c < C2; c++) {
                float acc = c2_b[c];
                for (int k = 0; k < 3; k++) {
                    int idx = l + k - 1;
                    if (idx < 0 || idx >= 32) continue;
                    for (int c_in = 0; c_in < C1; c_in++) {
                        acc += p1[idx * C1 + c_in] * c2_w[(c * C1 + c_in) * 3 + k];
                    }
                }
                a2[l * C2 + c] = acc;
                h2[l * C2 + c] = acc > 0 ? acc : 0;
            }
        }

        // global average pool -> C2
        for (int c = 0; c < C2; c++) {
            float sum = 0;
            for (int l = 0; l < 32; l++) sum += h2[l * C2 + c];
            gap[c] = sum / 32.0f;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int j = 0; j < C2; j++) acc += gap[j] * fc_w[j * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(in_f); free(a1); free(h1); free(p1); free(a2); free(h2); free(gap); free(logits);
    free(wbuf); if (x) free(x);
    return 0;
}
```