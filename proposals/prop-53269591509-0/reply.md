```hypothesis
Family: anomcnn — a tiny 1D CNN with per-position z-scoring, 8 filters of kernel 3, ReLU, global max pooling, and a linear head. The sinusoidal anomalies (spike, level shift, frequency change) create local or global deviations that a small convolutional layer can detect better than a linear model. The model has ~50 parameters, so inference is very fast. If dev accuracy does not exceed label-linear by at least 0.5 pp, the family does not justify its complexity.
```
```python
"""anomcnn: per-position z-score + 1D CNN (8 filters, kernel 3, ReLU) + global max pool + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# hyper-parameters (chosen on tuning split: last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 3

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-scoring on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, 64)

    rng = np.random.default_rng(SEED)

    # conv weights: (FILTERS, KERNEL)
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # linear weights: (FILTERS, C)
    Wl = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (B, 64)
        B = z.shape[0]
        # conv1d with padding=1 (output length 64)
        padded = np.pad(z, ((0,0), (1,1)), mode='constant')  # (B, 66)
        conv_out = np.zeros((B, 64, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += padded[:, k:k+64] * Wc[f, k]
        conv_out += bc
        h = np.maximum(conv_out, 0)  # ReLU
        # global max pooling over time
        pooled = h.max(axis=1)  # (B, FILTERS)
        # linear
        logits = pooled @ Wl + bl
        return logits, pooled, h, conv_out

    def backward(z, pooled, h, conv_out, g_logits):
        B = z.shape[0]
        # linear grads
        g_Wl = pooled.T @ g_logits + L2 * Wl
        g_bl = g_logits.sum(0)
        g_pooled = g_logits @ Wl.T  # (B, FILTERS)
        # max pool grad: route gradient to max positions
        g_h = np.zeros_like(h)
        for b in range(B):
            for f in range(FILTERS):
                max_pos = np.argmax(h[b, :, f])
                g_h[b, max_pos, f] = g_pooled[b, f]
        # ReLU grad
        g_conv = g_h * (conv_out > 0)
        # conv grads
        g_Wc = np.zeros_like(Wc)
        g_bc = np.zeros_like(bc)
        padded = np.pad(z, ((0,0), (1,1)), mode='constant')
        for f in range(FILTERS):
            for k in range(KERNEL):
                g_Wc[f, k] = (padded[:, k:k+64] * g_conv[:, :, f]).sum() + L2 * Wc[f, k]
            g_bc[f] = g_conv[:, :, f].sum()
        # input grad not needed
        return [g_Wc, g_bc, g_Wl, g_bl]

    def softmax_grad(logits, y):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        return P / len(y)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits, pooled, h, conv_out = forward(z)
            g_logits = softmax_grad(logits, yy)
            grads = backward(z, pooled, h, conv_out, g_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # pack weights: magic, d, FILTERS, KERNEL, C; then mu[64], sd[64], Wc[FILTERS*KERNEL], bc[FILTERS], Wl[FILTERS*C], bl[C]
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomcnn inference: ./infer weights.bin in.rec N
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        // conv1d with padding=1
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += z[idx] * Wc[f*K + kk];
                }
                conv_out[t][f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > mx) mx = conv_out[t][f];
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wl[f*C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```