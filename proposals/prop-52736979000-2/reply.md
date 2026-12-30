```hypothesis
A tiny 1D CNN (4 filters, kernel=3, ReLU, global max-pool, linear) exploits local temporal structure: spikes produce sharp filter responses, frequency changes alter response patterns, level shifts are largely pooled out. With only ~200 parameters it should exceed label-linear accuracy (target >0.975) at <5000 instructions/item. If dev accuracy ≤0.970 the model is too weak for the anomaly types.
```
```python
import json, math, struct, sys
import numpy as np

# hyper-parameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
KERNEL = 3
FILTERS = 4   # number of conv filters (hidden units after pooling)
CLASSES = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score (store for inference)
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)          # (n, d)

    # weights
    # conv: (FILTERS, KERNEL)
    Wc = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    # linear: (FILTERS, CLASSES)
    Wl = (rng.uniform(-1, 1, (FILTERS, CLASSES)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    bl = np.zeros(CLASSES, np.float32)

    params = [Wc, bc, Wl, bl]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (B, d)
        B = z.shape[0]
        # conv1d valid -> (B, d-K+1, FILTERS)
        conv_out = np.zeros((B, d - KERNEL + 1, FILTERS), np.float32)
        for f in range(FILTERS):
            for k in range(KERNEL):
                conv_out[:, :, f] += z[:, k:k+d-KERNEL+1] * Wc[f, k]
            conv_out[:, :, f] += bc[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, FILTERS)
        pooled = conv_out.max(axis=1)
        # linear
        logits = pooled @ Wl + bl
        return logits, pooled, conv_out

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits, pooled, conv_out = forward(z)
            g = softmax_grad(logits, yy)                 # (B, C)
            # grad linear
            grad_Wl = pooled.T @ g + L2 * Wl
            grad_bl = g.sum(axis=0)
            # backprop through pool (max)
            grad_pooled = g @ Wl.T                       # (B, FILTERS)
            # route gradient to max positions
            grad_conv = np.zeros_like(conv_out)
            for b in range(len(idx)):
                for f in range(FILTERS):
                    t_max = conv_out[b, :, f].argmax()
                    grad_conv[b, t_max, f] = grad_pooled[b, f]
            # ReLU mask
            grad_conv[conv_out == 0] = 0
            # grad conv weights
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    grad_Wc[f, k] = (z[:, k:k+d-KERNEL+1] * grad_conv[:, :, f]).sum() + L2 * Wc[f, k]
                grad_bc[f] = grad_conv[:, :, f].sum()
            grads = [grad_Wc, grad_bc, grad_Wl, grad_bl]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # pack weights: magic, d, KERNEL, FILTERS, CLASSES, mean[d], std[d], Wc, bc, Wl, bl
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, CLASSES)
    out += mean.tobytes() + std.tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 4 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*d*2 + 4L*(F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std + d;                   // [F][K]
    const float *bc   = Wc + F*K;
    const float *Wl   = bc + F;                    // [F][C]
    const float *bl   = Wl + F*C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        // conv1d valid + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < T; t++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) acc += z[t+kk] * Wc[f*K + kk];
                conv[t*F + f] = acc > 0 ? acc : 0;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < T; t++) {
                float v = conv[t*F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * Wl[f*C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```