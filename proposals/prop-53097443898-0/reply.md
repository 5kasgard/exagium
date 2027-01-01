```hypothesis
Family: label-conv1d (1D convolution + global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in stationary 64-sample sinusoids. A small shared-weight 1D conv (kernel 5, 16 filters) captures these translation-invariantly, then global max pooling summarizes the most salient response. This adds only ~1k parameters over label-linear but models interactions.  
Failure signal: dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters
F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    # global normalisation (stationary signal)
    mu = X.mean(dtype=np.float64)
    sd = X.std(dtype=np.float64) or 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, 64)

    rng = np.random.default_rng(SEED)
    # conv weights: (F, K)
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # linear weights: (C, F)
    Wl = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    L = d - K + 1          # conv output length (60)

    def forward(Xb):
        # Xb: (B, 64)
        B = Xb.shape[0]
        # conv: (B, L, F)
        conv = np.zeros((B, L, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, :, f] += Xb[:, k:k+L] * Wc[f, k]
        conv += bc
        np.maximum(conv, 0, out=conv)                # ReLU
        # global max pool over L -> (B, F)
        pool = conv.max(axis=1)
        # linear
        logits = pool @ Wl.T + bl
        return logits, pool, conv

    def backward(Xb, pool, conv, logits, yb):
        B = Xb.shape[0]
        # softmax gradient
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(B), yb] -= 1.0
        P /= B
        # linear grads
        gWl = P.T @ pool + L2 * Wl
        gbl = P.sum(axis=0)
        # pool grad
        gpool = P @ Wl
        # max-pool unpooling: route gradient to max position
        gconv = np.zeros_like(conv)
        for b in range(B):
            for f in range(F):
                idx = conv[b, :, f].argmax()
                gconv[b, idx, f] = gpool[b, f]
        # ReLU mask
        gconv[conv == 0] = 0.0
        # conv grads
        gWc = np.zeros_like(Wc)
        gbc = gconv.sum(axis=(0,1))
        for f in range(F):
            for k in range(K):
                gWc[f, k] = (Xb[:, k:k+L] * gconv[:, :, f]).sum() + L2 * Wc[f, k]
        # (no need for input grad)
        return [gWc, gbc, gWl, gbl]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = Xn[idx], y[idx]
            logits, pool, conv = forward(Xb)
            grads = backward(Xb, pool, conv, logits, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

    # save weights
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5iff", magic, d, K, F, C, float(mu), float(sd))
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24);
    int K = (int32_t)(wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24);
    int F = (int32_t)(wb[12] | wb[13]<<8 | wb[14]<<16 | wb[15]<<24);
    int C = (int32_t)(wb[16] | wb[17]<<8 | wb[18]<<16 | wb[19]<<24);
    float mu = *(float*)(wb+20);
    float sd = *(float*)(wb+24);
    if (C != 2 || d != 64 || K != 5 || F != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t off = 28;
    const float *Wc = (const float*)(wb + off); off += F * K * 4;
    const float *bc = (const float*)(wb + off); off += F * 4;
    const float *Wl = (const float*)(wb + off); off += C * F * 4;
    const float *bl = (const float*)(wb + off);
    if (off + C*4 != (size_t)nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int L = d - K + 1;                    // 60
    float *conv = malloc(F * L * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalise and conv
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < L; t++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    float xv = (xi[t + kk] - mu) / sd;
                    acc += xv * Wc[f * K + kk];
                }
                if (acc < 0) acc = 0;                  // ReLU
                conv[f * L + t] = acc;
                if (acc > maxv) maxv = acc;
            }
            pool[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wl[c * F + f];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```