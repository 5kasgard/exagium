```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies (spikes, level shifts, frequency changes) are local in time; a small convolutional layer with weight sharing across the 64-sample window can detect them with far fewer parameters than per-position linear models. Global max pooling aggregates the most salient local response. If dev accuracy does not beat label-linear, the anomalies are not locally distinguishable or the model capacity is too low.
```
```python
"""label-conv1d: 1D convolution (4 filters, kernel 5) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434F4E31), d, nf, ks, C
  mean[d], std[d] (float32)
  conv_w[nf][ks], conv_b[nf] (float32)
  lin_w[nf][C], lin_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

NF, KS, SEED = 4, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, ks):  # x: (n, d) -> (n, d-ks+1, ks)
    n, d = x.shape
    out = np.lib.stride_tricks.sliding_window_view(x, ks, axis=1)
    return out  # (n, d-ks+1, ks)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # parameters
    # conv: (nf, ks)
    Wc = (rng.uniform(-1, 1, (NF, KS)) * math.sqrt(6.0 / KS)).astype(np.float32)
    bc = np.zeros(NF, np.float32)
    # linear: (nf, C)
    Wl = (rng.uniform(-1, 1, (NF, C)) * math.sqrt(6.0 / NF)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # forward
            col = im2col(x, KS)                 # (b, L, ks)  L = d-KS+1
            conv = col @ Wc.T + bc              # (b, L, NF)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)             # (b, NF)
            scores = pool @ Wl + bl             # (b, C)

            # softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp = np.exp(scores)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            g = probs / b                       # (b, C)

            # backprop linear
            gWl = pool.T @ g + L2 * Wl
            gbl = g.sum(axis=0)
            gpool = g @ Wl.T                    # (b, NF)

            # backprop pool (max)
            grelu = np.zeros_like(relu)
            # argmax over time for each filter
            max_idx = relu.argmax(axis=1)       # (b, NF)
            for i in range(b):
                for f in range(NF):
                    grelu[i, max_idx[i, f], f] = gpool[i, f]

            # backprop ReLU
            gconv = grelu * (conv > 0)

            # backprop conv
            gWc = np.einsum('blf,blk->fk', gconv, col) + L2 * Wc
            gbc = gconv.sum(axis=(0, 1))
            # gcol not needed further

            grads = [gWc, gbc, gWl, gbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    Wc, bc, Wl, bl = params
    magic = 0x434F4E31  # 'CON1'
    out = struct.pack("<5i", magic, d, NF, KS, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 4 || KS != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + NF * KS + NF + NF * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + NF * KS;
    const float *Wl = bc + NF;
    const float *bl = Wl + NF * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *col = malloc((d - KS + 1) * KS * sizeof(float));
    float *conv = malloc((d - KS + 1) * NF * sizeof(float));
    float *pool = malloc(NF * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // im2col
        int L = d - KS + 1;
        for (int t = 0; t < L; t++) {
            for (int kk = 0; kk < KS; kk++) col[t * KS + kk] = xn[t + kk];
        }

        // conv + bias
        for (int f = 0; f < NF; f++) {
            for (int t = 0; t < L; t++) {
                float sum = bc[f];
                for (int kk = 0; kk < KS; kk++) sum += col[t * KS + kk] * Wc[f * KS + kk];
                conv[t * NF + f] = sum;
            }
        }

        // ReLU + global max pool
        for (int f = 0; f < NF; f++) {
            float mx = -1e30f;
            for (int t = 0; t < L; t++) {
                float v = conv[t * NF + f];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < NF; f++) sum += pool[f] * Wl[f * C + c];
            scores[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```