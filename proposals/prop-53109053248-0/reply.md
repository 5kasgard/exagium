```hypothesis
Family: label-conv1d — a tiny 1D convolution (8 filters, kernel 3, ReLU) + global average pooling + linear head.
Why: anomalies are local (spike, level shift, frequency change); a small conv net captures translation-invariant local patterns better than per-position linear weights, while staying extremely lightweight (≈50 params, <1k FLOPs/item).
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference cost ≥ 2× label-linear.
```

```python
"""label-conv1d: 1D conv (8 filters, k=3, ReLU) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic=0x434E5631 (CNV1), d=64, C=2, F=8, K=3
  float32 mean[d], std[d]
  float32 W_conv[F][K], b_conv[F]
  float32 W_lin[F][C], b_lin[C]"""
import json, math, struct, sys
import numpy as np

F, K = 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init conv weights
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # init linear weights
    Wl = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x):  # x: (B, d) -> (B, d, F)
        B = x.shape[0]
        # pad
        xp = np.pad(x, ((0, 0), (1, 1)), mode='constant')
        out = np.zeros((B, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                out[:, :, f] += xp[:, k:k + d] * Wc[f, k]
            out[:, :, f] += bc[f]
        return np.maximum(out, 0)

    def forward(x):
        h = conv1d(x)          # (B, d, F)
        h = h.mean(axis=1)     # global avg pool -> (B, F)
        logits = h @ Wl + bl   # (B, C)
        return logits

    def loss_grad(logits, y):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    t = 0
    n = Xn.shape[0]
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits = forward(xb)
            g = loss_grad(logits, yb)  # (B, C)

            # linear grads
            h = conv1d(xb).mean(axis=1)  # (B, F)
            dWl = h.T @ g + L2 * Wl
            dbl = g.sum(axis=0)

            # conv grads
            gh = g @ Wl.T  # (B, F)
            B, d, _ = xb.shape
            xp = np.pad(xb, ((0, 0), (1, 1)), mode='constant')
            dWc = np.zeros_like(Wc)
            dbc = np.zeros_like(bc)
            for f in range(F):
                mask = (h[:, f] > 0).astype(np.float32)  # ReLU derivative averaged over time? Wait: ReLU is per position.
                # Actually ReLU was applied per position before pooling. We need to backprop through pool and ReLU.
                # Let's redo: we need the gradient wrt conv output before pooling.
            # Backprop through global avg pool: each position gets gh[b, f] / d
            g_pool = np.repeat(gh[:, None, :] / d, d, axis=1)  # (B, d, F)
            # Backprop through ReLU: zero where conv_out <= 0
            conv_out = conv1d(xb)
            g_relu = g_pool * (conv_out > 0)
            # Backprop to Wc, bc, and input (not needed)
            for f in range(F):
                for k in range(K):
                    dWc[f, k] = np.sum(xp[:, k:k + d] * g_relu[:, :, f]) + L2 * Wc[f, k]
                dbc[f] = np.sum(g_relu[:, :, f])

            grads = [dWc, dbc, dWl, dbl]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<5i", 0x434E5631, d, C, F, K)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes() + bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2 * d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd = mean + d;
    const float *Wc = sd + d;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / sd[j];

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * Wc[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[j * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wl[f * C + c];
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