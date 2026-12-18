```hypothesis
Family: label-conv1d — a tiny 1D CNN with 8 filters of kernel size 3, ReLU, global max-pooling, and a linear head.
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small convolutional layer can detect them with shared weights, while a linear model on per-position z-scores cannot capture translation-invariant shapes. The model stays tiny (≈2 kB weights) and inference is a few hundred FLOPs/item.
Failure signal: If dev accuracy ≤ label-linear (≈0.85) or instructions/item ≥ 2× label-linear, the hypothesis is disproven.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → 1D conv (8 filters, kernel=3, same pad) → ReLU → global max-pool → linear (2 classes).
Deterministic: seed 1, single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights file: magic 0x434E5631, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 3          # 8 filters, kernel size 3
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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd          # (n, d)

    # init weights
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)  # (F, K)
    bc = np.zeros(F, np.float32)
    Wf = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)  # (F, C)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                    # (b, d)
            yy = y[idx]

            # forward
            # conv same padding: pad one zero on each side
            xp = np.pad(x, ((0,0),(1,1)), mode='constant')   # (b, d+2)
            # conv output (b, d, F)
            conv = np.zeros((len(idx), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv[:, :, f] += xp[:, k:k+d] * Wc[f, k]
            conv += bc
            h = np.maximum(conv, 0)                         # ReLU
            pooled = h.max(axis=1)                          # (b, F) global max-pool
            logits = pooled @ Wf + bf                       # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)        # (b, C)

            # backward
            gWf = pooled.T @ g + L2 * Wf
            gbf = g.sum(axis=0)
            g_pooled = g @ Wf.T                             # (b, F)
            # ReLU mask
            g_conv = g_pooled[:, None, :] * (h > 0)         # (b, d, F)
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for f in range(F):
                gbc[f] = g_conv[:, :, f].sum()
                for k in range(K):
                    gWc[f, k] = (g_conv[:, :, f] * xp[:, k:k+d]).sum()
            gWc += L2 * Wc

            grads = [gWc, gbc, gWf, gbf]

            # Adam update
            t = 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            t += 1

    # write weights
    magic = 0x434E5631  # 'CONV1'
    hdr = struct.pack("<5i", magic, d, F, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() +
            Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E5631, int32 d, F, K, C; float32 mean[d], std[d],
 *   W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std + d;
    const float *bc   = Wc + F * K;
    const float *Wf   = bc + F;
    const float *bf   = Wf + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv same padding (K=3, pad=1)
        for (int f = 0; f < F; f++) {
            const float *w = Wc + f * K;
            float b = bc[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                if (j > 0)     sum += xn[j - 1] * w[0];
                sum += xn[j] * w[1];
                if (j + 1 < d) sum += xn[j + 1] * w[2];
                conv[j * F + f] = sum > 0 ? sum : 0;   // ReLU
            }
        }

        // global max-pool
        for (int f = 0; f < F; f++) {
            float mx = conv[f];
            for (int j = 1; j < d; j++) {
                float v = conv[j * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bf[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * Wf[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```