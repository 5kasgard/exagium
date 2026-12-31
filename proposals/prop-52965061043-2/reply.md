```hypothesis
A tiny 1D CNN (8 filters, kernel=3, global average pooling, linear head) with per-position z-score normalization
captures local anomaly signatures (spike, level shift, frequency change) better than a linear model.
It adds only ~1.5k multiply-adds per 64-byte item. If dev accuracy does not beat label-linear by ≥0.5%,
the hypothesis fails.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte-label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Architecture: per-position z-score → Conv1d(1→8, k=3, pad=1) → ReLU → GlobalAvgPool → Linear(8→C).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic=0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[C*F], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
MAGIC = 0x434E4E31   # 'CNN1'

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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # parameters
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wf = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                 # (b, d)
            yy = y[idx]

            # forward
            # conv with padding=1
            b = x.shape[0]
            pad = np.pad(x, ((0,0),(1,1)), mode='constant')   # (b, d+2)
            h = np.zeros((b, d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    h[:, :, f] += pad[:, k:k+d] * Wc[f, k]
            h += bc
            h = np.maximum(h, 0)        # ReLU
            pooled = h.mean(axis=1)     # (b, F)
            logits = pooled @ Wf.T + bf # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            g = probs / b                # (b, C)

            # backward
            gWf = g.T @ pooled + L2 * Wf
            gbf = g.sum(axis=0)
            g_pooled = g @ Wf            # (b, F)
            g_h = g_pooled[:, None, :] / d   # (b, 1, F)
            g_h = np.repeat(g_h, d, axis=1)  # (b, d, F)
            g_h[h == 0] = 0              # ReLU grad
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for f in range(F):
                for k in range(K):
                    gWc[f, k] = (pad[:, k:k+d] * g_h[:, :, f]).sum() + L2 * Wc[f, k]
                gbc[f] = g_h[:, :, f].sum()
            grads = [gWc, gbc, gWf, gbf]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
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
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class.
 * Weights layout (little-endian):
 *   int32 magic(0x434E4E31), d, F, K, C
 *   float mean[d], std[d]
 *   float W_conv[F*K], b_conv[F]
 *   float W_fc[C*F], b_fc[C]
 * Convolution: padding=1, stride=1, ReLU, global average pool, linear. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*(2*d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std  + d;
    const float *bc   = Wc   + F*K;
    const float *Wf   = bc   + F;
    const float *bf   = Wf   + C*F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm   = malloc(sizeof(float)*d);
    float *conv   = malloc(sizeof(float)*d*F);
    float *pooled = malloc(sizeof(float)*F);
    float *logits = malloc(sizeof(float)*C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        /* convolution with padding=1 */
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? norm[idx] : 0.0f;
                    acc += val * Wc[f*K + kk];
                }
                conv[j*F + f] = acc > 0 ? acc : 0.0f;   // ReLU
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv[j*F + f];
            pooled[f] = sum / d;
        }

        /* linear layer */
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * Wf[c*F + f];
            logits[c] = acc;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```