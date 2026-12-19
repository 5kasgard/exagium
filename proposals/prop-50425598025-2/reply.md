```hypothesis
Family: label-conv1d (1D CNN with 8 filters of size 3, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small shared-weight convolution can detect better than a linear model on raw bytes, while staying extremely fast and tiny.
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5% the family does not justify its complexity.
```
```python
"""label-conv1d: 1D CNN (8 filters, kernel 3) + global max-pool + linear head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exported weights: magic 0x434F4E56, d, C, F, K; float32 norm[d][256], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size (odd, padding='same')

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
    assert d == 64 and C == 2 and card["task"] == "anomaly"

    rng = np.random.default_rng(SEED)

    # per-position normalization tables (float32)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    norm = ((np.arange(256, dtype=np.float32) - mu[:, None]) / sd[:, None]).astype(np.float32)  # [d,256]

    # normalized training data [n, d]
    Z = norm[np.arange(d), X.T].T.astype(np.float32)

    # model parameters
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    Wl = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)
    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    pad = K // 2
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]                 # [b, d]
            # conv1d same padding
            zp = np.pad(z, ((0,0),(pad,pad)), mode='constant')   # [b, d+2*pad]
            conv = np.zeros((len(yy), d, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv[:,:,f] += zp[:, k:k+d] * Wc[f, k]
            conv += bc
            h = np.maximum(conv, 0)                # ReLU
            pool = h.max(axis=1)                   # global max-pool [b, F]
            logits = pool @ Wl + bl                  # [b, C]

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            prob = exp / exp.sum(axis=1, keepdims=True)
            prob[np.arange(len(yy)), yy] -= 1.0
            g = (prob / len(yy)).astype(np.float32)   # [b, C]

            # backprop
            gWl = pool.T @ g + L2 * Wl
            gbl = g.sum(axis=0)
            gpool = g @ Wl.T                          # [b, F]
            gh = gpool[:, None, :] * (h > 0)          # [b, d, F]
            gWc = np.zeros_like(Wc)
            gbc = np.zeros_like(bc)
            for f in range(F):
                gbc[f] = gh[:,:,f].sum()
                for k in range(K):
                    gWc[f, k] = (zp[:, k:k+d] * gh[:,:,f]).sum()
            gWc += L2 * Wc

            grads = [gWc, gbc, gWl, gbl]
            t = 1  # we'll use a global step counter
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, C, F, K)
    out += norm.astype("<f4").tobytes()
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
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L
        + 4L * d * 256                // norm
        + 4L * F * K                  // Wc
        + 4L * F                      // bc
        + 4L * F * C                  // Wl
        + 4L * C;                     // bl
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *norm = (const float *)(hd + 5);
    const float *Wc = norm + d * 256;
    const float *bc = Wc + F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64], conv[64], pool[8], logits[2];
    const int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) in_buf[j] = norm[j * 256 + xi[j]];

        // conv1d same padding (zero pad)
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * Wc[f * K + kk];
                }
                if (sum < 0) sum = 0;           // ReLU
                if (sum > maxv) maxv = sum;
            }
            pool[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wl[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```