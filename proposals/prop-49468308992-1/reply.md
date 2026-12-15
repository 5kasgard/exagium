```hypothesis
We propose "label-conv1d": a 1D convolutional network over shared byte embeddings. The fixed 16-byte context and character-level task benefit from local pattern detection (n-gram like features) with weight sharing across positions, which per-position table models lack. Convolutions capture invariant n-gram features and compose them, potentially matching Kneser-Ney's accuracy (0.5157) at lower inference cost due to parameter sharing and fixed compute. If dev accuracy does not exceed 0.5157 or inference cost exceeds label-linear by >2x, the hypothesis fails.
```

```python
"""label-conv1d: 1D convolution over shared embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: shared embedding (256, E), 1D conv (F filters, kernel K, valid), ReLU, flatten, linear to C classes.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E5631, int32 d,E,F,K,C; float32 emb[256*E], conv_w[F*K*E], conv_b[F], fc_w[L*F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

E = 16          # embedding dimension
F = 32          # number of filters
K = 3           # kernel size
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    L = d - K + 1                       # conv output length (14)
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = rng.normal(0, 0.1, (256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / (L * F)), (L * F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Forward
            x_emb = emb[xb]             # (B, d, E)
            # Convolution valid
            conv_out = np.zeros((B, L, F), np.float32)
            for f in range(F):
                for p in range(L):
                    window = xb[:, p:p+K]  # not used directly
                    # manual dot product for clarity
                    val = np.zeros(B, np.float32)
                    for k in range(K):
                        val += np.dot(x_emb[:, p+k, :], conv_w[f, k, :])
                    conv_out[:, p, f] = val + conv_b[f]
            conv_out = np.maximum(conv_out, 0)  # ReLU
            flat = conv_out.reshape(B, L * F)
            logits = flat @ fc_w + fc_b         # (B, C)

            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B                  # (B, C)

            # Backward
            # fc
            dfc_w = flat.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dflat = dlogits @ fc_w.T              # (B, L*F)
            dconv = dflat.reshape(B, L, F) * (conv_out > 0)

            # conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            demb = np.zeros_like(x_emb)
            for f in range(F):
                for p in range(L):
                    df = dconv[:, p, f]           # (B,)
                    dconv_b[f] += df.sum()
                    for k in range(K):
                        dconv_w[f, k, :] += df[:, None] * x_emb[:, p+k, :]
                        demb[:, p+k, :] += df[:, None] * conv_w[f, k, :]
            dconv_w += L2 * conv_w

            # embedding gradient accumulation
            demb_flat = demb.reshape(-1, E)
            xb_flat = xb.reshape(-1)
            # use np.add.at for unsorted segment sum
            np.add.at(emb, xb_flat, demb_flat)
            demb_acc = np.zeros_like(emb)
            np.add.at(demb_acc, xb_flat, demb_flat)
            demb_acc += L2 * emb  # L2 on embeddings? Usually yes.

            grads = [demb_acc, dconv_w, dconv_b, dfc_w, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, E, F, K)
    # C is also needed for validation; we'll put it after K? But header has 5 ints. We'll include C as 6th.
    # Let's change header to 6 ints: magic, d, E, F, K, C
    header = struct.pack("<6i", magic, d, E, F, K, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    int L = d - K + 1;
    long expected = 24L + 4L * (256L * E + (long)F * K * E + F + (long)L * F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)L * F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *flat = malloc(sizeof(float) * L * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * K + kk) * E;
                    const float *in = x_emb + (p + kk) * E;
                    for (int e = 0; e < E; e++) sum += in[e] * w[e];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Flatten (already in conv_out as L*F)
        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int lf = 0; lf < L * F; lf++) sum += conv_out[lf] * fc_w[(long)lf * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```