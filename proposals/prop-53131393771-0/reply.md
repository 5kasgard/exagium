```hypothesis
Family: label-conv1d – a tiny 1D CNN with shared byte embedding, ReLU, global max-pooling, and a linear head.
Why it should win: Anomalies (spike, level shift, frequency change) are local or global temporal patterns; a translation-invariant CNN detects them better than position-specific linear models while sharing parameters across time. The shared embedding (256×8) and small kernel (3×8×16) keep the model under 10 kB and inference fast.
Failure signal: Dev accuracy ≤ label-linear baseline, or CPU cost per item exceeds 2× label-linear.
```

```python
"""label-conv1d: 1D CNN with shared byte embedding, ReLU, global max pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as float32 little-endian."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 8          # embedding dimension
K = 3          # kernel size
F = 16         # number of filters
C = 2          # classes (fixed by card)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x434E4E31  # 'CNN1' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient w.r.t logits (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embedding: (256, E)
    emb = (rng.uniform(-0.1, 0.1, (256, E))).astype(np.float32)
    # conv_weight: (K, E, F)  He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (K, E, F))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear_weight: (F, C)  Xavier
    lin_w = (rng.uniform(-math.sqrt(6.0/(F+C)), math.sqrt(6.0/(F+C)), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 64) uint8
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ----- Forward -----
            # Embedding lookup: (B, 64, E)
            x_emb = emb[xb]      # fancy indexing works

            # Convolution: (B, 64-K+1, F)
            conv_out = np.zeros((B, 64 - K + 1, F), np.float32)
            for p in range(64 - K + 1):
                # x_emb[:, p:p+K, :]  (B, K, E)
                # conv_w  (K, E, F)
                # sum over k,e -> (B, F)
                conv_out[:, p, :] = np.tensordot(x_emb[:, p:p+K, :], conv_w, axes=([1,2],[0,1])) + conv_b

            # ReLU
            np.maximum(conv_out, 0, out=conv_out)

            # Global max pooling: (B, F)
            pool = conv_out.max(axis=1)

            # Linear: (B, C)
            logits = pool @ lin_w + lin_b

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # ----- Backward -----
            # Linear
            dlin_w = pool.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w.T          # (B, F)

            # Max pooling gradient: route gradient to max positions
            # mask (B, 64-K+1, F) where 1 at max position per filter per batch
            max_pos = conv_out.argmax(axis=1)  # (B, F)
            mask = np.zeros_like(conv_out)
            mask[np.arange(B)[:,None], max_pos, np.arange(F)] = 1.0
            dconv_out = mask * dpool[:, None, :]   # (B, 64-K+1, F)

            # ReLU already zeroed negative parts in forward, so no extra mask needed

            # Convolution weights and bias
            dconv_b = dconv_out.sum(axis=(0,1))
            dconv_w = np.zeros_like(conv_w)
            for p in range(64 - K + 1):
                # x_emb[:, p:p+K, :] (B, K, E)
                # dconv_out[:, p, :] (B, F)
                # dconv_w[k,e,f] += sum_b x_emb[b,p+k,e] * dconv_out[b,p,f]
                dconv_w += np.tensordot(x_emb[:, p:p+K, :], dconv_out[:, p, :], axes=([0],[0]))
            dconv_w = dconv_w / B + L2 * conv_w
            dconv_b = dconv_b / B

            # Embedding gradient
            demb = np.zeros_like(x_emb)   # (B, 64, E)
            for p in range(64 - K + 1):
                # dconv_out[:, p, :] (B, F)  conv_w (K, E, F)
                # demb[:, p:p+K, :] += dconv_out[:, p, :] @ conv_w.transpose(2,1,0)?
                # Actually: for each k,e,f: demb[b, p+k, e] += dconv_out[b, p, f] * conv_w[k, e, f]
                # We can do tensordot over f: (B, F) @ (F, K, E) -> (B, K, E)
                # conv_w shape (K, E, F) -> transpose to (F, K, E)
                demb[:, p:p+K, :] += dconv_out[:, p, :] @ conv_w.transpose(2, 0, 1)

            # Accumulate embedding table gradients
            demb_table = np.zeros_like(emb)
            np.add.at(demb_table, xb, demb)
            demb_table = demb_table / B

            grads = [demb_table, dconv_w, dconv_b, dlin_w, dlin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # ----- Export weights -----
    # Layout: magic, d, E, K, F, C (all int32), then float32 arrays in order:
    # emb (256*E), conv_w (K*E*F), conv_b (F), lin_w (F*C), lin_b (C)
    header = struct.pack("<6i", MAGIC, d, E, K, F, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(0x434E4E31), d,E,K,F,C (int32), then float32 arrays:
 *   emb[256*E], conv_w[K*E*F], conv_b[F], lin_w[F*C], lin_b[C] */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24L + 4L * (256L*E + (long)K*E*F + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)K * E * F;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers (max sizes: 64*E, (64-K+1)*F, F, C)
    float x_emb[64 * 8];          // E <= 8
    float conv_out[(64-3+1) * 16]; // K<=3, F<=16
    float pool[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *src = emb + (long)xi[t] * E;
            float *dst = x_emb + t * E;
            for (int e = 0; e < E; e++) dst[e] = src[e];
        }

        // Convolution + ReLU
        int conv_len = d - K + 1;
        for (int p = 0; p < conv_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *xp = x_emb + (p + kk) * E;
                    const float *w = conv_w + ((long)kk * E + 0) * F + f;
                    // dot product of xp[0..E-1] and w[0..E-1] (stride F)
                    for (int e = 0; e < E; e++) {
                        sum += xp[e] * w[e * F];
                    }
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int p = 1; p < conv_len; p++) {
                float v = conv_out[p * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * lin_w[(long)f * C + c];
            }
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