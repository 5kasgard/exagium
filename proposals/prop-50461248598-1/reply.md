```hypothesis
Family: label-conv1d (tiny 1D CNN with 8 filters of kernel 3, ReLU, global max-pool, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A small convolutional layer learns local detectors; max-pooling gives translation invariance and a fixed-size representation. The model has ~200 parameters, so it trains fast and infers in ~2k FLOPs/item.
Failure signal: Dev accuracy ≤ label-linear (≈0.90) or inference > 5000 instructions/item.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> 1D conv (F=8, K=3) -> ReLU -> global max pool -> linear (C=2).
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic=0x314E4F43 ('CON1' LE), d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = struct.unpack('<I', b'CON1')[0]  # 0x314E4F43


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # He init for conv (fan_in = K), Xavier for linear (fan_in = F)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Z.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0
    P = d - K + 1  # conv output length

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (B, d)
            yy = y[idx]         # (B,)
            B = z.shape[0]

            # forward
            # conv_out[b, f, p] = conv_b[f] + sum_k conv_w[f,k] * z[b, p+k]
            conv_out = conv_b[None, :, None]  # (1, F, 1)
            for k in range(K):
                conv_out += conv_w[:, k][None, :, None] * z[:, None, k:k+P]  # (B, F, P)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=2)           # (B, F)
            pool_argmax = relu_out.argmax(axis=2)     # (B, F)
            scores = pool_out @ lin_w + lin_b         # (B, C)

            # loss gradient (softmax cross-entropy)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dscores = (probs / B).astype(np.float32)   # (B, C)

            # linear grads
            dlin_w = pool_out.T @ dscores + L2 * lin_w   # (F, C)
            dlin_b = dscores.sum(axis=0)                 # (C,)
            dpool = dscores @ lin_w.T                    # (B, F)

            # max-pool grad: only max position gets gradient
            drelu = np.zeros_like(relu_out)              # (B, F, P)
            for b in range(B):
                for f in range(F):
                    drelu[b, f, pool_argmax[b, f]] = dpool[b, f]

            # ReLU grad
            dconv = drelu * (conv_out > 0)

            # conv grads
            dconv_w = np.zeros_like(conv_w)
            for k in range(K):
                dconv_w[:, k] = np.sum(dconv * z[:, None, k:k+P], axis=(0, 2))
            dconv_w += L2 * conv_w
            dconv_b = dconv.sum(axis=(0, 2))

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, F, K, C (5 int32)
    hdr = struct.pack("<5i", MAGIC, d, F, K, C)
    body = mu.tobytes() + sd.tobytes() + conv_w.tobytes() + conv_b.tobytes() + lin_w.tobytes() + lin_b.tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x314E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int P = d - K + 1;  // 62

    size_t expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * P);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            const float *w = conv_w + f * K;
            for (int p = 0; p < P; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += w[kk] * norm[p + kk];
                conv_out[f * P + p] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f * P];
            for (int p = 1; p < P; p++) if (conv_out[f * P + p] > m) m = conv_out[f * P + p];
            pool_out[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * lin_w[f * C + c];
            scores[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```