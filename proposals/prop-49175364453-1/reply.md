```hypothesis
Family: label-cnn (character-level CNN with embeddings, 1D convolution, global max-pooling, linear head).
Why: Fixed 16-byte context is ideal for local n-gram composition; CNN captures hierarchical patterns (3-grams -> 5-grams via pooling) more efficiently than n-gram backoff, and weight sharing across positions reduces parameters vs. per-position tables. With 24k training items, a small CNN (embedding 32, 64 filters, kernel 3) trains fast on CPU and infers in ~20k cycles/item.
Failure signal: dev accuracy ≤ 0.5157 (label-kn baseline) or inference > 50k cycles/item.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embed(256->32) -> conv1d(64 filters, kernel=3, ReLU) -> global max-pool -> linear(65).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=20.
Weights layout (little-endian):
  magic=0x434E4E31 ('CNN1'), d=16, E=32, F=64, K=3, C=65 (6 int32)
  emb[256*E] f32, Wconv[F*K*E] f32, bconv[F] f32, Wfc[C*F] f32, bfc[C] f32
"""
import json, math, struct, sys

import numpy as np

SEED = 1
E, F, K = 32, 64, 3          # embedding dim, filters, kernel size
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 20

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
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    Wconv = (rng.normal(0, math.sqrt(2.0/(K*E)), (F, K, E))).astype(np.float32)
    bconv = np.zeros(F, np.float32)
    Wfc = (rng.normal(0, math.sqrt(2.0/F), (C, F))).astype(np.float32)
    bfc = np.zeros(C, np.float32)

    # Adam state
    params = [emb, Wconv, bconv, Wfc, bfc]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # pre-allocate buffers for speed
    X_emb = np.empty((BATCH, d, E), np.float32)
    conv_out = np.empty((BATCH, d - K + 1, F), np.float32)
    pool_idx = np.empty((BATCH, F), np.int32)
    pooled = np.empty((BATCH, F), np.float32)
    logits = np.empty((BATCH, C), np.float32)
    probs = np.empty((BATCH, C), np.float32)
    dlogits = np.empty((BATCH, C), np.float32)
    dpooled = np.empty((BATCH, F), np.float32)
    dconv_out = np.empty((BATCH, d - K + 1, F), np.float32)
    dwindow = np.empty((BATCH, d - K + 1, K, E), np.float32)
    dX_emb = np.empty((BATCH, d, E), np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bsz = len(idx)
            xb, yb = X[idx], y[idx]

            # forward
            # embed
            X_emb[:bsz] = emb[xb]
            # conv
            for f in range(F):
                for p in range(d - K + 1):
                    window = X_emb[:bsz, p:p+K].reshape(bsz, -1)   # (bsz, K*E)
                    conv_out[:bsz, p, f] = window @ Wconv[f].ravel() + bconv[f]
            # ReLU + max-pool
            np.maximum(conv_out[:bsz], 0, out=conv_out[:bsz])
            pool_idx[:bsz] = conv_out[:bsz].argmax(axis=1)
            for i in range(bsz):
                pooled[i] = conv_out[i, pool_idx[i], :]
            # linear
            logits[:bsz] = pooled[:bsz] @ Wfc.T + bfc
            # softmax + cross-entropy
            logits_max = logits[:bsz].max(axis=1, keepdims=True)
            exp_logits = np.exp(logits[:bsz] - logits_max)
            probs[:bsz] = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits[:bsz] = probs[:bsz] / bsz

            # backward
            # fc
            dWfc = dlogits[:bsz].T @ pooled[:bsz] + L2 * Wfc
            dbfc = dlogits[:bsz].sum(axis=0)
            dpooled[:bsz] = dlogits[:bsz] @ Wfc
            # max-pool unpooling
            dconv_out[:bsz] = 0
            for i in range(bsz):
                dconv_out[i, pool_idx[i], :] = dpooled[i]
            # ReLU
            dconv_out[:bsz] *= (conv_out[:bsz] > 0)
            # conv
            dbconv = dconv_out[:bsz].sum(axis=(0,1))
            dWconv = np.zeros_like(Wconv)
            for f in range(F):
                for p in range(d - K + 1):
                    window = X_emb[:bsz, p:p+K].reshape(bsz, -1)
                    dWconv[f] += (dconv_out[:bsz, p, f:f+1].T @ window).reshape(K, E)
            dWconv += L2 * Wconv
            # embedding gradient
            dwindow[:bsz] = dconv_out[:bsz, :, :, None] * Wconv[None, None, :, :]  # (bsz, P, F, K, E) -> but we sum over F
            # Actually: dconv_out (bsz, P, F) @ Wconv (F, K, E) -> (bsz, P, K, E)
            dwindow[:bsz] = np.einsum('bpf,fke->bpke', dconv_out[:bsz], Wconv)
            dX_emb[:bsz] = 0
            for p in range(d - K + 1):
                for k in range(K):
                    dX_emb[:bsz, p+k] += dwindow[:bsz, p, k]
            # accumulate emb gradients
            demb = np.zeros_like(emb)
            np.add.at(demb, xb[:bsz].ravel(), dX_emb[:bsz].reshape(-1, E))
            demb += L2 * emb

            # Adam update
            grads = [demb, dWconv, dbconv, dWfc, dbfc]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x434E4E31
    expected = 16 + 4 * (256*E + F*K*E + F + C*F + C)
    out = struct.pack("<6i", magic, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += Wconv.astype("<f4").tobytes()
    out += bconv.astype("<f4").tobytes()
    out += Wfc.astype("<f4").tobytes()
    out += bfc.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || E != 32 || F != 64 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 24 + 4 * (256*E + F*K*E + F + C*F + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *Wconv = emb + 256 * E;
    const float *bconv = Wconv + F * K * E;
    const float *Wfc = bconv + F;
    const float *bfc = Wfc + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xemb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int *pool_idx = malloc(F * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* embed */
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(xemb + p * E, e, E * sizeof(float));
        }

        /* conv + ReLU + max-pool */
        for (int f = 0; f < F; f++) {
            float best = -1e30f;
            int best_p = 0;
            for (int p = 0; p <= d - K; p++) {
                float sum = bconv[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = Wconv + (f * K + kk) * E;
                    const float *xe = xemb + (p + kk) * E;
                    for (int e = 0; e < E; e++) sum += xe[e] * w[e];
                }
                if (sum < 0) sum = 0;
                conv_out[p * F + f] = sum;
                if (sum > best) { best = sum; best_p = p; }
            }
            pooled[f] = best;
            pool_idx[f] = best_p;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float sum = bfc[c];
            const float *w = Wfc + c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * w[f];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xemb); free(conv_out); free(pooled); free(logits); free(pool_idx);
    if (x) free(x);
    return 0;
}
```