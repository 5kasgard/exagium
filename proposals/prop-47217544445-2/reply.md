```hypothesis
Factorization Machine (FM) with 8-dimensional embeddings captures pairwise feature interactions
missing in label-linear, while staying faster than label-mlp16. The adult task has strong
categorical × categorical and categorical × ordinal interactions (e.g., education × occupation).
If dev accuracy ≤ 0.8524 or Ir/item ≥ 2325, the model does not justify its complexity.
```
```python
import json, math, struct, sys

import numpy as np

K = 8                 # embedding dimension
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)   # 0 / 1
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # FM parameters
    # linear: (d, 256)
    lin = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    # embed: (d, 256, K)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.array([0.0], dtype=np.float32)

    params = [lin, emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(idx):
        """idx: (batch,) indices for each feature -> returns logits (batch,)"""
        batch = idx.shape[0]
        # linear term
        logits = bias + np.sum(lin[np.arange(d), idx.T], axis=0)   # (batch,)
        # interaction term
        emb_sum = np.sum(emb[np.arange(d), idx.T], axis=0)         # (batch, K)
        emb_sq_sum = np.sum(emb[np.arange(d), idx.T] ** 2, axis=0) # (batch, K)
        inter = 0.5 * np.sum(emb_sum ** 2 - emb_sq_sum, axis=1)    # (batch,)
        return logits + inter

    def loss_grad(logits, yy):
        """binary cross-entropy gradient w.r.t. logits"""
        p = 1.0 / (1.0 + np.exp(-logits))
        return (p - yy).astype(np.float32)   # (batch,)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (batch, d)
            yb = y[idx]          # (batch,)

            # forward
            logits = forward(Xb)
            g = loss_grad(logits, yb)          # (batch,)

            # gradients
            # linear: for each feature j, value v, add g[i] to lin[j, v]
            glin = np.zeros_like(lin)
            for j in range(d):
                np.add.at(glin[j], Xb[:, j], g)

            # embed: for each feature j, value v, add g[i] * (emb_sum[i] - emb[j, v]) to emb[j, v]
            # emb_sum[i] = sum_j emb[j, Xb[i, j]]
            emb_sum = np.sum(emb[np.arange(d), Xb.T], axis=0)   # (batch, K)
            gemb = np.zeros_like(emb)
            for j in range(d):
                diff = emb_sum - emb[j, Xb[:, j]]               # (batch, K)
                # g[i] * diff[i] added to emb[j, Xb[i, j]]
                for k in range(K):
                    np.add.at(gemb[j, :, k], Xb[:, j], g * diff[:, k])

            gbias = np.array([g.sum()], dtype=np.float32)

            grads = [glin, gemb, gbias]
            # L2 regularization
            grads[0] += L2 * lin
            grads[1] += L2 * emb
            grads[2] += L2 * bias

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights: magic, d, K, 1 (C=1 for binary logit), then lin, emb, bias
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, 1)
    out += lin.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * (1 + K) + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)d * 256;
    const float *bias = emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(sizeof(float) * K);
    float *emb_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        for (int kk = 0; kk < K; kk++) emb_sum[kk] = emb_sq_sum[kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += lin[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float w = e[kk];
                emb_sum[kk] += w;
                emb_sq_sum[kk] += w * w;
            }
        }
        for (int kk = 0; kk < K; kk++)
            logit += 0.5f * (emb_sum[kk] * emb_sum[kk] - emb_sq_sum[kk]);

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```