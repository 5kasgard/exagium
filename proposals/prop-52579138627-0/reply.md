```hypothesis
Family: label-fmlut — a factorization machine over the card's per-byte discrete columns (ordinal bins / category indices). Score = b0 + sum_j w_j[x_j] + sum_{j<l} <e_j[x_j], e_l[x_l]>, trained by Adam on logistic loss with the standard linearization (0.5*(||sum e||^2 - sum ||e||^2)), so pairwise interactions cost one embedding sum per column (d*K floats per item, K=8), not d^2.
Why it should do well: Adult's signal is largely low-order feature interactions (education x hours, occupation x age) that a purely additive per-byte table (linear/gam, 0.86 at ~400 Ir/item) misses, while it avoids gbdt's 7570 Ir/item tree walks. Embeddings on already-quantized bytes need no input preprocessing. Failure signature: if dev accuracy stays at or below an additive-only table model (~0.8641), second-order byte interactions add nothing here.
Expected: ~0.866-0.87 dev accuracy at roughly 800-1500 Ir/item, beating label-gbdt on the accuracy-cost front.
```

```python
"""Factorization machine over per-byte discrete columns (label-fmlut).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process)
Columns are already discrete bytes (ordinal quantile bins, category indices, 255 = unseen bucket).
score = b0 + sum_j w[j,x_j] + sum_{j<l} <e_j[x_j], e_l[x_l]>
      = b0 + sum_j w[j,x_j] + 0.5*(||sum_j e_j[x_j]||^2 - sum_j ||e_j[x_j]||^2)
Trained with Adam on logistic loss; interactions use the linearization so no d^2 terms are formed.
weights.bin format: int32 magic 0x464D4C31, d, K, C; float32 W[d][256], b0[1], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8                     # embedding rank
SEED, LR, L2, BATCH = 1, 0.05, 1e-6, 256
SAMPLES, MAX_EPOCHS = 600000, 60
MAGIC = 0x464D4C31        # "FML1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    n = X.shape[0]
    assert C == 2, "binary logistic family"
    rng = np.random.default_rng(SEED)

    W = np.zeros((d, 256), np.float32)                    # first-order per-byte weights
    b0 = np.zeros(1, np.float32)
    V = (rng.normal(0.0, 0.05, (d, 256, K)) * math.sqrt(1.0 / K)).astype(np.float32)

    params = [W, b0, V]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    cols = np.arange(d)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            Xb = X[idx]                                   # (bs, d) int64
            yy = y[idx]                                   # (bs,)
            bs = len(idx)

            Wg = W[cols[:, None], Xb.T]                   # (d, bs)
            Vg = V[cols[:, None], Xb.T]                   # (d, bs, K)
            ssum = Vg.sum(axis=0)                         # (bs, K)
            q = (Vg * Vg).sum(axis=0)                     # (bs, K)
            inter = 0.5 * ((ssum * ssum).sum(axis=1) - q.sum(axis=1))
            z = b0[0] + Wg.sum(axis=0) + inter            # (bs,)
            z = np.clip(z, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            gs = ((p - yy) / bs).astype(np.float32)       # (bs,)

            gW = L2 * W
            np.add.at(gW, (cols[:, None], Xb.T), np.broadcast_to(gs, (d, bs)))
            gV = L2 * V
            gradV = (ssum[:, None, :] - Vg) * gs[:, None, None]   # (bs, d, K)
            np.add.at(gV, (cols[:, None], Xb.T), gradV.transpose(1, 0, 2))
            gb0 = np.array([gs.sum()], np.float32)

            grads = [gW.astype(np.float32), gb0, gV.astype(np.float32)]
            t += 1
            for pi, (pp, gg) in enumerate(zip(params, grads)):
                m[pi] *= beta1; m[pi] += (1 - beta1) * gg
                v[pi] *= beta2; v[pi] += (1 - beta2) * gg * gg
                pp -= LR * (m[pi] / (1 - beta1 ** t)) / (np.sqrt(v[pi] / (1 - beta2 ** t)) + eps)

    out = struct.pack("<4i", MAGIC, d, K, C)
    out += W.astype("<f4").tobytes()
    out += b0.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization machine over per-byte columns: ./infer weights.bin in.rec N
 * score = b0 + sum_j W[j][x_j] + 0.5*(||sum_j V[j][x_j]||^2 - sum_j ||V[j][x_j]||^2)
 * Output record: one byte, 1 if score > 0 else 0. Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d < 1 || d > 1024 || K < 1 || K > 256 || C != 2 ||
        nw != 16 + 4L * ((long)d * 256 + 1 + (long)d * 256 * K)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4);
    const float *b0 = W + (long)d * 256;
    const float *V = b0 + 1;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *ssum = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s = b0[0], q = 0.0f;
        for (int a = 0; a < K; a++) ssum[a] = 0.0f;
        for (int j = 0; j < d; j++) {
            int b = xi[j];
            s += W[(long)j * 256 + b];
            const float *v = V + ((long)j * 256 + b) * K;
            for (int a = 0; a < K; a++) { ssum[a] += v[a]; q += v[a] * v[a]; }
        }
        float dot = 0.0f;
        for (int a = 0; a < K; a++) dot += ssum[a] * ssum[a];
        s += 0.5f * (dot - q);
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```