```hypothesis
Family: label-fm2 — a second-order factorization machine over per-byte embeddings. Each (column, byte value) gets a scalar first-order weight and a D=16 embedding; score = b + Σ w[x_j] + ½(‖Σ v[x_j]‖² − Σ ‖v[x_j]‖²), trained with Adam on logistic loss. Unlike label-linear (independent per-column tables) it captures interactions such as education×hours×occupation, which is where Adult's signal beyond 0.852 lives; unlike label-gbdt it exports as pure lookup adds, so inference is ~14×16 float adds (~1–2k Ir/item), well under gbdt's 7570. Unseen byte values are zeroed at export. If dev accuracy lands at or above ~0.866 (gbdt) at lower cost, the family earns its slot; if it only reaches label-linear's 0.852, interactions in quantile-binned Adult bytes are not worth modeling and the family fails.
```
```python
"""label-fm2: second-order factorization machine for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each (column, byte value) pair has a first-order scalar w and a D-dim embedding v. Score is
b + sum_j w[x_j] + 0.5*(||S||^2 - sum_j ||v_j||^2) with S = sum_j v[x_j] (FM, Rendle 2010).
Trained with Adam on logistic loss, minibatch 256. Unseen byte values are zeroed at export.
Weights: int32 magic 0x464D3231, d, D, C(=2); float32 W[d*256], V[d*256*D], b."""
import json, math, struct, sys

import numpy as np

D = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.05, 1e-6, 256, 1200000, 60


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    W = np.zeros((d, 256))
    V = rng.normal(0.0, 0.05, (d, 256, D))
    b = 0.0
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mV = np.zeros_like(V); vV = np.zeros_like(V)
    mb, vb = 0.0, 0.0
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            Wx = W[np.arange(d), xb.T].T            # (B, d)
            Vx = V[np.arange(d), xb.T].T            # (B, d, D)
            S = Vx.sum(axis=1)                      # (B, D)
            sq = (Vx * Vx).sum(axis=(1, 2))
            z = b + Wx.sum(axis=1) + 0.5 * ((S * S).sum(axis=1) - sq)
            p = 1.0 / (1.0 + np.exp(-z))
            e = (p - yb) / len(yb)                  # (B,)
            gW = e[:, None] + L2 * Wx
            gV = e[:, None, None] * (S[:, None, :] - Vx) + L2 * Vx
            gb = e.sum()
            t += 1
            c1 = 1 - 0.9 ** t; c2 = 1 - 0.999 ** t
            for p_, g_, m_, v_ in ((W, gW, mW, vW), (V, gV, mV, vV)):
                m_ *= 0.9; m_ += 0.1 * g_
                v_ *= 0.999; v_ += 0.001 * g_ * g_
                p_ -= LR * (m_ / c1) / (np.sqrt(v_ / c2) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb
            vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / c1) / (math.sqrt(vb / c2) + 1e-8)
    # zero out values never seen in training (byte 255 = unseen marker included if unseen)
    Wf = np.zeros((d, 256), np.float32)
    Vf = np.zeros((d, 256, D), np.float32)
    for j in range(d):
        vals = np.unique(X[:, j])
        Wf[j, vals] = W[j, vals].astype(np.float32)
        Vf[j, vals] = V[j, vals].astype(np.float32)
    out = (struct.pack("<4i", 0x464D3231, d, D, int(card["classes"]))
           + Wf.astype("<f4").tobytes() + Vf.astype("<f4").tobytes()
           + struct.pack("<f", np.float32(b)))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm2: factorization machine over per-byte tables. ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: 1 if score > 0 else 0 (binary).
 * Weights: int32 magic 0x464D3231, d, D, C; float32 W[d*256], V[d*256*D], b.
 * score = b + sum_j W[j][x_j] + 0.5*(||sum_j V[j][x_j]||^2 - sum_j ||V[j][x_j]||^2). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || D < 1 || D > 1024 || C != 2 ||
        nw != 16 + 4L * ((long)d * 256 + (long)d * 256 * D + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256;
    float bpar;
    memcpy(&bpar, V + (long)d * 256 * D, sizeof(float));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * D);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float s0 = bpar, sq = 0.0f;
        for (int q = 0; q < D; q++) acc[q] = 0.0f;
        for (int j = 0; j < d; j++) {
            s0 += W[(long)j * 256 + xi[j]];
            const float *v = V + ((long)j * 256 + xi[j]) * D;
            for (int q = 0; q < D; q++) { acc[q] += v[q]; sq += v[q] * v[q]; }
        }
        float dot = 0.0f;
        for (int q = 0; q < D; q++) dot += acc[q] * acc[q];
        float score = s0 + 0.5f * (dot - sq);
        out1 = score > 0.0f ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    (void)C;
    return 0;
}
```