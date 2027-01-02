```hypothesis
label-poly2-local: Logistic regression on original pixels plus pairwise products of spatially adjacent pixels (3x3 neighborhoods). Captures local stroke/corner patterns critical for digits with only ~274 features. Expects >0.979 accuracy at <10k Ir/item. Fails if accuracy <0.97 or Ir/item >20k.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x504F4C32  # "POL2"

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
    assert d == 64

    # z-score per pixel
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)

    # generate local pairs: (0,1), (1,-1), (1,0), (1,1) on 8x8 grid
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c + 1 < 8: pairs.append((idx, r * 8 + (c + 1)))           # right
            if r + 1 < 8 and c - 1 >= 0: pairs.append((idx, (r + 1) * 8 + (c - 1)))  # down-left
            if r + 1 < 8: pairs.append((idx, (r + 1) * 8 + c))           # down
            if r + 1 < 8 and c + 1 < 8: pairs.append((idx, (r + 1) * 8 + (c + 1)))  # down-right
    P = len(pairs)
    pair_i = np.array([p[0] for p in pairs], dtype=np.uint8)
    pair_j = np.array([p[1] for p in pairs], dtype=np.uint8)

    # build feature matrix: [Z, Z[:,i]*Z[:,j] for each pair]
    n = Z.shape[0]
    feat_dim = d + P
    F = np.empty((n, feat_dim), dtype=np.float32)
    F[:, :d] = Z
    for k, (i, j) in enumerate(pairs):
        F[:, d + k] = Z[:, i] * Z[:, j]

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (feat_dim, C)) * math.sqrt(6.0 / feat_dim)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            f, yy = F[idx], y[idx]
            g = softmax_grad(f @ W + b, yy)
            grads = [f.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, d, P, C; mu[d], sd[d], pair_i[P], pair_j[P], W[feat_dim][C], b[C]
    out = struct.pack("<4i", MAGIC, d, P, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += pair_i.tobytes()
    out += pair_j.tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int feat_dim = d + P;
    long expected = 16L + 4L * d + 4L * d + 1L * P + 1L * P + 4L * feat_dim * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const uint8_t *pi = (const uint8_t *)(sd + d);
    const uint8_t *pj = pi + P;
    const float *W = (const float *)(pj + P);
    const float *b = W + (long)feat_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *f = malloc(sizeof(float) * feat_dim);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        memcpy(f, z, d * sizeof(float));
        for (int p = 0; p < P; p++) f[d + p] = z[pi[p]] * z[pj[p]];
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int k = 0; k < feat_dim; k++) {
            float fk = f[k];
            if (fk == 0.0f) continue;
            const float *wk = W + (long)k * C;
            for (int c = 0; c < C; c++) sc[c] += fk * wk[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```