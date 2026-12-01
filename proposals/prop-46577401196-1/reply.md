```hypothesis
Family: label-patchlin (Patch Linear). Expands each 8x8 image into 9 overlapping 4x4 patches (stride 2), yielding 144 features. Trains a linear model (like label-linear) on expanded features to capture local stroke patterns. Expect to beat label-linear (0.9613) by modeling locality, approaching label-mlp16 (0.9770) at similar or lower inference cost (144*10 vs 16*64*10 ops). Failure: dev accuracy ≤ 0.962 or Ir/item > 10000.
```
```python
"""label-patchlin: Linear model on overlapping 4x4 patches of 8x8 digits.
python3 -s -P train.py card.json train.in train.key weights.bin
Expands 64 pixels to 9 patches × 16 pixels = 144 features (stride 2).
Ordinal z-scoring per expanded feature. Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Exports table: magic 0x504C4331, d=144, H=0, C=10; float32 T[144][256][10], b[10]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def expand_patches(X):  # X: (n, 64) uint8
    """Expand 8x8 to 9 patches of 4x4 at stride 2 -> (n, 144)"""
    n = X.shape[0]
    patches = []
    for r in (0, 2, 4):
        for c in (0, 2, 4):
            idx = []
            for dr in range(4):
                for dc in range(4):
                    idx.append((r + dr) * 8 + (c + dc))
            patches.append(X[:, idx])
    return np.concatenate(patches, axis=1).astype(np.uint8)  # (n, 144)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = expand_patches(X_raw)  # (n, 144)
    d = X.shape[1]  # 144
    rng = np.random.default_rng(SEED)
    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    T_list = []
    for j, E in enumerate(enc):
        T_list.append((E.astype(np.float32) @ W[j:j+1, :]).astype(np.float32))
    T_stack = np.stack(T_list)  # (144, 256, 10)
    out = struct.pack("<4i", 0x504C4331, d, 0, C)
    out += T_stack.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-patchlin: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 pixels). Expands to 9 overlapping 4x4 patches (stride 2) = 144 features.
 * Weights: magic 0x504C4331, d=144, H=0, C=10; float32 T[144][256][10], b[10].
 * Output: one byte class per record. */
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

static const uint8_t patch_map[144] = {
    0,1,2,3, 8,9,10,11, 16,17,18,19, 24,25,26,27,
    2,3,4,5, 10,11,12,13, 18,19,20,21, 26,27,28,29,
    4,5,6,7, 12,13,14,15, 20,21,22,23, 28,29,30,31,
    16,17,18,19, 24,25,26,27, 32,33,34,35, 40,41,42,43,
    18,19,20,21, 26,27,28,29, 34,35,36,37, 42,43,44,45,
    20,21,22,23, 28,29,30,31, 36,37,38,39, 44,45,46,47,
    32,33,34,35, 40,41,42,43, 48,49,50,51, 56,57,58,59,
    34,35,36,37, 42,43,44,45, 50,51,52,53, 58,59,60,61,
    36,37,38,39, 44,45,46,47, 52,53,54,55, 60,61,62,63,
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x504C4331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 10 || d != 144) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            uint8_t pix = xi[patch_map[j]];
            const float *t = T + ((long)j * 256 + pix) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```