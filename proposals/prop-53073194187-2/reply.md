```hypothesis
Extreme Learning Machine (ELM) with 128 random ReLU features and ridge-regression output weights.
The fixed random first layer (deterministic seed) captures nonlinear pixel interactions cheaply;
closed-form output training is fast and deterministic. Expect ~0.985 accuracy at ~7k insn/item
(near label-mlp16 speed, above label-gbdt 0.9791). Fails if ridge tuning on 20% val split
overfits or random features are insufficient for 8x8 digits.
```
```python
import json, math, struct, sys

import numpy as np

H = 128
SEED = 1
LAMBDAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape

    split = int(n * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X_tr[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X_tr[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    def encode(X_data):
        return np.concatenate([E[X_data[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)

    Z_tr = encode(X_tr)
    Z_val = encode(X_val)
    k = Z_tr.shape[1]

    rng = np.random.default_rng(SEED + 1)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    def hidden(Z):
        return np.maximum(Z @ W1 + b1, 0, dtype=np.float32)

    H_tr = hidden(Z_tr)
    H_val = hidden(Z_val)

    Y_tr = np.zeros((len(y_tr), C), np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_val = np.zeros((len(y_val), C), np.float32)
    Y_val[np.arange(len(y_val)), y_val] = 1.0

    best_lam, best_acc = LAMBDAS[0], -1.0
    for lam in LAMBDAS:
        Hc = H_tr - H_tr.mean(axis=0, keepdims=True)
        Yc = Y_tr - Y_tr.mean(axis=0, keepdims=True)
        A = Hc.T @ Hc + lam * np.eye(H, dtype=np.float32)
        B = Hc.T @ Yc
        W2 = np.linalg.solve(A, B).astype(np.float32)
        b2 = (Y_tr.mean(axis=0) - H_tr.mean(axis=0) @ W2).astype(np.float32)
        acc = (H_val @ W2 + b2).argmax(axis=1).astype(np.int64)
        acc = (acc == y_val).mean()
        if acc > best_acc:
            best_acc, best_lam = acc, lam

    Z_all = encode(X)
    H_all = hidden(Z_all)
    Y_all = np.zeros((n, C), np.float32)
    Y_all[np.arange(n), y] = 1.0
    Hc = H_all - H_all.mean(axis=0, keepdims=True)
    Yc = Y_all - Y_all.mean(axis=0, keepdims=True)
    A = Hc.T @ Hc + best_lam * np.eye(H, dtype=np.float32)
    B = Hc.T @ Yc
    W2 = np.linalg.solve(A, B).astype(np.float32)
    b2 = (Y_all.mean(axis=0) - H_all.mean(axis=0) @ W2).astype(np.float32)

    off, T_list = 0, []
    for E in enc:
        T_list.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    T = np.stack(T_list)

    out = struct.pack("<4i", 0x454C4D31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* ELM family (Extreme Learning Machine): ./infer weights.bin in.rec N
 * Random first layer, ridge-regression output layer. Format: magic ELM1, d, H, C;
 * float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x454C4D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah != 0.0f) {
                const float *w = W2 + (long)h * C;
                for (int c = 0; c < C; c++) s[c] += ah * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```