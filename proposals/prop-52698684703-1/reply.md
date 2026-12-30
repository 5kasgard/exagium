```hypothesis
Extreme Learning Machine (ELM) with random hidden projection and ridge-regression readout. The 64 ordinal pixels (0–16) benefit from a wide random ReLU expansion (H≈200–400) that captures non-linear interactions without backprop. Closed-form training on the 80/20 tuning split is deterministic, fast, and picks H/λ automatically. Inference reuses the table-based 1-hidden-layer format (≈8k Ir/item). Failure: validation accuracy < 0.97 or optimal H > 500 (too costly).
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
H_CHOICES = [50, 100, 150, 200, 300, 400, 500]
LAMBDA_CHOICES = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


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

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # Ordinal z-scoring on train only
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = X_tr.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    X_tr_n = (X_tr.astype(np.float64) - mu) / sd
    X_va_n = (X_va.astype(np.float64) - mu) / sd

    Y_tr = np.zeros((len(y_tr), C), np.float32)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_va = np.zeros((len(y_va), C), np.float32)
    Y_va[np.arange(len(y_va)), y_va] = 1.0

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_H = best_lam = None
    best_W1 = best_b1 = best_W2 = best_b2 = None

    for H in H_CHOICES:
        # Fixed random hidden layer (Glorot uniform)
        W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(H, np.float32)

        H_tr = np.maximum(X_tr_n @ W1 + b1, 0, dtype=np.float32)
        H_tr_b = np.hstack([H_tr, np.ones((len(H_tr), 1), np.float32)])

        for lam in LAMBDA_CHOICES:
            A = H_tr_b.T @ H_tr_b + lam * np.eye(H + 1, np.float32)
            B = H_tr_b.T @ Y_tr
            try:
                sol = np.linalg.solve(A, B)
            except np.linalg.LinAlgError:
                sol = np.linalg.lstsq(A, B, rcond=None)[0]
            W2, b2 = sol[:H], sol[H:].flatten()

            H_va = np.maximum(X_va_n @ W1 + b1, 0, dtype=np.float32)
            H_va_b = np.hstack([H_va, np.ones((len(H_va), 1), np.float32)])
            pred = (H_va_b @ sol).argmax(axis=1)
            acc = (pred == y_va).mean()
            if acc > best_acc:
                best_acc, best_H, best_lam = acc, H, lam
                best_W1, best_b1, best_W2, best_b2 = W1.copy(), b1.copy(), W2.copy(), b2.copy()

    print(f"ELM tuned: H={best_H}, λ={best_lam}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data
    X_all_n = (X.astype(np.float64) - mu) / sd
    Y_all = np.zeros((n, C), np.float32)
    Y_all[np.arange(n), y] = 1.0

    H_all = np.maximum(X_all_n @ best_W1 + best_b1, 0, dtype=np.float32)
    H_all_b = np.hstack([H_all, np.ones((n, 1), np.float32)])
    A = H_all_b.T @ H_all_b + best_lam * np.eye(best_H + 1, np.float32)
    B = H_all_b.T @ Y_all
    sol = np.linalg.solve(A, B)
    best_W2, best_b2 = sol[:best_H], sol[best_H:].flatten()

    # Precompute per-byte tables T[j][v][h] = W1[j,h] * (v - mu[j]) / sd[j]
    T = np.empty((d, 256, best_H), np.float32)
    for j in range(d):
        scale = best_W1[j] / sd[j]
        off = -best_W1[j] * mu[j] / sd[j]
        for v in range(256):
            T[j, v] = scale * v + off

    # Write weights: magic, d, H, C | T[d*256*H] | b1[H] | W2[H*C] | b2[C]
    out = struct.pack("<4i", 0x54424C31, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += best_b1.astype("<f4").tobytes()
    out += best_W2.astype("<f4").tobytes()
    out += best_b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```