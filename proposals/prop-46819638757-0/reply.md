```hypothesis
label-quad-lr: Low-rank quadratic classifier. Adds pairwise feature interactions via rank-R projection (R=16) to capture stroke patterns in 8x8 digits that linear models miss. Inference uses per-byte lookup tables for linear and quadratic projections, adding only ~R*d=1024 ops/item over label-linear (5k Ir/item). Expected dev accuracy >0.965. If accuracy ≤0.962, quadratic terms don't help and the family is not worthwhile.
```
```python
import json, math, struct, sys

import numpy as np

R = 16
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    for j in range(d):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd).astype(np.float32))
    enc = np.stack(enc)

    Z = np.zeros((X.shape[0], d), np.float32)
    for j in range(d):
        Z[:, j] = enc[j, X[:, j]]

    n = Z.shape[0]

    W1 = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    U = (rng.uniform(-1, 1, (d, R)) * math.sqrt(6.0 / d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (R, C)) * math.sqrt(6.0 / R)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W1, b, U, V]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(scores, yy):
        S = scores - scores.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    num_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(num_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]

            lin = z @ W1 + b
            q = z @ U
            quad = (q * q) @ V
            scores = lin + quad

            g = softmax_grad(scores, yy)

            gV = g @ V.T
            qgV = q * gV
            grad_U = 2.0 * (z.T @ qgV)
            grad_V = (q * q).T @ g
            grad_W1 = z.T @ g
            grad_b = g.sum(0)

            grad_W1 += L2 * W1
            grad_U += L2 * U
            grad_V += L2 * V

            grads = [grad_W1, grad_b, grad_U, grad_V]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    T_lin = np.zeros((d, 256, C), np.float32)
    T_quad = np.zeros((d, 256, R), np.float32)
    for j in range(d):
        e = enc[j][:, None]
        T_lin[j] = e @ W1[j:j+1, :]
        T_quad[j] = e @ U[j:j+1, :]

    magic = 0x51554144
    out = struct.pack("<4i", magic, d, R, C)
    out += T_lin.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += T_quad.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], R = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * C + C + (long)d * 256 * R + (long)R * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T_lin = (const float *)(hd + 4);
    const float *b = T_lin + (long)d * 256 * C;
    const float *T_quad = b + C;
    const float *V = T_quad + (long)d * 256 * R;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *q = malloc(sizeof(float) * R);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int r = 0; r < R; r++) q[r] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *tlin = T_lin + ((long)j * 256 + xi[j]) * C;
            const float *tquad = T_quad + ((long)j * 256 + xi[j]) * R;
            for (int c = 0; c < C; c++) acc[c] += tlin[c];
            for (int r = 0; r < R; r++) q[r] += tquad[r];
        }
        for (int r = 0; r < R; r++) {
            float qr = q[r];
            float qr2 = qr * qr;
            const float *v = V + (long)r * C;
            for (int c = 0; c < C; c++) acc[c] += qr2 * v[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```