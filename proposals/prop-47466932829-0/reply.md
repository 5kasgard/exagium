```hypothesis
Family: label-rff (Random Fourier Features approximating an RBF kernel).
Why: Optdigits is a classic kernel task where RBF SVMs reach ~98% accuracy. A linear model on 100-200 random Fourier features captures similar non-linearities at a fraction of the cost, with deterministic fixed projection and a single closed-form ridge regression. Inference is two dense matrix multiplies (D*d + D*C) with no branching, well under label-mlp16's instruction count.
Failure condition: Dev accuracy ≤ 0.961 (label-linear) or instructions/item > 2× label-linear (~10k Ir/item).
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
D_CHOICES = [50, 100, 150, 200, 300]
GAMMA_CHOICES = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
LAMBDA_CHOICES = [1e-4, 1e-3, 1e-2, 0.1, 1.0]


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
    n = X.shape[0]

    n_tune = n // 5
    n_train = n - n_tune
    X_train, y_train = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]

    best_acc = -1.0
    best_cfg = None

    for D in D_CHOICES:
        for gamma in GAMMA_CHOICES:
            rng_rff = np.random.default_rng(0xC0FFEE ^ (D << 16) ^ int(gamma * 10000))
            W_rff = rng_rff.normal(0, math.sqrt(2 * gamma), size=(D, d)).astype(np.float32)
            b_rff = rng_rff.uniform(0, 2 * math.pi, size=D).astype(np.float32)

            X_train_f = X_train.astype(np.float32)
            mean = X_train_f.mean(axis=0)
            std = X_train_f.std(axis=0)
            std[std == 0] = 1.0
            X_train_norm = (X_train_f - mean) / std

            Z_train = X_train_norm @ W_rff.T + b_rff
            Phi_train = np.cos(Z_train) * math.sqrt(2.0 / D)
            Phi_train_aug = np.hstack([Phi_train, np.ones((n_train, 1), dtype=np.float32)])

            Y_train = np.zeros((n_train, C), dtype=np.float32)
            Y_train[np.arange(n_train), y_train] = 1.0

            for lam in LAMBDA_CHOICES:
                A = Phi_train_aug.T @ Phi_train_aug
                reg = lam * np.eye(D + 1, dtype=np.float32)
                reg[-1, -1] = 0.0
                A += reg
                B = Phi_train_aug.T @ Y_train
                try:
                    V = np.linalg.solve(A, B)
                except np.linalg.LinAlgError:
                    continue

                X_tune_f = X_tune.astype(np.float32)
                X_tune_norm = (X_tune_f - mean) / std
                Z_tune = X_tune_norm @ W_rff.T + b_rff
                Phi_tune = np.cos(Z_tune) * math.sqrt(2.0 / D)
                Phi_tune_aug = np.hstack([Phi_tune, np.ones((n_tune, 1), dtype=np.float32)])
                scores = Phi_tune_aug @ V
                pred = scores.argmax(axis=1)
                acc = (pred == y_tune).mean()

                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (D, gamma, lam)

    print(f"Best config: D={best_cfg[0]}, gamma={best_cfg[1]}, lambda={best_cfg[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    D, gamma, lam = best_cfg
    rng_rff = np.random.default_rng(0xC0FFEE ^ (D << 16) ^ int(gamma * 10000))
    W_rff = rng_rff.normal(0, math.sqrt(2 * gamma), size=(D, d)).astype(np.float32)
    b_rff = rng_rff.uniform(0, 2 * math.pi, size=D).astype(np.float32)

    X_f = X.astype(np.float32)
    mean = X_f.mean(axis=0)
    std = X_f.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_f - mean) / std

    Z = X_norm @ W_rff.T + b_rff
    Phi = np.cos(Z) * math.sqrt(2.0 / D)
    Phi_aug = np.hstack([Phi, np.ones((n, 1), dtype=np.float32)])

    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    A = Phi_aug.T @ Phi_aug
    reg = lam * np.eye(D + 1, dtype=np.float32)
    reg[-1, -1] = 0.0
    A += reg
    B = Phi_aug.T @ Y
    V = np.linalg.solve(A, B)

    magic = 0x52464631
    out = struct.pack("<4i", magic, d, D, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d <= 0 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L*d*2 + 4L*D*d + 4L*D + 4L*(D+1)*C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *Wrff = std + d;
    const float *brff = Wrff + (long)D * d;
    const float *V = brff + D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * D);
    float *h = malloc(sizeof(float) * (D + 1));
    float *scores = malloc(sizeof(float) * C);

    float scale = sqrtf(2.0f / D);
    h[D] = 1.0f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int u = 0; u < D; u++) {
            float sum = 0.0f;
            const float *wrow = Wrff + (long)u * d;
            for (int j = 0; j < d; j++) {
                sum += wrow[j] * xnorm[j];
            }
            z[u] = sum + brff[u];
        }

        for (int u = 0; u < D; u++) {
            h[u] = cosf(z[u]) * scale;
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u <= D; u++) {
                sum += h[u] * V[(long)u * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(z); free(h); free(scores);
    if (x) free(x);
    return 0;
}
```