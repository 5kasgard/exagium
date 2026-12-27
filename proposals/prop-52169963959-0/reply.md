```hypothesis
Family: label-rff-ridge — kernel ridge regression with Random Fourier Features (Rahimi & Recht 2007).
Why: optdigits is small and smooth; an RBF-kernel classifier is near the ceiling for this data (~0.98),
and RFF approximates it with a fixed R=128 cos-features map, so inference is two small matrix-vector
products (~128*64 mults + 128 cosf + 128*10 dot) — far cheaper per item than GBDT's tree walks.
gamma/lambda are chosen on the tuning split (last 20% of train.in), then refit on all of train by a
deterministic closed-form 128x128 solve (byte-identical across runs; seeded rng, no threading).
Failure signal: if tuned dev accuracy lands below ~0.979 (label-gbdt) or not clearly above
label-linear at similar cost, the RFF approximation is too coarse for R=128 and the family fails.
```

```python
"""label-rff-ridge: kernel ridge regression with Random Fourier Features (Rahimi & Recht 2007).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic seed 1, single thread, closed-form fit)
gamma and lambda are selected on the tuning split (last 20% of train.in in file order), then the model
is refit on all of train. Weights format: int32 magic 0x31524652, d, R, C; then float32 mu[d], sd[d],
omega[R*d], phase[R], W[R*C], bias[C]. Feature: z_r = cos(omega_r . (x-mu)/sd + phase_r), classifier
score_c = sum_r W[r,c] z_r + bias[c]. The sqrt(2/R) RFF scaling is folded into W at train time."""
import json, struct, sys

import numpy as np

MAGIC = 0x31524652  # "RFR1"
R = 128
SEED = 1
GAMMAS = [0.01, 0.03, 0.1, 0.3, 1.0]
LAMBDAS = [0.01, 0.1, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(X, y, C, gam, lam):
    """Closed-form RFF ridge; deterministic given X, y, gam, lam (fresh seeded rng per call)."""
    n, d = X.shape
    rng = np.random.default_rng(SEED)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0.0] = 1.0
    Xs = (X - mu) / sd
    om = rng.normal(0.0, np.sqrt(2.0 * gam), (R, d))
    ph = rng.uniform(0.0, 2.0 * np.pi, R)
    Z = np.cos(Xs @ om.T + ph)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    bias = Y.mean(axis=0)
    A = Z.T @ Z + lam * np.eye(R)
    W = np.linalg.solve(A, Z.T @ (Y - bias))  # sqrt(2/R) folded in below
    W *= np.sqrt(2.0 / R)
    return mu, sd, om, ph, W, bias


def predict(mu, sd, om, ph, W, bias, X):
    Z = np.cos(((X - mu) / sd) @ om.T + ph)
    return np.argmax(Z @ W + bias, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    assert X.shape[0] == n

    # tuning split: last 20% of train.in in file order
    cut = n - max(1, n // 5)
    Xt, yt, Xv, yv = X[:cut], y[:cut], X[cut:], y[cut:]

    best, best_acc = None, -1.0
    for gam in GAMMAS:
        for lam in LAMBDAS:
            p = fit(Xt, yt, C, gam, lam)
            acc = float((predict(*p, Xv) == yv).mean())
            if acc > best_acc:  # strict: ties keep the earlier (smaller gam, lam)
                best_acc, best = acc, (gam, lam)
    gam, lam = best

    mu, sd, om, ph, W, bias = fit(X, y, C, gam, lam)  # refit on all of train
    out = struct.pack("<4i", MAGIC, d, R, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += om.astype("<f4").tobytes() + ph.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff-ridge inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x31524652, d, R, C; float32 mu[d], sd[d], omega[R*d], phase[R], W[R*C], bias[C].
 * score_c = bias[c] + sum_r W[r,c] * cosf(phase[r] + dot(omega_r, (x-mu)/sd)). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, R, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&R, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x31524652 || d < 1 || R < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * (2L * d + (long)R * d + R + (long)R * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + d, *om = sd + d, *ph = om + (long)R * d;
    const float *W = ph + R, *bias = W + (long)R * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * R);
    if (!z) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int r = 0; r < R; r++) {
            double acc = ph[r];
            const float *o = om + (long)r * d;
            for (int j = 0; j < d; j++) acc += (double)o[j] * ((double)xi[j] - (double)mu[j]) / (double)sd[j];
            z[r] = (float)cos(acc);
        }
        unsigned char best = 0;
        double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = bias[c];
            for (int r = 0; r < R; r++) s += (double)W[(long)r * C + c] * z[r];
            if (s > bs) { bs = s; best = (unsigned char)c; }
        }
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```