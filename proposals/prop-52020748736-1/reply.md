```hypothesis
Family: label-rff — kernel ridge classification with random Fourier features (Rahimi & Recht 2007).
The Gaussian-kernel RBF solution is near the top of what's reachable on optdigits (digit classes are
smooth blobs in pixel space), but exact kernel machines cost O(#train) per item. RFF approximates the
kernel with D random cosines, turning inference into a fixed D*x-dim dot + D*cos + D*C matvec — far
cheaper than kNN's 2.2M Ir/item and comparable to or below gbdt. Training is a closed-form ridge solve:
fully deterministic, no epochs, no early stopping, trivially byte-reproducible. Hyperparameters
(gamma bandwidth, lambda) are chosen on the card's tuning split (last 20% of train.in), then refit on
all of train. With D=384 features I expect ~0.975-0.985 dev accuracy at <35k Ir/item, i.e. matching
label-gbdt's 0.9791 at lower cost. Failure mode: RFF variance with only 384 features blurs the
decision boundaries and dev accuracy lands below ~0.97; that result would show the approximation,
not the kernel idea, is the bottleneck.
```

```python
"""label-rff: Gaussian-kernel ridge classifier via random Fourier features (Rahimi & Recht 2007).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features phi(x) = sqrt(2/D) * cos(W z + b), z = pixel/16, w ~ N(0, 2*gamma I), b ~ U(0, 2*pi).
Closed-form ridge on one-hot targets: alpha = (Phi^T Phi + lambda I)^-1 Phi^T Y, bias = Y.mean - mu^T alpha.
gamma, lambda chosen on the tuning split (last 20% of train.in, file order), then refit on all of train.
Weights: int32 magic 0x31464652 ('RFF1'), d, C, D; float32 Ws[D][d] (already scaled by 1/16), b[D],
A[D][C] (already scaled by sqrt(2/D)), bias[C]. Score_c = sum_f cos(dot(x,Ws[f])+b[f]) * A[f][c] + bias[c].
"""
import json, struct, sys

import numpy as np

D = 384
GAMMAS = [0.03125, 0.0625, 0.125, 0.25, 0.5]
LAMBDAS = [1e-2, 1e-1, 1.0]
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fit(Xz, Y, gamma, lam, rng):
    W = rng.normal(0.0, np.sqrt(2.0 * gamma), (D, Xz.shape[1]))
    b = rng.uniform(0.0, 2.0 * np.pi, D)
    Phi = np.cos(Xz @ W.T + b) * np.sqrt(2.0 / D)
    G = Phi.T @ Phi + lam * np.eye(D)
    alpha = np.linalg.solve(G, Phi.T @ Y)
    mu = Phi.mean(axis=0)
    bias = Y.mean(axis=0) - mu @ alpha
    return W, b, alpha, bias


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xz = X.astype(np.float64) / 16.0
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0

    # tuning split: last 20% of train.in in file order
    cut = n - n // 5
    Xtr, Ytr, Xva, yva = Xz[:cut], Y[:cut], Xz[cut:], y[cut:]
    best, best_acc = (GAMMAS[0], LAMBDAS[0]), -1.0
    for gamma in GAMMAS:
        for lam in LAMBDAS:
            W, b, alpha, bias = fit(Xtr, Ytr, gamma, lam, np.random.default_rng(SEED))
            s = np.cos(Xva @ W.T + b) * np.sqrt(2.0 / D) @ alpha + bias
            acc = float((s.argmax(axis=1) == yva).mean())
            if acc > best_acc:
                best_acc, best = acc, (gamma, lam)
    gamma, lam = best

    # refit on all of train with the chosen settings
    W, b, alpha, bias = fit(Xz, Y, gamma, lam, np.random.default_rng(SEED))
    A = (alpha * np.sqrt(2.0 / D)).astype(np.float32)
    Ws = (W / 16.0).astype(np.float32)  # fold the /16 input scaling into W
    out = (struct.pack("<4i", 0x31464652, d, C, D)
           + Ws.astype("<f4").tobytes() + b.astype("<f4").tobytes()
           + A.astype("<f4").tobytes() + bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rff: random Fourier features kernel ridge, ./infer weights.bin in.rec N
 * Each input record is d bytes (raw pixel counts 0..16); output is one byte, the argmax class
 * (first max wins). Format (see train.py): int32 magic 0x31464652, d, C, D; float32 Ws[D][d],
 * b[D], A[D][C], bias[C]. score_c = sum_f cos(dot(x,Ws[f]) + b[f]) * A[f][c] + bias[c]. */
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
    if (nw < 16 || hd[0] != 0x31464652) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d < 1 || C < 1 || C > 256 || D < 1 ||
        nw != 16 + 4L * ((long)D * d + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 4), *b = W + (long)D * d;
    const float *A = b + D, *bias = A + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * D);
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int f = 0; f < D; f++) {
            const float *wf = W + (long)f * d;
            float s = 0.0f;
            for (int j = 0; j < d; j++) s += (float)xi[j] * wf[j];
            phi[f] = cosf(s + b[f]);
        }
        for (int c = 0; c < C; c++) sc[c] = bias[c];
        for (int f = 0; f < D; f++) {
            float pf = phi[f];
            const float *af = A + (long)f * C;
            for (int c = 0; c < C; c++) sc[c] += pf * af[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```