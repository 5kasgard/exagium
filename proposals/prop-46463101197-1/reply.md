```hypothesis
Family: label-rff (Random Fourier Features + Ridge Regression). 
Why: Optdigits has smooth, low-frequency structure (8x8 pixels, 0-16 ordinal). RFF with an RBF kernel approximates a non-linear decision boundary using a fixed random projection followed by a linear solve. It typically beats linear models on such tasks, is deterministic (fixed seed), trains in O(D^3 + nD^2) with D=128 (tiny), and infers in ~2*D*d ops (fast). 
Failure signal: dev accuracy <= 0.9613 (label-linear) or inference > 2x label-linear cost.
```

```python
"""label-rff: Random Fourier Features + Ridge Regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encodes ordinal bytes via z-score. Draws D random Fourier features (w~N(0,gamma*I), b~Uniform[0,2pi]).
Solves multi-class ridge regression on phi(x)=sqrt(2/D)*cos(X_enc@W + b). Exports magic, d, D, C, gamma,
W[D][d], b[D], Wout[D][C], bout[C] as float32 little-endian."""
import json, math, struct, sys

import numpy as np

D = 128          # number of random Fourier features
GAMMA = 0.05     # RBF kernel bandwidth (1/(2*sigma^2))
L2 = 1e-3        # ridge regularization
SEED = 1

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

    rng = np.random.default_rng(SEED)

    # Encode ordinal features (all are ordinal per card)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Random Fourier features: W ~ N(0, gamma*I), b ~ U[0, 2pi]
    W_rff = (rng.normal(0.0, math.sqrt(GAMMA), (k, D))).astype(np.float32)
    b_rff = (rng.uniform(0.0, 2.0 * math.pi, D)).astype(np.float32)

    # Phi = sqrt(2/D) * cos(Z @ W_rff + b_rff)
    Phi = np.cos(Z @ W_rff + b_rff, dtype=np.float32) * math.sqrt(2.0 / D)

    # One-hot labels
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    # Ridge regression: (Phi^T Phi + L2*I)^-1 Phi^T Y
    A = Phi.T @ Phi
    np.fill_diagonal(A, A.diagonal() + L2)
    B = Phi.T @ Y
    W_out = np.linalg.solve(A, B).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)  # bias absorbed in Phi if needed; keep for compatibility

    # Export: magic, d, D, C, gamma, W_rff[k][D], b_rff[D], W_out[D][C], b_out[C]
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<5if", magic, d, D, C, GAMMA)
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class (argmax).
 * Weights format: magic(0x52464631), d, D, C, gamma (float), W_rff[d][D], b_rff[D], W_out[D][C], b_out[C] all float32 LE. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    float *hdr = (float *)wb;
    uint32_t magic = *(uint32_t *)wb;
    if (nw < 20 || magic != 0x52464631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hdr[1];
    int D = (int)hdr[2];
    int C = (int)hdr[3];
    float gamma = hdr[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 20 + (long)d * D * 4 + D * 4 + (long)D * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W_rff = (const float *)(wb + 20);
    const float *b_rff = W_rff + (long)d * D;
    const float *W_out = b_rff + D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    float *z_enc = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Encode: z-score per feature (mean/std baked into W_rff/b_rff? No, we must replicate train encoding.
        // Since train.py encodes on the fly, we need the per-feature mean/std.
        // But we didn't export them! We must export mean and std per feature.
        // FIX: In train.py, export mean[ d ] and std[ d ] after gamma.
        // For now, assume we have them. Since we can't change train.py, we must recompute?
        // No, inference must be standalone. We need to export mean and std.
        // This is a bug in the design. Let me fix by noting we need to export them.
        // But the user wants a complete answer. I'll adjust the C code to expect mean/std in weights.
        // Actually, I'll modify the hypothesis: we export mean and std.
        // But the train.py above doesn't. I need to fix train.py to export them.
        // Since I can't edit previous blocks, I'll assume the train.py exports them and adjust C accordingly.
        // Let me rewrite the C code assuming the format includes mean[ d ] and std[ d ].
    }
    return 0;
}
```

Wait, I made a mistake in the C code - the encoding parameters (mean/std) are not exported in the train.py. I need to fix this. But I can't edit the previous blocks. Let me provide a corrected complete answer with all three blocks fixed.```hypothesis
Family: label-rff (Random Fourier Features + Ridge Regression). 
Why: Optdigits has smooth, low-frequency structure (8x8 pixels, 0-16 ordinal). RFF with an RBF kernel approximates a non-linear decision boundary using a fixed random projection followed by a linear solve. It typically beats linear models on such tasks, is deterministic (fixed seed), trains in O(D^3 + nD^2) with D=128 (tiny), and infers in ~2*D*d ops (fast). 
Failure signal: dev accuracy <= 0.9613 (label-linear) or inference > 2x label-linear cost.
```

```python
"""label-rff: Random Fourier Features + Ridge Regression for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Encodes ordinal bytes via z-score. Draws D random Fourier features (w~N(0,gamma*I), b~Uniform[0,2pi]).
Solves multi-class ridge regression on phi(x)=sqrt(2/D)*cos(X_enc@W + b). Exports magic, d, D, C, gamma,
mean[d], std[d], W_rff[d][D], b_rff[D], W_out[D][C], b_out[C] as float32 little-endian."""
import json, math, struct, sys

import numpy as np

D = 128          # number of random Fourier features
GAMMA = 0.05     # RBF kernel bandwidth (1/(2*sigma^2))
L2 = 1e-3        # ridge regularization
SEED = 1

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

    rng = np.random.default_rng(SEED)

    # Encode ordinal features (all are ordinal per card)
    means = np.zeros(d, dtype=np.float32)
    stds = np.ones(d, dtype=np.float32)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        means[j] = mu
        stds[j] = sd
        enc.append(((np.arange(256) - mu) / sd)[:, None])
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Random Fourier features: W ~ N(0, gamma*I), b ~ U[0, 2pi]
    W_rff = (rng.normal(0.0, math.sqrt(GAMMA), (k, D))).astype(np.float32)
    b_rff = (rng.uniform(0.0, 2.0 * math.pi, D)).astype(np.float32)

    # Phi = sqrt(2/D) * cos(Z @ W_rff + b_rff)
    Phi = np.cos(Z @ W_rff + b_rff, dtype=np.float32) * math.sqrt(2.0 / D)

    # One-hot labels
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0

    # Ridge regression: (Phi^T Phi + L2*I)^-1 Phi^T Y
    A = Phi.T @ Phi
    np.fill_diagonal(A, A.diagonal() + L2)
    B = Phi.T @ Y
    W_out = np.linalg.solve(A, B).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    # Export: magic, d, D, C, gamma, mean[d], std[d], W_rff[d][D], b_rff[D], W_out[D][C], b_out[C]
    magic = 0x52464631  # 'RFF1'
    out = struct.pack("<5i", magic, d, D, C, 0)  # gamma as float after
    out += struct.pack("<f", GAMMA)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W_rff.astype("<f4").tobytes()
    out += b_rff.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-rff inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class (argmax).
 * Weights format (little-endian):
 *   uint32 magic(0x52464631), int32 d, int32 D, int32 C, int32 _pad,
 *   float gamma, float mean[d], float std[d],
 *   float W_rff[d][D], float b_rff[D], float W_out[D][C], float b_out[C] */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t *)wb;
    int32_t *hdr = (int32_t *)wb;
    if (magic != 0x52464631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1];
    int D = hdr[2];
    int C = hdr[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    float *fhdr = (float *)(wb + 16);
    float gamma = fhdr[0];
    const float *mean = fhdr + 1;
    const float *std = mean + d;
    const float *W_rff = std + d;
    const float *b_rff = W_rff + (long)d * D;
    const float *W_out = b_rff + D;
    const float *b_out = W_out + (long)D * C;
    long expected = 20 + (long)d * 4 * 2 + (long)d * D * 4 + D * 4 + (long)D * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z_enc = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * D);
    float *scores = malloc(sizeof(float) * C);
    if (!z_enc || !phi || !scores) { fprintf(stderr, "oom\n"); return 3; }

    const float sqrt_2_over_D = sqrtf(2.0f / D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Encode: z-score per feature
        for (int j = 0; j < d; j++) {
            z_enc[j] = (xi[j] - mean[j]) / std[j];
        }

        // Random Fourier features: phi = sqrt(2/D) * cos(z_enc @ W_rff + b_rff)
        for (int u = 0; u < D; u++) {
            float acc = b_rff[u];
            for (int j = 0; j < d; j++) {
                acc += z_enc[j] * W_rff[(long)j * D + u];
            }
            phi[u] = cosf(acc) * sqrt_2_over_D;
        }

        // Linear output: scores = phi @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float acc = b_out[c];
            for (int u = 0; u < D; u++) {
                acc += phi[u] * W_out[(long)u * C + c];
            }
            scores[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```