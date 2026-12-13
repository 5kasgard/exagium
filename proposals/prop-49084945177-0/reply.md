```hypothesis
Family: label-rbf (Random-center RBF network). 8x8 digit images have local spatial structure that linear models miss; an RBF layer with centers subsampled from training data provides non-linear features with only a few hundred multiply-adds per item. Fixed seed for center selection and deterministic ridge regression ensure reproducibility. Expected dev accuracy >0.97 at ~3-4× linear cost. If dev accuracy ≤0.965 the family does not justify its extra cost over label-linear.
```
```python
"""label-rbf: RBF network with centers randomly subsampled from training data.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic 0x52424631 ('RBF1')
  int32  d (input dim), M (num centers), C (classes)
  float32 gamma
  float32 mean[d], std[d]
  float32 centers[M][d]
  float32 W[M][C]   (output weights)
  float32 bias[C]
"""
import json, struct, sys

import numpy as np

SEED = 12345
M = 32               # number of RBF centers
GAMMA = 0.1          # RBF width parameter
LAMBDA = 1e-4        # ridge regularization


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
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Z-score per pixel
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    # Select M centers from training data (without replacement)
    center_idx = rng.choice(N, size=M, replace=False)
    centers = Z[center_idx].copy()                 # (M, d) float32

    # Compute RBF features for all training data: Phi[n, m] = exp(-gamma * ||Z[n] - centers[m]||^2)
    # Efficient: ||Z - c||^2 = ||Z||^2 + ||c||^2 - 2 Z·c
    Z_norm = (Z * Z).sum(axis=1, keepdims=True)          # (N, 1)
    C_norm = (centers * centers).sum(axis=1, keepdims=True).T  # (1, M)
    Phi = Z_norm + C_norm - 2.0 * (Z @ centers.T)         # (N, M)
    Phi = np.exp(-GAMMA * Phi, dtype=np.float32)          # (N, M)

    # Add bias column
    Phi_bias = np.hstack([Phi, np.ones((N, 1), dtype=np.float32)])   # (N, M+1)

    # One-hot labels
    Y = np.zeros((N, C), dtype=np.float32)
    Y[np.arange(N), y] = 1.0

    # Ridge regression: solve (Phi_bias^T Phi_bias + lambda I) W = Phi_bias^T Y
    A = Phi_bias.T @ Phi_bias
    A[np.diag_indices_from(A)] += LAMBDA
    B = Phi_bias.T @ Y
    W_full = np.linalg.solve(A, B)            # (M+1, C)
    W = W_full[:M].astype(np.float32)         # (M, C)
    bias = W_full[M].astype(np.float32)       # (C,)

    # Pack weights
    magic = 0x52424631
    header = struct.pack("<4i", magic, d, M, C)
    gamma_b = struct.pack("<f", GAMMA)
    mean_b = mean.astype(np.float32).tobytes()
    std_b = std.astype(np.float32).tobytes()
    centers_b = centers.astype(np.float32).tobytes()
    W_b = W.astype(np.float32).tobytes()
    bias_b = bias.astype(np.float32).tobytes()

    out = header + gamma_b + mean_b + std_b + centers_b + W_b + bias_b
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output record: 1 byte (class index).
 * Weights format matches train.py. Validates file size and record lengths.
 */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }

    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    int d = hd[1], M = hd[2], C = hd[3];
    if (d != 64 || C != 10 || M <= 0 || M > 1024) { fprintf(stderr, "bad weights dims\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    float gamma = *ptr++;
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *centers = ptr; ptr += (long)M * d;
    const float *W = ptr; ptr += (long)M * C;
    const float *bias = ptr; ptr += C;

    long expected = 16 + 4L * (1 + d + d + (long)M * d + (long)M * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score input
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        // RBF features: phi[m] = exp(-gamma * ||z - centers[m]||^2)
        for (int m = 0; m < M; m++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)m * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - c[j];
                dist2 += diff * diff;
            }
            phi[m] = expf(-gamma * dist2);
        }

        // Linear output
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int m = 0; m < M; m++) {
            float fm = phi[m];
            const float *wm = W + (long)m * C;
            for (int c = 0; c < C; c++) scores[c] += fm * wm[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(z); free(phi); free(scores);
    if (x) free(x);
    free(wb);
    return 0;
}
```