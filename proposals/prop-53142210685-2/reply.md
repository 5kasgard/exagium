```hypothesis
We propose label-nystrom: a Nyström approximation of an RBF kernel with kernel ridge regression. A fixed seed selects m landmarks from the training set; hyperparameters (m, gamma) are chosen on the last 20% tuning split. Inference computes RBF kernels to landmarks and a linear combination per class. This should exceed label-gbdt's 0.9791 accuracy at lower cost (≈15k instructions/item for m=200). Failure if dev accuracy ≤0.9791 or instructions >41743.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def rbf_kernel(X, Y, gamma):
    # X: n x d, Y: m x d -> n x m
    XX = np.sum(X * X, axis=1, dtype=np.float32)[:, None]
    YY = np.sum(Y * Y, axis=1, dtype=np.float32)[None, :]
    XY = X @ Y.T
    D2 = XX + YY - 2.0 * XY
    np.maximum(D2, 0.0, out=D2)  # numerical safety
    return np.exp(-gamma * D2, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]
    n_train = X_train.shape[0]

    best_acc = -1.0
    best_m = 200
    best_gamma = 0.1
    best_landmarks = None
    best_coeffs = None

    rng = np.random.default_rng(SEED)
    for m in [100, 200, 300]:
        if m > n_train:
            continue
        landmark_idx = rng.choice(n_train, size=m, replace=False)
        landmarks = X_train[landmark_idx].astype(np.float32)
        for gamma in [0.01, 0.1, 1.0]:
            K_train = rbf_kernel(X_train.astype(np.float32), landmarks, gamma)
            lambda_reg = 1e-3
            KTK = K_train.T @ K_train
            KTK_reg = KTK + lambda_reg * np.eye(m, dtype=np.float32)
            coeffs = np.zeros((m, C), dtype=np.float32)
            for c in range(C):
                yc = (y_train == c).astype(np.float32)
                rhs = K_train.T @ yc
                alpha = np.linalg.solve(KTK_reg, rhs)
                coeffs[:, c] = alpha
            K_tune = rbf_kernel(X_tune.astype(np.float32), landmarks, gamma)
            scores = K_tune @ coeffs
            preds = np.argmax(scores, axis=1)
            acc = np.mean(preds == y_tune)
            if acc > best_acc:
                best_acc = acc
                best_m = m
                best_gamma = gamma
                best_landmarks = landmarks.copy()
                best_coeffs = coeffs.copy()
    print(f"Best tuning acc: {best_acc:.4f}, m={best_m}, gamma={best_gamma}", file=sys.stderr)

    # Retrain on full data
    rng = np.random.default_rng(SEED)
    landmark_idx = rng.choice(n, size=best_m, replace=False)
    landmarks = X_all[landmark_idx].astype(np.float32)
    K_full = rbf_kernel(X_all.astype(np.float32), landmarks, best_gamma)
    lambda_reg = 1e-3
    KTK = K_full.T @ K_full
    KTK_reg = KTK + lambda_reg * np.eye(best_m, dtype=np.float32)
    coeffs = np.zeros((best_m, C), dtype=np.float32)
    for c in range(C):
        yc = (y_all == c).astype(np.float32)
        rhs = K_full.T @ yc
        alpha = np.linalg.solve(KTK_reg, rhs)
        coeffs[:, c] = alpha

    # Write weights: magic, d, m, C, gamma, landmarks (uint8), coeffs (float32)
    magic = 0x4E595331  # NYST1
    out = struct.pack("<4i", magic, d, best_m, C)
    out += struct.pack("<f", best_gamma)
    out += X_all[landmark_idx].astype(np.uint8).tobytes()  # original uint8 landmarks
    out += coeffs.astype(np.float32).tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    const unsigned char *ptr = wb;
    uint32_t magic = ptr[0] | ptr[1] << 8 | ptr[2] << 16 | ptr[3] << 24;
    if (magic != 0x4E595331) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = ptr[4] | ptr[5] << 8 | ptr[6] << 16 | ptr[7] << 24;
    int m = ptr[8] | ptr[9] << 8 | ptr[10] << 16 | ptr[11] << 24;
    int C = ptr[12] | ptr[13] << 8 | ptr[14] << 16 | ptr[15] << 24;
    float gamma; memcpy(&gamma, ptr + 16, 4);
    if (C < 1 || C > 256 || d != 64 || m <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    unsigned char *landmarks = (unsigned char *)(ptr + 20);
    float *coeffs = (float *)(ptr + 20 + (long)m * d);
    long expected = 20 + (long)m * d + (long)m * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *kernels = malloc(m * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < m; j++) {
            const unsigned char *lm = landmarks + (long)j * d;
            float sum = 0.0f;
            for (int l = 0; l < d; l++) {
                float diff = (float)xi[l] - (float)lm[l];
                sum += diff * diff;
            }
            kernels[j] = expf(-gamma * sum);
        }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < m; j++) {
            float k = kernels[j];
            const float *coeff = coeffs + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += k * coeff[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```