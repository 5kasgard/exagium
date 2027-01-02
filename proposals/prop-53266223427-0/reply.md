```hypothesis
Family: label-rbfn (Radial Basis Function Network).
Why: Optdigits pixels are low-dimensional and RBF networks with k-means centers are known to work well on this UCI dataset, capturing non-linear boundaries with a simple linear readout.
Failure indication: If dev accuracy <= 0.9791 (label-gbdt) or inference cost exceeds 41743 Ir/item, the model does not meet the goal.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K_CHOICES = [50, 100, 150]
GAMMA_CHOICES = [0.01, 0.1, 1.0]
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    idx = rng.choice(n, K, replace=False)
    centers = X[idx].copy()
    for _ in range(max_iter):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int64)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] == 0:
                new_centers[k] = X[rng.integers(n)]
                counts[k] = 1
        new_centers /= counts[:, None]
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
    return centers


def rbf_features(X, centers, gamma):
    n, d = X.shape
    K = centers.shape[0]
    X2 = np.sum(X * X, axis=1)
    C2 = np.sum(centers * centers, axis=1)
    XC = X @ centers.T
    dist2 = X2[:, None] + C2[None, :] - 2 * XC
    dist2 = np.maximum(dist2, 0.0)
    return np.exp(-gamma * dist2).astype(np.float32)


def train_linear(Z, y, C, rng):
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_scores = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_scores + L2 * W
            grad_b = grad_scores.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    scores = Z @ W + b
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X_all = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n_all = X_all.shape[0]
    d = X_all.shape[1]
    C = card["classes"]

    split_idx = int(n_all * 0.8)
    X_train, X_val = X_all[:split_idx], X_all[split_idx:]
    y_train, y_val = y_all[:split_idx], y_all[split_idx:]

    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def standardize(X):
        return (X.astype(np.float32) - mean) / std

    X_train_std = standardize(X_train)
    X_val_std = standardize(X_val)

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_K = None
    best_gamma = None
    best_centers = None
    best_W = None
    best_b = None

    for K in K_CHOICES:
        for gamma in GAMMA_CHOICES:
            centers = kmeans(X_train_std, K, rng)
            Z_train = rbf_features(X_train_std, centers, gamma)
            Z_val = rbf_features(X_val_std, centers, gamma)
            W, b = train_linear(Z_train, y_train, C, rng)
            acc = accuracy(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_gamma = gamma
                best_centers = centers
                best_W = W
                best_b = b
            print(f"K={K}, gamma={gamma}, val_acc={acc:.4f}")

    print(f"Best: K={best_K}, gamma={best_gamma}, acc={best_acc:.4f}")

    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0

    def standardize_full(X):
        return (X.astype(np.float32) - mean_full) / std_full

    X_all_std = standardize_full(X_all)
    centers_full = kmeans(X_all_std, best_K, rng)
    Z_all = rbf_features(X_all_std, centers_full, best_gamma)
    W_full, b_full = train_linear(Z_all, y_all, C, rng)

    magic = 0x4E464252  # 'RBFN'
    out = struct.pack("<I", magic)
    out += struct.pack("<i", best_K)
    out += struct.pack("<f", best_gamma)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += centers_full.astype("<f4").tobytes()
    out += W_full.astype("<f4").tobytes()
    out += b_full.astype("<f4").tobytes()

    with open(weights_out, "wb") as f:
        f.write(out)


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
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x4E464252) { fprintf(stderr, "bad magic\n"); return 3; }
    if (nw < 4 + 4 + 4 + 64*4 + 64*4) { fprintf(stderr, "weights too small for header\n"); return 3; }

    int32_t K = *(int32_t*)(wb + 4);
    float gamma = *(float*)(wb + 8);
    float *mean = (float*)(wb + 12);
    float *std = (float*)(wb + 12 + 64*4);
    float *centers = (float*)(wb + 12 + 128*4);
    float *W = centers + (long)K * 64;
    float *b = W + (long)K * 10;

    long expected = 4 + 4 + 4 + 64*4 + 64*4 + (long)K * 64 * 4 + (long)K * 10 * 4 + 10 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    if (K <= 0 || K > 10000) { fprintf(stderr, "bad K\n"); return 3; }

    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * 10);
    float *std_input = malloc(sizeof(float) * 64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int j = 0; j < 64; j++) {
            std_input[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *center = centers + (long)c * 64;
            for (int j = 0; j < 64; j++) {
                float diff = std_input[j] - center[j];
                dist2 += diff * diff;
            }
            rbf[c] = expf(-gamma * dist2);
        }

        for (int cls = 0; cls < 10; cls++) {
            float sum = b[cls];
            for (int c = 0; c < K; c++) {
                sum += rbf[c] * W[(long)c * 10 + cls];
            }
            scores[cls] = sum;
        }

        unsigned char best = 0;
        for (int cls = 1; cls < 10; cls++) {
            if (scores[cls] > scores[best]) best = (unsigned char)cls;
        }
        put_rec(stdout, &best, 1);
    }

    free(rbf);
    free(scores);
    free(std_input);
    free(wb);
    if (xb) free(xb);
    return 0;
}
```