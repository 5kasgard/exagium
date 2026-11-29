```hypothesis
A degree-2 polynomial feature expansion with ridge regression captures pixel interactions crucial for digit recognition while remaining a linear model. The deterministic closed-form training (with lambda chosen on the 20% tuning split) is fast and uses no randomness. Expected to beat label-linear (0.9613) and approach label-mlp16 (0.9770) with moderate CPU cost. Failure if dev accuracy < 0.96.
```

```python
import json, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def poly_features(X_norm):
    """X_norm: n x 64 float32. Return n x 2145 float32 (including bias)."""
    n, d = X_norm.shape
    assert d == 64
    num_poly = d * (d + 1) // 2  # 2080
    num_feat = d + num_poly + 1  # 64 + 2080 + 1 = 2145
    Phi = np.empty((n, num_feat), dtype=np.float32)
    Phi[:, :d] = X_norm
    idx = d
    for i in range(d):
        for j in range(i, d):
            Phi[:, idx] = X_norm[:, i] * X_norm[:, j]
            idx += 1
    Phi[:, -1] = 1.0  # bias
    return Phi

def ridge_fit(Phi, Y, lam):
    """Phi: n x p, Y: n x C (one-hot). Return W: p x C."""
    p = Phi.shape[1]
    A = Phi.T @ Phi
    A.flat[::p+1] += lam
    B = Phi.T @ Y
    W = np.linalg.solve(A.astype(np.float64), B.astype(np.float64)).astype(np.float32)
    return W

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X_bytes[:split], y[:split]
    X_tune, y_tune = X_bytes[split:], y[split:]
    
    # Normalize on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_train_norm = (X_train.astype(np.float32) - mean) / std
    X_tune_norm = (X_tune.astype(np.float32) - mean) / std
    
    # Build polynomial features
    Phi_train = poly_features(X_train_norm)
    Phi_tune = poly_features(X_tune_norm)
    
    # One-hot encode labels
    Y_train = np.zeros((len(y_train), C), dtype=np.float32)
    Y_train[np.arange(len(y_train)), y_train] = 1.0
    Y_tune = np.zeros((len(y_tune), C), dtype=np.float32)
    Y_tune[np.arange(len(y_tune)), y_tune] = 1.0
    
    # Hyperparameter search
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    best_lam = lambdas[0]
    best_acc = -1.0
    for lam in lambdas:
        W = ridge_fit(Phi_train, Y_train, lam)
        scores = Phi_tune @ W
        preds = np.argmax(scores, axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_lam = lam
    
    # Retrain on all data with best lambda
    mean_all = X_bytes.mean(axis=0).astype(np.float32)
    std_all = X_bytes.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_norm = (X_bytes.astype(np.float32) - mean_all) / std_all
    Phi_all = poly_features(X_all_norm)
    Y_all = np.zeros((n, C), dtype=np.float32)
    Y_all[np.arange(n), y] = 1.0
    W_final = ridge_fit(Phi_all, Y_all, best_lam)
    
    # Save weights.bin
    magic = 0x504F4C32  # "POL2"
    num_feat = Phi_all.shape[1]  # 2145
    out = struct.pack('<4i', magic, d, num_feat, C)
    out += mean_all.astype('<f4').tobytes()
    out += std_all.astype('<f4').tobytes()
    out += W_final.astype('<f4').tobytes()  # row-major: num_feat x C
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x504F4C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], num_feat = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * num_feat * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(wb + 16);
    float *std = (float *)(wb + 16 + 4 * d);
    float *W = (float *)(wb + 16 + 8 * d); // row-major: num_feat x C
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * num_feat);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        int idx = d;
        for (int i1 = 0; i1 < d; i1++) {
            for (int i2 = i1; i2 < d; i2++) {
                feat[idx] = feat[i1] * feat[i2];
                idx++;
            }
        }
        feat[num_feat - 1] = 1.0f;
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int f = 0; f < num_feat; f++) {
                sum += feat[f] * W[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```