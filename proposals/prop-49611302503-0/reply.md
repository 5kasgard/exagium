```hypothesis
Family: label-lda (regularized Linear Discriminant Analysis). LDA shares a covariance matrix across classes, yielding a linear classifier that is optimal under Gaussian assumptions. On small, low-dimensional datasets like optdigits (64 features, 2867 samples) it often outperforms logistic regression. With ridge regularization tuned on the last 20% of training data, it should match or exceed label-linear's 0.9613 accuracy while being extremely fast at inference (10 dot products of length 64). Failure to beat label-linear would suggest the pixel counts deviate too far from Gaussian.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LAMBDA_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]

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
    np.random.seed(SEED)
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    classes = np.arange(C)
    best_lambda = LAMBDA_CANDIDATES[0]
    best_acc = -1.0
    for lam in LAMBDA_CANDIDATES:
        # class priors
        prior = np.zeros(C)
        for c in classes:
            prior[c] = np.sum(y_train == c)
        prior = prior / len(y_train)
        log_prior = np.log(prior + 1e-12)
        # class means
        mu = np.zeros((C, d), dtype=np.float64)
        for c in classes:
            mask = (y_train == c)
            if np.any(mask):
                mu[c] = X_train[mask].mean(axis=0)
        # pooled covariance
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in classes:
            mask = (y_train == c)
            if np.sum(mask) > 1:
                Xc = X_train[mask] - mu[c]
                Sigma += Xc.T @ Xc
        Sigma /= (len(y_train) - C)
        # regularize and invert
        Sigma_reg = Sigma + lam * np.eye(d)
        try:
            Sigma_inv = np.linalg.inv(Sigma_reg)
        except np.linalg.LinAlgError:
            continue
        # weights and biases
        W = np.zeros((C, d), dtype=np.float64)
        b = np.zeros(C, dtype=np.float64)
        for c in classes:
            W[c] = Sigma_inv @ mu[c]
            b[c] = -0.5 * mu[c] @ W[c] + log_prior[c]
        # evaluate on tuning set
        if len(X_tune) > 0:
            scores = X_tune.astype(np.float64) @ W.T + b
            pred = np.argmax(scores, axis=1)
            acc = np.mean(pred == y_tune)
        else:
            acc = 1.0
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam
    # retrain on all data
    prior_all = np.zeros(C)
    for c in classes:
        prior_all[c] = np.sum(y == c)
    prior_all = prior_all / len(y)
    log_prior_all = np.log(prior_all + 1e-12)
    mu_all = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        if np.any(mask):
            mu_all[c] = X[mask].mean(axis=0)
    Sigma_all = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        if np.sum(mask) > 1:
            Xc = X[mask] - mu_all[c]
            Sigma_all += Xc.T @ Xc
    Sigma_all /= (len(y) - C)
    Sigma_reg_all = Sigma_all + best_lambda * np.eye(d)
    Sigma_inv_all = np.linalg.inv(Sigma_reg_all)
    W_all = np.zeros((C, d), dtype=np.float64)
    b_all = np.zeros(C, dtype=np.float64)
    for c in classes:
        W_all[c] = Sigma_inv_all @ mu_all[c]
        b_all[c] = -0.5 * mu_all[c] @ W_all[c] + log_prior_all[c]
    # write weights.bin
    magic = 0x4C444101
    W_f32 = W_all.astype(np.float32)
    b_f32 = b_all.astype(np.float32)
    out = struct.pack("<4i", magic, d, C, 0)
    out += W_f32.tobytes()
    out += b_f32.tobytes()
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
    if (nw < 16 || hd[0] != 0x4C444101) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * C * d + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + (long)c * d;
            for (int j = 0; j < d; j++) {
                sum += xi[j] * w[j];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```