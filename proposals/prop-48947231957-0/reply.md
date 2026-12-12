```hypothesis
Family: label-fm (factorization machine with per-class latent vectors).
Why: Optdigits pixels have local interactions (strokes); FM captures pairwise feature interactions at O(d*k) cost, richer than linear but lighter than MLP.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or CPU cost ≥ label-linear's 5058 Ir/item.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # Normalization stats on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X_part):
        return (X_part.astype(np.float32) - mean) / std

    X_train_n = normalize(X_train)
    X_tune_n = normalize(X_tune)

    best_acc = -1.0
    best_params = None

    # Small grid search on tuning split
    for k in [2, 4, 8]:
        for lr in [0.01, 0.05]:
            for L2 in [1e-4, 1e-3]:
                rng = np.random.default_rng(SEED)
                w0 = np.zeros(C, np.float32)
                w = (rng.normal(0, 0.01, (d, C)) * math.sqrt(2.0 / d)).astype(np.float32)
                v = (rng.normal(0, 0.01, (d, C, k)) * math.sqrt(2.0 / (d * k))).astype(np.float32)

                m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
                m_w, v_w = np.zeros_like(w), np.zeros_like(w)
                m_v, v_v = np.zeros_like(v), np.zeros_like(v)
                t = 0

                epochs = 50
                batch = 64
                beta1, beta2 = 0.9, 0.999
                eps = 1e-8

                for _ in range(epochs):
                    order = rng.permutation(len(X_train_n))
                    for s in range(0, len(X_train_n), batch):
                        idx = order[s:s + batch]
                        x = X_train_n[idx]
                        yb = y_train[idx]
                        B = x.shape[0]

                        linear = w0 + x @ w
                        s_val = np.einsum('bi,dck->bck', x, v)
                        sq_val = np.einsum('bi,dck->bck', x**2, v**2)
                        inter = 0.5 * np.sum(s_val**2 - sq_val, axis=2)
                        scores = linear + inter

                        max_s = scores.max(axis=1, keepdims=True)
                        exp_s = np.exp(scores - max_s)
                        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
                        probs[np.arange(B), yb] -= 1.0
                        probs /= B

                        grad_w0 = probs.sum(axis=0) + L2 * w0
                        grad_w = x.T @ probs + L2 * w
                        sum_x2 = (x**2).sum(axis=0)
                        term1 = np.einsum('bi,bck->dck', x, s_val)
                        term2 = v * sum_x2[:, None, None]
                        grad_v = term1 - term2 + L2 * v

                        t += 1
                        for param, grad, m, v_adam in [(w0, grad_w0, m_w0, v_w0),
                                                       (w, grad_w, m_w, v_w),
                                                       (v, grad_v, m_v, v_v)]:
                            m *= beta1; m += (1 - beta1) * grad
                            v_adam *= beta2; v_adam += (1 - beta2) * grad * grad
                            m_hat = m / (1 - beta1 ** t)
                            v_hat = v_adam / (1 - beta2 ** t)
                            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

                # Evaluate on tuning split
                linear_t = w0 + X_tune_n @ w
                s_t = np.einsum('bi,dck->bck', X_tune_n, v)
                sq_t = np.einsum('bi,dck->bck', X_tune_n**2, v**2)
                inter_t = 0.5 * np.sum(s_t**2 - sq_t, axis=2)
                scores_t = linear_t + inter_t
                preds = np.argmax(scores_t, axis=1)
                acc = (preds == y_tune).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, L2)

    # Retrain on full data with best hyperparameters
    k, lr, L2 = best_params
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = (X.astype(np.float32) - mean_full) / std_full

    rng = np.random.default_rng(SEED)
    w0 = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, C, k)) * math.sqrt(2.0 / (d * k))).astype(np.float32)

    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    epochs = 50
    batch = 64
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for _ in range(epochs):
        order = rng.permutation(len(X_full_n))
        for s in range(0, len(X_full_n), batch):
            idx = order[s:s + batch]
            x = X_full_n[idx]
            yb = y[idx]
            B = x.shape[0]

            linear = w0 + x @ w
            s_val = np.einsum('bi,dck->bck', x, v)
            sq_val = np.einsum('bi,dck->bck', x**2, v**2)
            inter = 0.5 * np.sum(s_val**2 - sq_val, axis=2)
            scores = linear + inter

            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            grad_w0 = probs.sum(axis=0) + L2 * w0
            grad_w = x.T @ probs + L2 * w
            sum_x2 = (x**2).sum(axis=0)
            term1 = np.einsum('bi,bck->dck', x, s_val)
            term2 = v * sum_x2[:, None, None]
            grad_v = term1 - term2 + L2 * v

            t += 1
            for param, grad, m, v_adam in [(w0, grad_w0, m_w0, v_w0),
                                           (w, grad_w, m_w, v_w),
                                           (v, grad_v, m_v, v_v)]:
                m *= beta1; m += (1 - beta1) * grad
                v_adam *= beta2; v_adam += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v_adam / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights: magic, d, C, k, then w0[C], w[d*C], mean[d], std[d], v[d*C*k]
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, C, k)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = (long)C * (1 + d + d * k) + 2 * d;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w0 = (const float *)(hd + 4);
    const float *w = w0 + C;
    const float *mean = w + (long)d * C;
    const float *std = mean + d;
    const float *v = std + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * k);
    float *sq = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = w0[c];
        for (int j = 0; j < d; j++) {
            float xj = (xi[j] - mean[j]) / std[j];
            for (int c = 0; c < C; c++) scores[c] += w[(long)j * C + c] * xj;
        }
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < k; kk++) { s[kk] = 0.0f; sq[kk] = 0.0f; }
            for (int j = 0; j < d; j++) {
                float xj = (xi[j] - mean[j]) / std[j];
                const float *v_ptr = v + ((long)j * C + c) * k;
                for (int kk = 0; kk < k; kk++) {
                    float vv = v_ptr[kk];
                    s[kk] += vv * xj;
                    sq[kk] += vv * vv * xj * xj;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < k; kk++) inter += s[kk] * s[kk] - sq[kk];
            scores[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```