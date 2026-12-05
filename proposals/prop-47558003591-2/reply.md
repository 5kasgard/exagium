```hypothesis
We propose a Factorization Machine (FM) family for tabular classification. FMs capture pairwise feature interactions via low-rank latent vectors, which are crucial for the Adult dataset where interactions (e.g., education × occupation) are known to be predictive. With a small latent dimension (k=8), the model adds only ~32K parameters over the linear baseline, keeping inference fast (O(d²k) per item). We expect it to beat label-linear (0.8524) and approach label-mlp16 (0.8591) at similar or lower CPU cost. If dev accuracy does not exceed 0.855, the family does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in)
GRID = [
    {"k": 4, "lr": 0.01, "epochs": 20, "batch": 256},
    {"k": 8, "lr": 0.01, "epochs": 20, "batch": 256},
    {"k": 8, "lr": 0.003, "epochs": 30, "batch": 256},
    {"k": 16, "lr": 0.003, "epochs": 30, "batch": 256},
]

SEED = 1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(X, y, d, k, lr, epochs, batch_size, seed):
    rng = np.random.default_rng(seed)
    b0 = 0.0
    w = np.zeros((d, 256), dtype=np.float32)
    v = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)

    m_b0, v_b0 = 0.0, 0.0
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)
    t = 0

    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            xb = X[idx]
            yb = y[idx]
            batch_n = len(xb)

            # Forward pass
            w_sum = np.zeros(batch_n, dtype=np.float32)
            for i in range(d):
                w_sum += w[i, xb[:, i]]

            v_sum = np.zeros(batch_n, dtype=np.float32)
            for i in range(d):
                vi = v[i, xb[:, i]]
                for j in range(i + 1, d):
                    vj = v[j, xb[:, j]]
                    v_sum += np.sum(vi * vj, axis=1)

            fm = b0 + w_sum + v_sum
            p = 1.0 / (1.0 + np.exp(-fm))
            g = p - yb  # gradient of BCE w.r.t. fm

            # Gradients
            db0 = np.mean(g)

            dw = np.zeros_like(w)
            for i in range(d):
                np.add.at(dw[i], xb[:, i], g)
            dw /= batch_n

            dv = np.zeros_like(v)
            for i in range(d):
                sum_v = np.zeros((batch_n, k), dtype=np.float32)
                for j in range(d):
                    if j == i:
                        continue
                    sum_v += v[j, xb[:, j]]
                for val in range(256):
                    mask = (xb[:, i] == val)
                    if np.any(mask):
                        dv[i, val] += np.sum(g[mask, np.newaxis] * sum_v[mask], axis=0)
            dv /= batch_n

            # Adam update
            t += 1
            m_b0 = BETA1 * m_b0 + (1 - BETA1) * db0
            v_b0 = BETA2 * v_b0 + (1 - BETA2) * (db0 * db0)
            b0 -= lr * (m_b0 / (1 - BETA1 ** t)) / (np.sqrt(v_b0 / (1 - BETA2 ** t)) + EPS)

            m_w = BETA1 * m_w + (1 - BETA1) * dw
            v_w = BETA2 * v_w + (1 - BETA2) * (dw * dw)
            w -= lr * (m_w / (1 - BETA1 ** t)) / (np.sqrt(v_w / (1 - BETA2 ** t)) + EPS)

            m_v = BETA1 * m_v + (1 - BETA1) * dv
            v_v = BETA2 * v_v + (1 - BETA2) * (dv * dv)
            v -= lr * (m_v / (1 - BETA1 ** t)) / (np.sqrt(v_v / (1 - BETA2 ** t)) + EPS)

    return {"b0": b0, "w": w, "v": v}


def evaluate_fm(X, y, weights, d, k):
    b0, w, v = weights["b0"], weights["w"], weights["v"]
    n = X.shape[0]
    w_sum = np.zeros(n, dtype=np.float32)
    for i in range(d):
        w_sum += w[i, X[:, i]]
    v_sum = np.zeros(n, dtype=np.float32)
    for i in range(d):
        vi = v[i, X[:, i]]
        for j in range(i + 1, d):
            vj = v[j, X[:, j]]
            v_sum += np.sum(vi * vj, axis=1)
    fm = b0 + w_sum + v_sum
    p = 1.0 / (1.0 + np.exp(-fm))
    pred = (p > 0.5).astype(np.float32)
    return np.mean(pred == y)


def save_weights(path, weights, d, k):
    b0, w, v = weights["b0"], weights["w"], weights["v"]
    magic = 0x464D3130  # "FM10"
    C = 2
    total_floats = 1 + d * 256 * (1 + k)
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", magic, d, k, C, total_floats))
        f.write(struct.pack("<f", b0))
        for i in range(d):
            for val in range(256):
                f.write(struct.pack("<f", w[i, val]))
                f.write(struct.pack(f"<{k}f", *v[i, val]))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = X.shape[1]
    n = X.shape[0]
    val_start = int(0.8 * n)
    X_train, y_train = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    best_acc = -1.0
    best_params = None
    best_weights = None

    for hp in GRID:
        weights = train_fm(X_train, y_train, d, hp["k"], hp["lr"], hp["epochs"], hp["batch"], SEED)
        acc = evaluate_fm(X_val, y_val, weights, d, hp["k"])
        if acc > best_acc:
            best_acc = acc
            best_params = hp
            best_weights = weights

    print(f"Best validation accuracy: {best_acc:.4f} with {best_params}", file=sys.stderr)

    final_weights = train_fm(X, y, d, best_params["k"], best_params["lr"], best_params["epochs"], best_params["batch"], SEED)
    save_weights(sys.argv[4], final_weights, d, best_params["k"])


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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3], total_floats = hd[4];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected_floats = 1 + (long)d * 256 * (1 + k);
    if (total_floats != expected_floats) { fprintf(stderr, "bad total_floats\n"); return 3; }
    long expected_bytes = 20 + (long)total_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *params = (const float *)(hd + 5);
    float b0 = params[0];
    const float *w = params + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *latent = malloc((long)d * k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        float sum = b0;
        for (int f = 0; f < d; f++) {
            sum += w[(long)f * 256 + xi[f]];
        }

        for (int f = 0; f < d; f++) {
            const float *src = v + ((long)f * 256 + xi[f]) * k;
            float *dst = latent + (long)f * k;
            memcpy(dst, src, k * sizeof(float));
        }

        for (int i1 = 0; i1 < d; i1++) {
            const float *v1 = latent + (long)i1 * k;
            for (int i2 = i1 + 1; i2 < d; i2++) {
                const float *v2 = latent + (long)i2 * k;
                float dot = 0.0f;
                for (int l = 0; l < k; l++) dot += v1[l] * v2[l];
                sum += dot;
            }
        }

        unsigned char cls = (sum > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(latent);
    if (x) free(x);
    return 0;
}
```