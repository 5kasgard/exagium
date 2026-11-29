```hypothesis
Family: label-fm (factorization machine with per-feature-value latent vectors).
Why: Captures pairwise feature interactions at O(d*k) inference cost, cheaper than MLP.
Adult has mixed ordinal/categorical features where interactions (e.g., education x occupation) are known to be predictive.
Failure: If tuning split shows no accuracy gain over linear for any k in {2,4,8}, or if inference cost exceeds linear by >2x.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: same as label-linear (ordinal z-scored, categorical one-hot).
Model: bias + linear term + FM pairwise interactions with latent dim k.
Trains with Adam (lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Chooses k from {2,4,8} on last 20% tuning split, then retrains on all train.
Exports per-byte lookup tables: magic 0x464D31, d, k, C; float32 bias[C],
T_lin[d][256][C], T_lat[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
K_CHOICES = (2, 4, 8)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(card, X):
    """Return list of encoding matrices E_j (256 x d_j) and total_d."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]          # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0                 # 256 x n_vals
        enc.append(E.astype(np.float32))
    return enc


def make_Z(X, enc):
    """Concatenate encoded features."""
    return np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)


def slice_per_feature(enc):
    """Return list of (start, end) for each feature in concatenated Z."""
    slices = []
    off = 0
    for E in enc:
        d = E.shape[1]
        slices.append((off, off + d))
        off += d
    return slices


def train_fm(Z, y, slices, C, k, rng, n_epochs):
    """Train FM on full Z. Returns W_lin (total_d x C), V (total_d x C x k), bias (C)."""
    n, total_d = Z.shape
    # init
    W_lin = (rng.uniform(-1, 1, (total_d, C)) * math.sqrt(6.0 / total_d)).astype(np.float32)
    V = (rng.uniform(-1, 1, (total_d, C, k)) * math.sqrt(6.0 / (total_d * k))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # linear logits
            lin = z @ W_lin + bias                          # bsz x C

            # FM interaction per class
            inter = np.zeros((bsz, C), np.float32)
            for c in range(C):
                Vc = V[:, c, :]                             # total_d x k
                sum_v = z @ Vc                              # bsz x k
                sum_v2 = z @ (Vc * Vc)                      # bsz x k
                inter[:, c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            logits = lin + inter
            g = softmax_grad(logits, yy)                    # bsz x C

            # gradients
            grad_W_lin = z.T @ g + L2 * W_lin               # total_d x C
            grad_bias = g.sum(axis=0)                       # C

            grad_V = np.zeros_like(V)                       # total_d x C x k
            for c in range(C):
                gc = g[:, c:c+1]                            # bsz x 1
                Vc = V[:, c, :]                             # total_d x k
                sum_v = z @ Vc                              # bsz x k
                # d inter / d Vc = z.T @ (gc * sum_v) - z.T @ (gc * Vc) ? Let's derive:
                # inter_c = 0.5 * sum_u ( (sum_i z_i V_{i,u})^2 - sum_i z_i^2 V_{i,u}^2 )
                # d inter_c / d V_{j,u} = (sum_i z_i V_{i,u}) * z_j - z_j^2 V_{j,u}
                # Since z_i is 0/1 or continuous, z_i^2 = z_i for one-hot, but for ordinal it's squared.
                # We'll compute using the formula: d inter_c = z.T @ (gc * sum_v) - z.T @ (gc * Vc)
                # But careful: gc is bsz x 1, sum_v is bsz x k, Vc is total_d x k.
                # For each sample, the gradient for Vc is gc * (sum_v - Vc[x])? Actually:
                # d inter_c / d Vc = z.T @ (gc * sum_v) - (z * z).T @ (gc * Vc)
                # Since z is 0/1 for categorical, z*z = z. For ordinal, z is continuous, so we need z*z.
                z2 = z * z
                grad_V[:, c, :] = z.T @ (gc * sum_v) - z2.T @ (gc * Vc) + L2 * Vc

            grads = [grad_W_lin, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    return W_lin, V, bias


def evaluate(Z, y, slices, W_lin, V, bias, C):
    n = Z.shape[0]
    lin = Z @ W_lin + bias
    inter = np.zeros((n, C), np.float32)
    for c in range(C):
        Vc = V[:, c, :]
        sum_v = Z @ Vc
        sum_v2 = Z @ (Vc * Vc)
        inter[:, c] = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    logits = lin + inter
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    enc = build_encoding(card, X)
    Z = make_Z(X, enc)
    slices = slice_per_feature(enc)

    n = len(y)
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    Z_train, y_train = Z[train_idx], y[train_idx]
    Z_tune, y_tune = Z[tune_idx], y[tune_idx]

    best_k, best_acc = None, -1.0
    for k in K_CHOICES:
        rng = np.random.default_rng(SEED + k)
        n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(y_train)))
        W_lin, V, bias = train_fm(Z_train, y_train, slices, C, k, rng, n_epochs)
        acc = evaluate(Z_tune, y_tune, slices, W_lin, V, bias, C)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on all data with best_k
    rng = np.random.default_rng(SEED + best_k)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_lin, V, bias = train_fm(Z, y, slices, C, best_k, rng, n_epochs)

    # Build lookup tables T_lin[d][256][C] and T_lat[d][256][C][k]
    T_lin = np.zeros((d, 256, C), np.float32)
    T_lat = np.zeros((d, 256, C, best_k), np.float32)
    for j, (st, ed) in enumerate(slices):
        Ej = enc[j]                                         # 256 x d_j
        T_lin[j] = Ej @ W_lin[st:ed]                        # 256 x C
        for c in range(C):
            T_lat[j, :, c, :] = Ej @ V[st:ed, c, :]         # 256 x k

    # Write weights.bin
    magic = 0x464D31  # 'FM1'
    out = struct.pack("<4i", magic, d, best_k, C)
    out += bias.astype("<f4").tobytes()
    out += T_lin.astype("<f4").tobytes()
    out += T_lat.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *T_lin = bias + C;
    const float *T_lat = T_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(C * sizeof(float));
    float *sum_v = malloc(k * sizeof(float));
    float *sum_v2 = malloc(k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            memset(sum_v, 0, k * sizeof(float));
            memset(sum_v2, 0, k * sizeof(float));
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                const float *lin_ptr = T_lin + ((long)j * 256 + v) * C;
                logits[c] += lin_ptr[c];
                const float *lat_ptr = T_lat + ((long)j * 256 + v) * C * k + c * k;
                for (int u = 0; u < k; u++) {
                    float val = lat_ptr[u];
                    sum_v[u] += val;
                    sum_v2[u] += val * val;
                }
            }
            float inter = 0.0f;
            for (int u = 0; u < k; u++) inter += sum_v[u] * sum_v[u] - sum_v2[u];
            logits[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(logits); free(sum_v); free(sum_v2);
    return 0;
}
```