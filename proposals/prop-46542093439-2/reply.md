```hypothesis
Family: label-fm (Factorization Machine with shared embeddings for pairwise feature interactions).
Why: Character-level language modeling benefits from modeling interactions between context positions (e.g., "th"→'e'). A linear model cannot capture these; GBDT does but with higher inference cost. FM adds a low-rank pairwise term (shared across classes) that is parameter-efficient and fast to evaluate.
Failure: Dev accuracy ≤ 0.3375 (label-linear) or inference cost per item exceeds label-linear by >2×.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns per-position/byte linear weights and
shared embeddings for pairwise interactions. Hyperparameters chosen on tuning split
(last 20% of train.in), then retrained on all data. Exports weights as:
magic(0x464D4C31), d, C, k; float32 linear[d][256][C], embed[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.03, 0.01]
L2_CHOICES = [1e-4, 1e-3]
BATCH = 64
MAX_EPOCHS_TUNE = 15
MAX_EPOCHS_FULL = 50
SAMPLES = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, scores):
    return np.mean(y_true == scores.argmax(axis=1))


def train_fm(X, y, C, k, lr, l2, epochs, rng, X_val=None, y_val=None):
    n, d = X.shape
    # Parameters: linear[d,256,C], embed[d,256,k], bias[C]
    linear = (rng.uniform(-1, 1, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    embed = (rng.uniform(-1, 1, (d, 256, k)) * math.sqrt(6.0 / (256 * k))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, embed, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        n_b = Xb.shape[0]
        # Linear part
        lin_scores = np.zeros((n_b, C), np.float32)
        for j in range(d):
            lin_scores += linear[j, Xb[:, j]]
        lin_scores += bias
        # FM interaction (shared across classes)
        sum_f = np.zeros((n_b, k), np.float32)
        sum_sq_f = np.zeros((n_b, k), np.float32)
        for j in range(d):
            e = embed[j, Xb[:, j]]
            sum_f += e
            sum_sq_f += e * e
        inter = 0.5 * (sum_f * sum_f - sum_sq_f).sum(axis=1, keepdims=True)  # (n_b,1)
        return lin_scores + inter

    def sg(scores, yb):
        n_b = scores.shape[0]
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(n_b), yb] -= 1.0
        return (probs / n_b).astype(np.float32)  # (n_b, C)

    best_val_acc = -1.0
    best_params = None

    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            # Forward
            n_b = Xb.shape[0]
            lin_scores = np.zeros((n_b, C), np.float32)
            for j in range(d):
                lin_scores += linear[j, Xb[:, j]]
            lin_scores += bias
            sum_f = np.zeros((n_b, k), np.float32)
            sum_sq_f = np.zeros((n_b, k), np.float32)
            for j in range(d):
                e = embed[j, Xb[:, j]]
                sum_f += e
                sum_sq_f += e * e
            inter = 0.5 * (sum_f * sum_f - sum_sq_f).sum(axis=1, keepdims=True)
            scores = lin_scores + inter
            # Gradient
            g = sg(scores, yb)  # (n_b, C)
            # Linear gradients
            grad_linear = np.zeros_like(linear)
            for j in range(d):
                # g.T @ one_hot(Xb[:,j]) -> (C, 256) but we need (256, C)
                # Accumulate per byte value
                for c in range(C):
                    grad_linear[j, Xb[:, j], c] += g[:, c]
            grad_linear += l2 * linear
            grad_bias = g.sum(axis=0) + l2 * bias
            # Embed gradients
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                e = embed[j, Xb[:, j]]  # (n_b, k)
                # d(inter)/de = (sum_f - e)  because d(0.5*(sum_f^2 - sum_sq_f))/de = sum_f - e
                # Then chain rule: dL/de = (g.sum(axis=1, keepdims=True)) * (sum_f - e)
                # g.sum(axis=1) is (n_b,) because interaction is shared across classes.
                g_sum = g.sum(axis=1, keepdims=True)  # (n_b,1)
                grad_e = g_sum * (sum_f - e)  # (n_b, k)
                for f in range(k):
                    grad_embed[j, Xb[:, j], f] += grad_e[:, f]
            grad_embed += l2 * embed

            grads = [grad_linear, grad_embed, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if X_val is not None:
            val_scores = forward(X_val)
            val_acc = accuracy(y_val, val_scores)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]

    if best_params is not None:
        return best_params
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    best_k, best_lr, best_l2 = K_CHOICES[0], LR_CHOICES[0], L2_CHOICES[0]
    best_acc = -1.0

    for k in K_CHOICES:
        for lr in LR_CHOICES:
            for l2 in L2_CHOICES:
                params = train_fm(X_train, y_train, C, k, lr, l2, MAX_EPOCHS_TUNE, rng, X_tune, y_tune)
                linear, embed, bias = params
                # Evaluate on tune
                n_t = X_tune.shape[0]
                lin_scores = np.zeros((n_t, C), np.float32)
                for j in range(d):
                    lin_scores += linear[j, X_tune[:, j]]
                lin_scores += bias
                sum_f = np.zeros((n_t, k), np.float32)
                sum_sq_f = np.zeros((n_t, k), np.float32)
                for j in range(d):
                    e = embed[j, X_tune[:, j]]
                    sum_f += e
                    sum_sq_f += e * e
                inter = 0.5 * (sum_f * sum_f - sum_sq_f).sum(axis=1, keepdims=True)
                scores = lin_scores + inter
                acc = accuracy(y_tune, scores)
                if acc > best_acc:
                    best_acc = acc
                    best_k, best_lr, best_l2 = k, lr, l2

    # Retrain on full data
    final_params = train_fm(X, y, C, best_k, best_lr, best_l2, MAX_EPOCHS_FULL, rng)
    linear, embed, bias = final_params

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, C, best_k)
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax, first max wins).
 * Weights format: magic(0x464D4C31), d, C, k; float32 linear[d][256][C], embed[d][256][k], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * k + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)d * 256 * C;
    const float *bias = embed + (long)d * 256 * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_f = malloc(sizeof(float) * k);
    float *sum_sq_f = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int f = 0; f < k; f++) { sum_f[f] = 0.0f; sum_sq_f[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *lin = linear + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lin[c];
            const float *emb = embed + ((long)j * 256 + xi[j]) * k;
            for (int f = 0; f < k; f++) {
                float v = emb[f];
                sum_f[f] += v;
                sum_sq_f[f] += v * v;
            }
        }
        for (int f = 0; f < k; f++) {
            float inter = 0.5f * (sum_f[f] * sum_f[f] - sum_sq_f[f]);
            for (int c = 0; c < C; c++) scores[c] += inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```