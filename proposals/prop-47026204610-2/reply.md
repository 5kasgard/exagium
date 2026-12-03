```hypothesis
Family: label-fm (factorization machine with per-class latent vectors).
Why: Adult has 14 features (6 ordinal quantile-binned, 8 categorical). A factorization machine captures pairwise feature interactions with O(d·k) parameters and inference cost, where k is the latent dimension. With k=8 it adds only ~2× the parameters of label-linear but models interactions that are known to help on tabular data (e.g., occupation × education). The FM forward pass is a few hundred FLOPs/item, so it should stay near label-linear's 719 Ir/item while exceeding its 0.8524 accuracy. If dev accuracy ≤ 0.8524 or Ir/item > 1200, the experiment fails.
```
```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib + numpy.
Weights format (little-endian):
  int32 magic=0x464D4C31, d, k, C
  for each class c in 0..C-1:
    float32 bias
    float32 linear[d][256]
    float32 interact[d][256][k]
"""
import json, math, struct, sys

import numpy as np

# hyper-parameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = (4, 8, 16)  # latent dims to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def fm_forward(params, X, d, k, C):
    """params = [bias[C], linear[C][d][256], interact[C][d][256][k]]"""
    bias, linear, interact = params
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        sc = np.full(n, bias[c], dtype=np.float32)
        # linear part
        for j in range(d):
            sc += linear[c, j, X[:, j]]
        # interaction part: 0.5 * sum_f ( (sum_j v_jf)^2 - sum_j v_jf^2 )
        sum_v = np.zeros((n, k), dtype=np.float32)
        sum_sq = np.zeros((n, k), dtype=np.float32)
        for j in range(d):
            v = interact[c, j, X[:, j]]  # (n, k)
            sum_v += v
            sum_sq += v * v
        inter = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
        sc += inter
        scores[:, c] = sc
    return scores


def fm_backward(params, grads, X, d, k, C, probs, y):
    """Accumulate gradients into grads (same structure as params)."""
    bias_g, linear_g, interact_g = grads
    bias, linear, interact = params
    n = X.shape[0]
    # probs is (n, C), y is (n,)
    for c in range(C):
        # dL/ds = probs[:,c] - (y==c)
        ds = probs[:, c] - (y == c)
        bias_g[c] += ds.sum()
        for j in range(d):
            idx = X[:, j]
            # linear gradient
            np.add.at(linear_g[c, j], idx, ds)
            # interaction gradient: ds * (sum_v - v_j)
            sum_v = np.zeros((n, k), dtype=np.float32)
            for jj in range(d):
                sum_v += interact[c, jj, X[:, jj]]
            for f in range(k):
                dv = ds * (sum_v[:, f] - interact[c, j, idx, f])
                np.add.at(interact_g[c, j, :, f], idx, dv)


def train_fm(X, y, d, k, C, rng, n_epochs):
    # initialize parameters
    scale = math.sqrt(6.0 / (d * 256))
    bias = np.zeros(C, np.float32)
    linear = rng.uniform(-scale, scale, (C, d, 256)).astype(np.float32)
    interact = rng.uniform(-scale, scale, (C, d, 256, k)).astype(np.float32)
    params = [bias, linear, interact]
    # Adam state
    state = []
    for p in params:
        state.append([np.zeros_like(p), np.zeros_like(p)])
    t = 0
    for epoch in range(n_epochs):
        order = rng.permutation(len(y))
        for s in range(0, len(y), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            scores = fm_forward(params, xb, d, k, C)
            # softmax
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            # gradients
            grads = [np.zeros_like(p) for p in params]
            fm_backward(params, grads, xb, d, k, C, probs, yb)
            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(params, X, y, d, k, C):
    scores = fm_forward(params, X, d, k, C)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y)
    tune_size = n // 5
    train_X, tune_X = X[:-tune_size], X[-tune_size:]
    train_y, tune_y = y[:-tune_size], y[-tune_size:]
    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_y)))
    best_k, best_acc = K_CANDIDATES[0], -1.0
    for k in K_CANDIDATES:
        params = train_fm(train_X, train_y, d, k, C, np.random.default_rng(SEED), n_epochs)
        acc = evaluate(params, tune_X, tune_y, d, k, C)
        if acc > best_acc:
            best_acc, best_k = acc, k
    # retrain on full data with best k
    final_params = train_fm(X, y, d, best_k, C, np.random.default_rng(SEED), n_epochs)
    bias, linear, interact = final_params
    # pack weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, best_k, C)
    for c in range(C):
        out += struct.pack("<f", bias[c])
        out += linear[c].astype("<f4").tobytes()
        out += interact[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k < 1 || k > 32) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16;
    for (int c = 0; c < C; c++) {
        expected += 4;                           // bias
        expected += 4L * d * 256;                // linear
        expected += 4L * d * 256 * k;            // interact
    }
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float best_score = -1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float bias = *p++;
            const float *linear = p; p += d * 256;
            const float *interact = p; p += d * 256 * k;

            float score = bias;
            float sum_v[32] = {0}, sum_sq[32] = {0};
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score += linear[j * 256 + v];
                const float *vec = interact + (j * 256 + v) * k;
                for (int f = 0; f < k; f++) {
                    float val = vec[f];
                    sum_v[f] += val;
                    sum_sq[f] += val * val;
                }
            }
            for (int f = 0; f < k; f++)
                score += 0.5f * (sum_v[f] * sum_v[f] - sum_sq[f]);

            if (c == 0 || score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```