```hypothesis
Family: label-tcn1 (1-layer temporal CNN with global max pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-step sinusoids. A small 1D CNN with shared filters can detect these motifs better than per-position linear weights, while staying extremely lightweight (≈130 params). Global max pooling gives translation invariance for spike/level-shift position.
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear, the family is not justified.
```

```python
"""label-tcn1: 1D CNN (K filters, length L) + ReLU + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Hyperparameters K,L chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K_CHOICES = [8, 16, 32]
L_CHOICES = [3, 5, 7, 9]
MAGIC = 0x414E4F4D  # 'ANOM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mu, sd):
    return (X - mu) / sd


def forward_conv_relu_pool(Xn, W, b):
    """Xn: (n, d), W: (K, L), b: (K,) -> (n, K) max-pooled ReLU features."""
    n, d = Xn.shape
    K, L = W.shape
    out_len = d - L + 1
    feats = np.empty((n, K), np.float32)
    for k in range(K):
        wk = W[k]
        bk = b[k]
        # compute convolution for all positions and all samples
        # vectorized over samples, loop over positions
        max_vals = np.full(n, -np.inf, np.float32)
        for t in range(out_len):
            # (n,) = sum_l Xn[:, t+l] * wk[l] + bk
            vals = np.dot(Xn[:, t:t+L], wk) + bk
            np.maximum(max_vals, vals, out=max_vals)
        feats[:, k] = np.maximum(max_vals, 0.0)
    return feats


def train_eval(K, L, X_tr, y_tr, X_va, y_va, mu, sd, rng):
    n, d = X_tr.shape
    C = 2
    Xn_tr = normalize(X_tr, mu, sd).astype(np.float32)
    Xn_va = normalize(X_va, mu, sd).astype(np.float32)

    # init
    W = (rng.uniform(-1, 1, (K, L)) * math.sqrt(6.0 / L)).astype(np.float32)
    b = np.zeros(K, np.float32)
    W2 = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(feats, yy):
        S = feats @ W2 + b2
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn_tr[idx], y_tr[idx]
            feats = forward_conv_relu_pool(xb, W, b)
            g = softmax_grad(feats, yb)
            # grads
            gW2 = feats.T @ g + L2 * W2
            gb2 = g.sum(0)
            # backprop through pool+relu+conv
            gh = g @ W2.T  # (batch, K)
            # ReLU mask
            # We need the pre-pool activations to know where max came from.
            # For simplicity, we use a subgradient: assign gradient to the max position.
            # Recompute forward with argmax tracking.
            batch = xb.shape[0]
            out_len = d - L + 1
            gW = np.zeros_like(W)
            gb = np.zeros_like(b)
            for k in range(K):
                wk = W[k]
                max_pos = np.zeros(batch, dtype=np.int32)
                max_vals = np.full(batch, -np.inf, np.float32)
                for t in range(out_len):
                    vals = np.dot(xb[:, t:t+L], wk) + b[k]
                    mask = vals > max_vals
                    max_vals[mask] = vals[mask]
                    max_pos[mask] = t
                relu_mask = max_vals > 0
                for i in range(batch):
                    if relu_mask[i] and gh[i, k] != 0:
                        t = max_pos[i]
                        gW[k] += gh[i, k] * xb[i, t:t+L]
                        gb[k] += gh[i, k]
            gW += L2 * W
            grads = [gW, gb, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # validation accuracy
    feats_va = forward_conv_relu_pool(Xn_va, W, b)
    logits = feats_va @ W2 + b2
    preds = logits.argmax(1)
    acc = (preds == y_va).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    tune_start = int(0.8 * n)
    idx_tr = np.arange(tune_start)
    idx_va = np.arange(tune_start, n)

    rng = np.random.default_rng(SEED)

    # compute normalization on training portion
    mu = X[idx_tr].mean(axis=0).astype(np.float64)
    sd = X[idx_tr].std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    best_acc, best_params, best_K, best_L = -1, None, None, None
    for K in K_CHOICES:
        for L in L_CHOICES:
            if L > d:
                continue
            acc, params = train_eval(K, L, X[idx_tr], y[idx_tr], X[idx_va], y[idx_va], mu, sd, rng)
            if acc > best_acc:
                best_acc, best_params, best_K, best_L = acc, params, K, L
            print(f"K={K} L={L} val_acc={acc:.4f}", file=sys.stderr)

    print(f"Best K={best_K} L={best_L} acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparameters
    mu_all = X.mean(axis=0).astype(np.float64)
    sd_all = X.std(axis=0).astype(np.float64)
    sd_all[sd_all == 0] = 1.0
    _, final_params = train_eval(best_K, best_L, X, y, X[:1], y[:1], mu_all, sd_all, rng)
    W, b, W2, b2 = final_params

    # write weights.bin
    # header: magic, d, K, L, C
    out = struct.pack("<5i", MAGIC, d, best_K, best_L, C)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * 1D CNN (K filters, length L) + ReLU + global max pool + linear.
 * Weights format: magic, d, K, L, C; then float32 arrays: mu[d], sd[d], W[K][L], b[K], W2[K][C], b2[C]. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *p = (const float *)(hd + 5);
    long expected_floats = 2L * d + (long)K * L + K + (long)K * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W = p; p += (long)K * L;
    const float *b = p; p += K;
    const float *W2 = p; p += (long)K * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *feats = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv + ReLU + global max pool
        int out_len = d - L + 1;
        for (int f = 0; f < K; f++) {
            float max_val = -INFINITY;
            for (int t = 0; t < out_len; t++) {
                float sum = b[f];
                for (int l = 0; l < L; l++) sum += xn[t + l] * W[(long)f * L + l];
                if (sum > max_val) max_val = sum;
            }
            feats[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < K; f++) s += feats[f] * W2[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```