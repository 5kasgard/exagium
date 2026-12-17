```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear).  
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; a small 1D convolution with max pooling can detect them more effectively than per‑feature logistic regression. The model is tiny (8 filters × kernel 3 → 8 pooled features → 2 logits) so inference cost stays very low (~1.5k ops/item).  
Failure signal: Dev accuracy not higher than label‑linear, or instructions/item exceed label‑linear by >20%.
```

```python
"""label-conv1d: 1D convolution + global max pooling + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Hyperparameters (F, K) chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Exported binary format (little-endian):
  uint32 magic=0x434F4E56 ('CONV'), d, F, K, C
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 50
# Hyperparameter grid for tuning split
GRID_F = [4, 8, 16]
GRID_K = [3, 5]
TUNE_EPOCHS = 20
VAL_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


class Conv1D:
    def __init__(self, d, F, K, C, rng):
        self.d, self.F, self.K, self.C = d, F, K, C
        # He init for ReLU
        self.conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
        self.conv_b = np.zeros(F, np.float32)
        self.fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.fc_b = np.zeros(C, np.float32)
        # Adam state
        self.m = [np.zeros_like(p) for p in [self.conv_w, self.conv_b, self.fc_w, self.fc_b]]
        self.v = [np.zeros_like(p) for p in [self.conv_w, self.conv_b, self.fc_w, self.fc_b]]
        self.t = 0

    def forward(self, X, mean, std):
        # X: (N, d) float32 normalized
        N, d = X.shape
        L = d - self.K + 1
        # sliding window view (N, L, K)
        X_win = np.lib.stride_tricks.sliding_window_view(X, self.K, axis=1)
        # conv: (N, L, F) = X_win @ conv_w.T + conv_b
        conv_out = np.einsum('nlk,kf->nlf', X_win, self.conv_w) + self.conv_b
        relu_out = np.maximum(conv_out, 0)
        pool = np.max(relu_out, axis=1)  # (N, F)
        logits = pool @ self.fc_w + self.fc_b  # (N, C)
        return logits, pool, relu_out, X_win

    def backward(self, X, y, logits, pool, relu_out, X_win, mean, std):
        N = X.shape[0]
        # softmax gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        probs /= N  # (N, C)

        # fc gradients
        grad_fc_w = pool.T @ probs + L2 * self.fc_w
        grad_fc_b = probs.sum(axis=0)

        # pool gradients
        grad_pool = probs @ self.fc_w.T  # (N, F)

        # max pooling backward: route gradient to max positions
        grad_relu = np.zeros_like(relu_out)
        max_idx = np.argmax(relu_out, axis=1)  # (N, F)
        for n in range(N):
            for f in range(self.F):
                grad_relu[n, max_idx[n, f], f] = grad_pool[n, f]

        # ReLU backward
        grad_conv = grad_relu * (relu_out > 0)

        # conv backward
        grad_conv_w = np.einsum('nlk,nlf->kf', X_win, grad_conv) + L2 * self.conv_w
        grad_conv_b = grad_conv.sum(axis=(0, 1))

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    def adam_step(self, grads):
        self.t += 1
        lr_t = LR * math.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for i, (p, gr) in enumerate(zip([self.conv_w, self.conv_b, self.fc_w, self.fc_b], grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + 1e-8)


def train_model(X, y, mean, std, F, K, C, epochs, rng, verbose=False):
    n, d = X.shape
    model = Conv1D(d, F, K, C, rng)
    X_norm = (X - mean) / std
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_norm[idx], y[idx]
            logits, pool, relu_out, X_win = model.forward(xb, mean, std)
            grads = model.backward(xb, yb, logits, pool, relu_out, X_win, mean, std)
            model.adam_step(grads)
        if verbose:
            preds = np.argmax(model.forward(X_norm, mean, std)[0], axis=1)
            acc = (preds == y).mean()
            print(f"  epoch {ep+1}: train acc {acc:.4f}")
    return model


def evaluate(model, X, y, mean, std):
    X_norm = (X - mean) / std
    logits = model.forward(X_norm, mean, std)[0]
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n_all = len(y_all)

    # Split tuning set (last 20% by file order)
    n_val = int(n_all * VAL_FRAC)
    n_train = n_all - n_val
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:], y_all[n_train:]

    # Compute normalization on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    # Hyperparameter search on tuning split
    rng = np.random.default_rng(SEED)
    best_acc, best_F, best_K = -1, GRID_F[0], GRID_K[0]
    for F in GRID_F:
        for K in GRID_K:
            if K > d:
                continue
            model = train_model(X_train, y_train, mean, std, F, K, C, TUNE_EPOCHS, rng)
            acc = evaluate(model, X_val, y_val, mean, std)
            print(f"F={F}, K={K}: val acc {acc:.4f}")
            if acc > best_acc:
                best_acc, best_F, best_K = acc, F, K

    print(f"Best: F={best_F}, K={best_K} (val acc {best_acc:.4f})")

    # Retrain on full data with best hyperparameters
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    rng = np.random.default_rng(SEED)
    final_model = train_model(X_all, y_all, mean_full, std_full, best_F, best_K, C, MAX_EPOCHS, rng)

    # Export weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5I", magic, d, best_F, best_K, C)
    blob = header
    blob += mean_full.astype("<f4").tobytes()
    blob += std_full.astype("<f4").tobytes()
    blob += final_model.conv_w.astype("<f4").tobytes()
    blob += final_model.conv_b.astype("<f4").tobytes()
    blob += final_model.fc_w.astype("<f4").tobytes()
    blob += final_model.fc_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: see train.py. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x434F4E56) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d <= 0 || F <= 0 || K <= 0 || C <= 0 || C > 256 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    int L = d - K + 1;
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wbuf + 20);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * L * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (long)f * K;
            float bf = conv_b[f];
            for (int p = 0; p < L; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += xnorm[p + kk] * wf[kk];
                }
                conv_out[(long)p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -INFINITY;
            for (int p = 0; p < L; p++) {
                float v = conv_out[(long)p * F + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * fc_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(pool); free(logits);
    if (x) free(x); free(wbuf);
    return 0;
}
```