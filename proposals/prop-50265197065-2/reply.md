```hypothesis
Family: label-cnn1d (1D CNN with global max pooling).  
Why: The 64-sample windows are temporal; anomalies are local (spike) or global (level shift, frequency change). A small 1D convolution (8 filters, kernel 5) with ReLU and global max pooling captures shift-invariant patterns, then a linear head classifies. It adds only ~800 parameters vs. linear's 64*2=128, so CPU cost stays low.  
Failure signal: If dev accuracy ≤ label-linear (≈0.90) or instructions/item > 2× linear, the extra complexity isn't justified.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → 1D conv (K filters, kernel L, ReLU) → global max pool → linear (2 classes).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all 4000.
Exported binary format (little-endian):
  magic(0x434E4E31), d, K, L, C (int32 each)
  mean[d], std[d] (float32)
  conv_W[K][L], conv_b[K] (float32)
  fc_W[K][C], fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
K, L = 8, 5          # 8 filters, kernel 5
LR, L2 = 1e-2, 1e-4  # Adam lr, weight decay
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # split: last 20% for validation
    val_start = int(n * 0.8)
    idx_tr, idx_val = np.arange(val_start), np.arange(val_start, n)
    X_tr, y_tr = X[idx_tr], y[idx_tr]
    X_val, y_val = X[idx_val], y[idx_val]

    # per-position z-score on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mu) / sd).astype(np.float32)

    Z_tr = normalize(X_tr)
    Z_val = normalize(X_val)

    rng = np.random.default_rng(SEED)
    # He init
    conv_W = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z):
        N = Z.shape[0]
        # conv: (N, 64-L+1, K)
        out = np.zeros((N, d - L + 1, K), np.float32)
        for k in range(K):
            for l in range(L):
                out[:, :, k] += Z[:, l:l + d - L + 1] * conv_W[k, l]
            out[:, :, k] += conv_b[k]
        np.maximum(out, 0, out=out)  # ReLU
        pool = out.max(axis=1)       # (N, K)
        logits = pool @ fc_W + fc_b  # (N, C)
        return out, pool, logits

    def loss_grad(logits, y):
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs.astype(np.float32) / len(y)

    def evaluate(Z, y):
        _, _, logits = forward(Z)
        preds = logits.argmax(axis=1)
        acc = (preds == y).mean()
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        return loss, acc

    best_val_loss, best_epoch, best_params = float('inf'), 0, None
    t = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(Z_tr))
        for s in range(0, len(Z_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            out, pool, logits = forward(z)
            g = loss_grad(logits, yy)  # (B, C)

            # gradients
            dfc_W = pool.T @ g
            dfc_b = g.sum(axis=0)
            dpool = g @ fc_W.T          # (B, K)
            dout = np.zeros_like(out)
            max_pos = out.argmax(axis=1)  # (B, K)
            for i in range(len(idx)):
                for k in range(K):
                    dout[i, max_pos[i, k], k] = dpool[i, k]
            dconv = dout * (out > 0)  # ReLU grad

            dW = np.zeros_like(conv_W)
            db = np.zeros_like(conv_b)
            for k in range(K):
                for l in range(L):
                    dW[k, l] = (z[:, l:l + d - L + 1] * dconv[:, :, k]).sum()
                db[k] = dconv[:, :, k].sum()
            dW += L2 * conv_W
            dfc_W += L2 * fc_W

            grads = [dW, db, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_loss, val_acc = evaluate(Z_val, y_val)
        if val_loss < best_val_loss:
            best_val_loss, best_epoch = val_loss, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on all data for best_epoch epochs
    mu_all = X.mean(axis=0).astype(np.float32)
    sd_all = X.std(axis=0).astype(np.float32)
    sd_all[sd_all == 0] = 1.0
    Z_all = ((X.astype(np.float32) - mu_all) / sd_all).astype(np.float32)

    conv_W, conv_b, fc_W, fc_b = best_params
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            out, pool, logits = forward(z)
            g = loss_grad(logits, yy)

            dfc_W = pool.T @ g
            dfc_b = g.sum(axis=0)
            dpool = g @ fc_W.T
            dout = np.zeros_like(out)
            max_pos = out.argmax(axis=1)
            for i in range(len(idx)):
                for k in range(K):
                    dout[i, max_pos[i, k], k] = dpool[i, k]
            dconv = dout * (out > 0)

            dW = np.zeros_like(conv_W)
            db = np.zeros_like(conv_b)
            for k in range(K):
                for l in range(L):
                    dW[k, l] = (z[:, l:l + d - L + 1] * dconv[:, :, k]).sum()
                db[k] = dconv[:, :, k].sum()
            dW += L2 * conv_W
            dfc_W += L2 * fc_W

            grads = [dW, db, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    conv_W, conv_b, fc_W, fc_b = params
    magic = 0x434E4E31  # 'CNN1'
    blob = struct.pack("<5i", magic, d, K, L, C)
    blob += mu_all.astype("<f4").tobytes()
    blob += sd_all.astype("<f4").tobytes()
    blob += conv_W.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_W.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   magic(0x434E4E31), d, K, L, C (int32)
 *   mean[d], std[d] (float32)
 *   conv_W[K][L], conv_b[K] (float32)
 *   fc_W[K][C], fc_b[C] (float32) */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad header dims\n"); return 3; }

    long expected = 20L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * L;
    const float *fc_W = conv_b + K;
    const float *fc_b = fc_W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - L + 1));
    float *pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mean[j]) / std[j];

        for (int f = 0; f < K; f++) {
            float maxv = -1e30f;
            for (int p = 0; p <= d - L; p++) {
                float sum = conv_b[f];
                for (int l = 0; l < L; l++)
                    sum += norm[p + l] * conv_W[(long)f * L + l];
                if (sum > 0 && sum > maxv) maxv = sum;
            }
            pool[f] = (maxv == -1e30f) ? 0.0f : maxv;
        }

        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < K; f++)
                s += pool[f] * fc_W[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```