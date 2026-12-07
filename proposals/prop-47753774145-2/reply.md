```hypothesis
Family: label-embed. Learn per-feature embeddings directly (no fixed encoding) with a single ReLU layer whose width H is chosen from {0,1,2,4,8} on the tuning split (last 20% of train). H=0 is a linear baseline; H=1 adds only ~14 additions and a few multiplies per item, so it should match label-linear's CPU cost while capturing non-linear ordinal effects. If dev accuracy does not exceed 0.8524, the fixed one-hot/z-score encoding of label-linear is already optimal for this task.
```

```python
"""label-embed: direct embedding table per feature, one optional ReLU layer, H tuned on last 20% of train.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Exports same format as label-linear/table family: magic 0x54424C31, d, H, C; float32 T[d][256][W], b1[W];
if H>0: float32 W2[H][C], b2[C]  (W = H if H>0 else C)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 3e-3, 1e-4, 64
SAMPLES_TUNE, SAMPLES_FULL = 200000, 600000
MAX_EPOCHS = 100
H_CANDIDATES = [0, 1, 2, 4, 8]   # 0 = linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, H, C, X, y):
    d, W = X.shape[1], H if H else C
    T, b1 = params[0], params[1]
    if H:
        W2, b2 = params[2], params[3]
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        acc = np.zeros((len(yb), W), np.float32)
        for j in range(d):
            acc += T[j, xb[:, j]]
        acc += b1
        if H:
            h = np.maximum(acc, 0)
            scores = h @ W2 + b2
        else:
            scores = acc
        pred = scores.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_one(H, C, X, y, rng, samples_limit):
    d, W = X.shape[1], H if H else C
    n = X.shape[0]
    # init
    T = rng.normal(0, 0.01, (d, 256, W)).astype(np.float32)
    b1 = np.zeros(W, np.float32)
    if H:
        W2 = rng.uniform(-math.sqrt(6.0/H), math.sqrt(6.0/H), (H, C)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [T, b1, W2, b2]
    else:
        params = [T, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(samples_limit / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)
            # forward
            acc = np.zeros((m, W), np.float32)
            for j in range(d):
                acc += T[j, xb[:, j]]
            acc += b1
            if H:
                h = np.maximum(acc, 0)
                scores = h @ W2 + b2
            else:
                scores = acc
            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = (probs / m).astype(np.float32)
            # backward
            if H:
                grad_W2 = h.T @ grad_scores + L2 * W2
                grad_b2 = grad_scores.sum(axis=0)
                grad_h = grad_scores @ W2.T
                grad_acc = grad_h * (acc > 0)
            else:
                grad_acc = grad_scores
            grad_T = np.zeros_like(T)
            for j in range(d):
                np.add.at(grad_T[j], xb[:, j], grad_acc)
            grad_T += L2 * T
            grad_b1 = grad_acc.sum(axis=0)
            # adam update
            grads = [grad_T, grad_b1]
            if H:
                grads += [grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    tune_sz = n // 5
    X_tr, X_tune = X[:-tune_sz], X[-tune_sz:]
    y_tr, y_tune = y[:-tune_sz], y[-tune_sz:]

    rng = np.random.default_rng(SEED)
    best_H, best_acc, best_params = 0, -1.0, None
    for H in H_CANDIDATES:
        params = train_one(H, C, X_tr, y_tr, rng, SAMPLES_TUNE)
        acc = accuracy(params, H, C, X_tune, y_tune)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params
    # retrain on full data
    rng = np.random.default_rng(SEED)
    final_params = train_one(best_H, C, X, y, rng, SAMPLES_FULL)

    # pack weights
    H, W = best_H, best_H if best_H else C
    T, b1 = final_params[0], final_params[1]
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += np.stack([T[j] for j in range(d)]).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    if H:
        W2, b2 = final_params[2], final_params[3]
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). Format: see train.py. */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```