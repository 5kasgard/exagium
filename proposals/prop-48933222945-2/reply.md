```hypothesis
Family: label-boosted-stumps. Gradient-boosted decision stumps (depth-1 trees) on the raw 14 byte features. Stumps capture non-linear bin effects and pairwise interactions that a linear model misses, while inference remains a simple loop of comparisons and additions. Hyperparameters (number of stumps, learning rate) are chosen on the last 20% tuning split. Failure: dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 2× label-linear.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
N_STUMPS_GRID = [50, 100, 150]
LR_GRID = [0.05, 0.1, 0.2]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def train_stumps(X, y, base_score, n_stumps, lr):
    n, d = X.shape
    preds = np.full(n, base_score, dtype=np.float32)
    stumps = []
    for _ in range(n_stumps):
        probs = sigmoid(preds)
        grad = (y - probs).astype(np.float32)
        best_gain = -1.0
        best_feat = 0
        best_thresh = 0
        best_left_mean = 0.0
        best_right_mean = 0.0
        for j in range(d):
            val_sum = np.zeros(256, dtype=np.float32)
            val_cnt = np.zeros(256, dtype=np.int32)
            np.add.at(val_sum, X[:, j], grad)
            np.add.at(val_cnt, X[:, j], 1)
            prefix_sum = np.cumsum(val_sum)
            prefix_cnt = np.cumsum(val_cnt)
            total_sum = prefix_sum[-1]
            total_cnt = n
            left_sum = prefix_sum[:-1]
            left_cnt = prefix_cnt[:-1]
            right_sum = total_sum - left_sum
            right_cnt = total_cnt - left_cnt
            valid = (left_cnt > 0) & (right_cnt > 0)
            gain = np.zeros(255, dtype=np.float32)
            gain[valid] = (left_sum[valid] ** 2 / left_cnt[valid] +
                           right_sum[valid] ** 2 / right_cnt[valid] -
                           total_sum ** 2 / total_cnt)
            idx = int(np.argmax(gain))
            if gain[idx] > best_gain:
                best_gain = gain[idx]
                best_feat = j
                best_thresh = idx
                best_left_mean = left_sum[idx] / left_cnt[idx]
                best_right_mean = right_sum[idx] / right_cnt[idx]
        stumps.append((best_feat, best_thresh,
                       lr * best_left_mean, lr * best_right_mean))
        mask = X[:, best_feat] <= best_thresh
        preds[mask] += lr * best_left_mean
        preds[~mask] += lr * best_right_mean
    return stumps


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape

    prior = y.mean()
    base_score = math.log(prior / (1 - prior)) if 0 < prior < 1 else 0.0

    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_acc = -1.0
    best_n_stumps = N_STUMPS_GRID[0]
    best_lr = LR_GRID[0]
    for n_stumps in N_STUMPS_GRID:
        for lr in LR_GRID:
            stumps = train_stumps(X_train, y_train, base_score, n_stumps, lr)
            preds = np.full(len(X_tune), base_score, dtype=np.float32)
            for feat, thresh, left, right in stumps:
                mask = X_tune[:, feat] <= thresh
                preds[mask] += left
                preds[~mask] += right
            acc = ((preds > 0).astype(np.int64) == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_n_stumps = n_stumps
                best_lr = lr

    stumps = train_stumps(X, y, base_score, best_n_stumps, best_lr)

    magic = 0x4253544D  # 'BSTM'
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<iii", magic, d, len(stumps)))
        f.write(struct.pack("<f", base_score))
        for feat, thresh, left, right in stumps:
            f.write(struct.pack("<BBff", feat, thresh, left, right))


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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x4253544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int n_stumps = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    float base_score;
    memcpy(&base_score, wb + 12, 4);
    if (d != 14 || n_stumps < 0 || nw != 16 + (long)n_stumps * 10) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    struct Stump { uint8_t feat, thresh; float left, right; } *stumps = malloc(n_stumps * sizeof(struct Stump));
    for (int i = 0; i < n_stumps; i++) {
        int off = 16 + i * 10;
        stumps[i].feat = wb[off];
        stumps[i].thresh = wb[off + 1];
        memcpy(&stumps[i].left, wb + off + 2, 4);
        memcpy(&stumps[i].right, wb + off + 6, 4);
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = base_score;
        for (int s = 0; s < n_stumps; s++) {
            if (xi[stumps[s].feat] <= stumps[s].thresh) score += stumps[s].left;
            else score += stumps[s].right;
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```