```hypothesis
Family: label-booststump (multiclass gradient boosting with decision stumps).
Why: Optdigits has 64 ordinal features (0-16) and 10 classes. Stumps (depth-1 trees) capture univariate thresholds, adding non-linearity beyond linear models while keeping inference extremely cheap (one integer comparison + 10 float adds per stump). With 100-200 stumps we expect to beat label-linear (0.9613) and approach label-mlp16 (0.9770) at a fraction of the MLP's FLOPs. The model is deterministic, trains in seconds, and the weights file is tiny (~16 KB).
Failure signal: If dev accuracy stays ≤0.962 or inference cost exceeds label-linear by >2x, the family does not deliver on its promise.
```
```python
"""label-booststump: multiclass gradient boosting with decision stumps.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Weights format: magic(0x4253544D), version, C, d, S, initial_scores[C],
  then S stumps: feature(u8), threshold(u8), left[C], right[C] (all float32)."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [0.1, 0.05, 0.01]
STUMPS_GRID = [50, 100, 150, 200]
VAL_FRAC = 0.2  # last 20% for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / exp.sum(axis=1, keepdims=True)


def train_stumps(X, y, C, num_stumps, lr, init_scores):
    n, d = X.shape
    scores = np.tile(init_scores, (n, 1)).astype(np.float32)
    stumps = []  # each: (feat, thresh, left_vec, right_vec)
    one_hot = np.eye(C, dtype=np.float32)[y]

    for _ in range(num_stumps):
        probs = softmax(scores)
        grad = one_hot - probs  # (n, C)
        best_gain = -1.0
        best_feat = best_thresh = -1
        best_left = best_right = None

        for feat in range(d):
            vals = X[:, feat]  # 0..16
            # histograms per class
            for c in range(C):
                g = grad[:, c]
                # bincount for sums and counts
                sum_hist = np.bincount(vals, weights=g, minlength=17)
                cnt_hist = np.bincount(vals, minlength=17)
                cum_sum = np.cumsum(sum_hist)
                cum_cnt = np.cumsum(cnt_hist)
                total_sum = cum_sum[-1]
                total_cnt = n
                for thresh in range(16):  # split <= thresh vs > thresh
                    n_left = cum_cnt[thresh]
                    n_right = total_cnt - n_left
                    if n_left == 0 or n_right == 0:
                        continue
                    s_left = cum_sum[thresh]
                    s_right = total_sum - s_left
                    gain = (s_left * s_left) / n_left + (s_right * s_right) / n_right - (total_sum * total_sum) / total_cnt
                    if gain > best_gain:
                        best_gain = gain
                        best_feat = feat
                        best_thresh = thresh
                        best_left = s_left / n_left
                        best_right = s_right / n_right
        # update scores
        left_mask = X[:, best_feat] <= best_thresh
        scores[left_mask] += lr * best_left
        scores[~left_mask] += lr * best_right
        stumps.append((best_feat, best_thresh, best_left, best_right))
    return init_scores, stumps


def evaluate(X, y, C, init_scores, stumps):
    n = X.shape[0]
    scores = np.tile(init_scores, (n, 1)).astype(np.float32)
    for feat, thresh, left, right in stumps:
        mask = X[:, feat] <= thresh
        scores[mask] += left
        scores[~mask] += right
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split last 20% for validation (tuning)
    val_size = int(n * VAL_FRAC)
    tr_X, tr_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    # initial scores = log priors
    prior = np.bincount(tr_y, minlength=C).astype(np.float32)
    init_scores = np.log(prior / prior.sum())

    best_acc = -1.0
    best_cfg = None
    best_stumps = None

    for lr in LR_GRID:
        for S in STUMPS_GRID:
            init, stumps = train_stumps(tr_X, tr_y, C, S, lr, init_scores)
            acc = evaluate(val_X, val_y, C, init, stumps)
            if acc > best_acc:
                best_acc = acc
                best_cfg = (lr, S)
                best_stumps = (init, stumps)

    # retrain on all data with best config
    lr, S = best_cfg
    init_scores, stumps = train_stumps(X, y, C, S, lr, init_scores)

    # pack weights
    magic = 0x4253544D  # BSTM
    version = 1
    header = struct.pack("<5I", magic, version, C, d, S)
    body = init_scores.astype("<f4").tobytes()
    for feat, thresh, left, right in stumps:
        body += struct.pack("<BB", feat, thresh)
        body += left.astype("<f4").tobytes()
        body += right.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
```
```c
/* label-booststump inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class). */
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
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4253544D) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    uint32_t version = hdr[1], C = hdr[2], d = hdr[3], S = hdr[4];
    if (version != 1 || C == 0 || C > 256 || d == 0 || d > 256) {
        fprintf(stderr, "bad weights: header\n"); return 3;
    }
    size_t expected = 20 + C * 4 + S * (2 + 2 * C * 4);
    if (nw != (long)expected) { fprintf(stderr, "bad weights: size mismatch\n"); return 3; }

    float *init = (float *)(wb + 20);
    unsigned char *stump_ptr = wb + 20 + C * 4;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld: %u bytes, expected %u\n", i, k, d); return 3; }
        memcpy(scores, init, C * sizeof(float));
        unsigned char *sp = stump_ptr;
        for (uint32_t s = 0; s < S; s++) {
            uint8_t feat = sp[0];
            uint8_t thresh = sp[1];
            float *left = (float *)(sp + 2);
            float *right = left + C;
            if (xi[feat] <= thresh) {
                for (uint32_t c = 0; c < C; c++) scores[c] += left[c];
            } else {
                for (uint32_t c = 0; c < C; c++) scores[c] += right[c];
            }
            sp += 2 + 2 * C * 4;
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```