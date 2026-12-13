```hypothesis
We propose a new family "label-boost" using multi-class AdaBoost (SAMME) with decision stumps on the 64 pixel features. Since features are low-cardinality ordinal (0–16), stumps capture non-linearities efficiently. The model is extremely fast at inference (one comparison per stump) and should beat linear logistic regression (label-linear) in accuracy while being comparable in speed. If it fails to exceed 0.9613 accuracy or is significantly slower than label-linear, the hypothesis is disproven.
```
```python
"""label-boost: SAMME boosted decision stumps for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only.
Weights format: magic 0x424F4F53 ('SBOOT'), d, C, T, then T stumps each:
  uint8 feature_idx, uint8 threshold (0-15 meaning theta = threshold+0.5),
  uint8 left_class, uint8 right_class, float32 alpha.
Training: use last 20% of train.in as validation to choose T in {10,20,...,100},
then retrain on all data with best T."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_STUMPS = 100
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_stumps(X, y, C, sample_weight, max_stumps):
    """Return list of stumps (feat, thresh, left_cls, right_cls, alpha) up to max_stumps."""
    n, d = X.shape
    stumps = []
    for _ in range(max_stumps):
        best_err = 1.0
        best = None
        # For each feature
        for j in range(d):
            # For each possible threshold (0.5 .. 15.5)
            for th in range(16):  # th corresponds to theta = th + 0.5
                left_mask = X[:, j] <= th
                right_mask = ~left_mask
                # Weighted majority class on left
                if left_mask.any():
                    left_weights = sample_weight[left_mask]
                    left_labels = y[left_mask]
                    left_counts = np.bincount(left_labels, weights=left_weights, minlength=C)
                    left_cls = int(np.argmax(left_counts))
                else:
                    left_cls = 0
                # Weighted majority class on right
                if right_mask.any():
                    right_weights = sample_weight[right_mask]
                    right_labels = y[right_mask]
                    right_counts = np.bincount(right_labels, weights=right_weights, minlength=C)
                    right_cls = int(np.argmax(right_counts))
                else:
                    right_cls = 0
                # Predictions
                pred = np.where(left_mask, left_cls, right_cls)
                err = np.sum(sample_weight[pred != y])
                if err < best_err:
                    best_err = err
                    best = (j, th, left_cls, right_cls)
        if best is None or best_err >= 1.0 - 1.0/C:
            break
        j, th, left_cls, right_cls = best
        # Compute alpha
        alpha = math.log((1.0 - best_err) / best_err) + math.log(C - 1)
        stumps.append((j, th, left_cls, right_cls, alpha))
        # Update weights
        left_mask = X[:, j] <= th
        pred = np.where(left_mask, left_cls, right_cls)
        correct = (pred == y)
        sample_weight = sample_weight * np.exp(-alpha * correct + alpha * (~correct))
        sample_weight /= sample_weight.sum()
    return stumps

def evaluate(X, y, stumps, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float32)
    for j, th, left_cls, right_cls, alpha in stumps:
        left_mask = X[:, j] <= th
        scores[left_mask, left_cls] += alpha
        scores[~left_mask, right_cls] += alpha
    pred = np.argmax(scores, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    # Split for validation (last 20%)
    val_size = max(1, int(n * VAL_FRACTION))
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    # Try different T values
    best_T = 10
    best_val_acc = 0.0
    for T in range(10, MAX_STUMPS + 1, 10):
        w = np.ones(train_size, dtype=np.float64) / train_size
        stumps = train_stumps(X_train, y_train, C, w.copy(), T)
        val_acc = evaluate(X_val, y_val, stumps, C)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_T = T
    # Retrain on all data with best_T
    w = np.ones(n, dtype=np.float64) / n
    stumps = train_stumps(X, y, C, w, best_T)
    # Write weights.bin
    magic = 0x424F4F53  # 'SBOOT' in little-endian
    T = len(stumps)
    header = struct.pack("<4i", magic, d, C, T)
    body = bytearray()
    for j, th, left_cls, right_cls, alpha in stumps:
        body += struct.pack("<4Bf", j, th, left_cls, right_cls, alpha)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-boost inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class index.
 * Weights format: magic 0x424F4F53, int32 d, int32 C, int32 T,
 * then T stumps each: uint8 feat, uint8 thresh (0-15 -> theta=thresh+0.5),
 * uint8 left_cls, uint8 right_cls, float32 alpha. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x424F4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], T = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + (size_t)T * (4 + 4); // 4 bytes + 4 bytes float
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *stumps = wb + 16;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int t = 0; t < T; t++) {
            const unsigned char *st = stumps + t * 8;
            uint8_t feat = st[0];
            uint8_t thresh = st[1];
            uint8_t left_cls = st[2];
            uint8_t right_cls = st[3];
            float alpha = *(const float *)(st + 4);
            if (xi[feat] <= thresh) scores[left_cls] += alpha;
            else scores[right_cls] += alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```