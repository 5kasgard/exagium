```hypothesis
Family: label-adaboost (AdaBoost.SAMME with decision stumps on raw pixel values).
Why: Optdigits 8x8 strokes align with axis-aligned splits; SAMME boosts weak stumps into a strong multiclass
classifier. Expect >0.9613 (label-linear) dev accuracy with lower inference cost (only uint8 comparisons
and float adds per stump). Failure: dev accuracy <= 0.9613 or Ir/item >= 5059.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    split = int(n * 0.8)
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]
    n_train, n_val = X_train.shape[0], X_val.shape[0]

    max_T = 1000
    V = 17  # pixel values 0..16

    def train_adaboost(X, y, n, T_max, val_X=None, val_y=None):
        w = np.ones(n, dtype=np.float64) / n
        stumps = []
        val_scores = None
        if val_X is not None:
            val_scores = np.zeros((val_X.shape[0], C), dtype=np.float64)
        best_val_acc = 0.0
        best_T = 0
        best_stumps = []

        for t in range(T_max):
            # Weighted counts per feature, value, class: W[j, v, c]
            W = np.zeros((d, V, C), dtype=np.float64)
            for j in range(d):
                for c in range(C):
                    mask = (y == c)
                    if not mask.any():
                        continue
                    vals = X[mask, j]
                    w_mask = w[mask]
                    counts = np.bincount(vals, weights=w_mask, minlength=V)
                    W[j, :, c] = counts

            prefix = np.cumsum(W, axis=1)
            total = prefix[:, -1, :]

            best_score = -1.0
            best_stump = None

            for j in range(d):
                pref = prefix[j]
                tot = total[j]
                left_classes = np.argmax(pref[:-1], axis=1)
                left_max = np.max(pref[:-1], axis=1)
                right_counts = tot - pref[:-1]
                right_classes = np.argmax(right_counts, axis=1)
                right_max = np.max(right_counts, axis=1)
                scores = left_max + right_max
                thresh = int(np.argmax(scores))
                score = scores[thresh]
                if score > best_score:
                    best_score = score
                    left_class = int(left_classes[thresh])
                    right_class = int(right_classes[thresh])
                    if left_class == right_class:
                        continue
                    best_stump = (j, thresh, left_class, right_class)

            if best_stump is None or best_score <= 0:
                break

            j, thresh, left_class, right_class = best_stump
            preds = np.where(X[:, j] <= thresh, left_class, right_class)
            err = w[preds != y].sum()

            if err >= 1.0 - 1.0 / C:
                break

            alpha = math.log((1.0 - err) / err) + math.log(C - 1)
            w *= np.exp(alpha * (preds != y).astype(np.float64))
            w /= w.sum()

            stumps.append((j, thresh, left_class, right_class, alpha))

            if val_X is not None:
                val_preds = np.where(val_X[:, j] <= thresh, left_class, right_class)
                val_scores[np.arange(val_X.shape[0]), val_preds] += alpha
                val_acc = (np.argmax(val_scores, axis=1) == val_y).mean()
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_T = len(stumps)
                    best_stumps = stumps.copy()

        return best_stumps if val_X is not None else stumps

    best_stumps = train_adaboost(X_train, y_train, n_train, max_T, X_val, y_val)

    def train_fixed(X, y, n, T):
        w = np.ones(n, dtype=np.float64) / n
        stumps = []
        for t in range(T):
            W = np.zeros((d, V, C), dtype=np.float64)
            for j in range(d):
                for c in range(C):
                    mask = (y == c)
                    if not mask.any():
                        continue
                    vals = X[mask, j]
                    w_mask = w[mask]
                    counts = np.bincount(vals, weights=w_mask, minlength=V)
                    W[j, :, c] = counts

            prefix = np.cumsum(W, axis=1)
            total = prefix[:, -1, :]

            best_score = -1.0
            best_stump = None

            for j in range(d):
                pref = prefix[j]
                tot = total[j]
                left_classes = np.argmax(pref[:-1], axis=1)
                left_max = np.max(pref[:-1], axis=1)
                right_counts = tot - pref[:-1]
                right_classes = np.argmax(right_counts, axis=1)
                right_max = np.max(right_counts, axis=1)
                scores = left_max + right_max
                thresh = int(np.argmax(scores))
                score = scores[thresh]
                if score > best_score:
                    best_score = score
                    left_class = int(left_classes[thresh])
                    right_class = int(right_classes[thresh])
                    if left_class == right_class:
                        continue
                    best_stump = (j, thresh, left_class, right_class)

            if best_stump is None or best_score <= 0:
                break

            j, thresh, left_class, right_class = best_stump
            preds = np.where(X[:, j] <= thresh, left_class, right_class)
            err = w[preds != y].sum()
            if err >= 1.0 - 1.0 / C:
                break
            alpha = math.log((1.0 - err) / err) + math.log(C - 1)
            w *= np.exp(alpha * (preds != y).astype(np.float64))
            w /= w.sum()
            stumps.append((j, thresh, left_class, right_class, alpha))
        return stumps

    final_stumps = train_fixed(X_bytes, y, n, len(best_stumps))

    magic = 0x41444142  # 'ADAB'
    T = len(final_stumps)
    out = struct.pack("<4i", magic, d, T, C)
    for feat_idx, thresh, left_class, right_class, alpha in final_stumps:
        out += struct.pack("<4Bf", feat_idx, thresh, left_class, right_class, alpha)

    open(sys.argv[4], "wb").write(out)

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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x41444142) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int T = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16L + (long)T * 8;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    struct Stump { uint8_t feat; uint8_t thresh; uint8_t left; uint8_t right; float alpha; };
    struct Stump *stumps = malloc(sizeof(struct Stump) * T);
    unsigned char *p = wb + 16;
    for (int i = 0; i < T; i++) {
        stumps[i].feat = p[0];
        stumps[i].thresh = p[1];
        stumps[i].left = p[2];
        stumps[i].right = p[3];
        memcpy(&stumps[i].alpha, p + 4, 4);
        p += 8;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, sizeof(float) * C);
        for (int t = 0; t < T; t++) {
            struct Stump *s = &stumps[t];
            if (xi[s->feat] > s->thresh) {
                scores[s->right] += s->alpha;
            } else {
                scores[s->left] += s->alpha;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```