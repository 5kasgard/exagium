```hypothesis
Family: label-aboost (AdaBoost.SAMME with decision stumps, compiled to per-feature lookup tables).
Why: Decision stumps capture non-linear feature thresholds; SAMME boosting builds a strong multiclass ensemble. Compiling the ensemble into per-feature 256-entry tables (sum of stump alphas per class per feature value) yields inference identical in cost and memory access to label-linear (~5k Ir/item) but with piecewise-constant decision boundaries. Optdigits' 64 ordinal pixels (0..16) are ideal for stump splits. Expected: ≥0.975 dev accuracy at ≤5500 Ir/item, beating label-gbdt (0.9791, 41k) on cost and label-mlp16 (0.9770, 8.7k) on both.
Failure signal: Validation accuracy plateaus ≤0.965 or best-M rounds <10 (underfitting).
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_ROUNDS = 300

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def find_best_stump(X, y, weights, C):
    n, d = X.shape
    best_err = 1.0
    best_stump = None
    for j in range(d):
        order = np.argsort(X[:, j], kind='mergesort')
        Xj = X[order, j]
        y_ord = y[order]
        w_ord = weights[order]
        left_w = np.zeros(C, dtype=np.float64)
        right_w = np.bincount(y_ord, weights=w_ord, minlength=C).astype(np.float64)
        total_w = right_w.sum()
        val_idx = 0
        while val_idx < n:
            v = Xj[val_idx]
            while val_idx < n and Xj[val_idx] == v:
                cls = y_ord[val_idx]
                w = w_ord[val_idx]
                left_w[cls] += w
                right_w[cls] -= w
                val_idx += 1
            if v == 255:
                continue
            best_left = int(np.argmax(left_w))
            best_right = int(np.argmax(right_w))
            correct_w = left_w[best_left] + right_w[best_right]
            err = 1.0 - correct_w / total_w
            if err < best_err:
                best_err = err
                best_stump = (j, int(v), best_left, best_right)
    return best_stump, best_err

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    
    val_start = int(n * 0.8)
    X_tr, y_tr = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]
    n_tr, n_val = X_tr.shape[0], X_val.shape[0]
    
    weights = np.ones(n_tr, dtype=np.float64) / n_tr
    stumps = []
    val_accs = []
    
    for _ in range(MAX_ROUNDS):
        stump, err = find_best_stump(X_tr, y_tr, weights, C)
        if stump is None or err >= 1.0 - 1.0/C or err <= 0:
            break
        feat, thresh, lc, rc = stump
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        stumps.append((feat, thresh, lc, rc, alpha))
        preds = np.where(X_tr[:, feat] <= thresh, lc, rc)
        weights *= np.exp(alpha * (preds != y_tr).astype(np.float64))
        weights /= weights.sum()
        if n_val > 0:
            scores = np.zeros((n_val, C), dtype=np.float64)
            for f, t, l, r, a in stumps:
                p = np.where(X_val[:, f] <= t, l, r)
                scores[np.arange(n_val), p] += a
            val_accs.append(np.mean(np.argmax(scores, axis=1) == y_val))
        else:
            val_accs.append(0.0)
    
    best_M = int(np.argmax(val_accs)) + 1 if val_accs else len(stumps)
    stumps = stumps[:best_M]
    
    weights = np.ones(n, dtype=np.float64) / n
    final_stumps = []
    for _ in range(best_M):
        stump, err = find_best_stump(X, y, weights, C)
        if stump is None or err >= 1.0 - 1.0/C or err <= 0:
            break
        feat, thresh, lc, rc = stump
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        final_stumps.append((feat, thresh, lc, rc, alpha))
        preds = np.where(X[:, feat] <= thresh, lc, rc)
        weights *= np.exp(alpha * (preds != y).astype(np.float64))
        weights /= weights.sum()
    
    T = np.zeros((d, 256, C), dtype=np.float32)
    for feat, thresh, lc, rc, alpha in final_stumps:
        T[feat, :thresh+1, lc] += alpha
        T[feat, thresh+1:, rc] += alpha
    
    b1 = np.zeros(C, dtype=np.float32)
    for c in range(C):
        b1[c] = math.log(max(1, np.sum(y == c)) / n)
    
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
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