```hypothesis
Family: label-boost (AdaBoost.SAMME with decision stumps on ordinal pixel features).
Why: Decision stumps capture univariate non-linearities (e.g., pixel intensity thresholds) that linear models miss, and SAMME combines them into a strong multiclass classifier. The 8x8 optdigits pixels have clear threshold effects (ink vs no ink). Inference is just T threshold checks and weighted votes, faster than matrix multiplies.
Failure: If validation accuracy plateaus below label-linear (0.9613) or inference cost exceeds label-linear due to large T needed.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
CANDIDATE_T = [50, 100, 150, 200, 250, 300, 400, 500]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_boost(X, y, C, T, weights=None):
    n, d = X.shape
    if weights is None:
        weights = np.ones(n, dtype=np.float64) / n
    feat_arr = np.zeros(T, dtype=np.uint8)
    thresh_arr = np.zeros(T, dtype=np.uint8)
    cl_arr = np.zeros(T, dtype=np.uint8)
    cr_arr = np.zeros(T, dtype=np.uint8)
    alpha_arr = np.zeros(T, dtype=np.float32)

    for t in range(T):
        weights = weights / weights.sum()
        best_err = 1.0
        best_j = 0
        best_th = 0
        best_cl = 0
        best_cr = 0

        for j in range(d):
            xj = X[:, j]
            for th in range(16):
                mask = xj <= th
                if np.any(mask):
                    w_left = weights[mask]
                    y_left = y[mask]
                    counts = np.bincount(y_left, weights=w_left, minlength=C)
                    cl = int(np.argmax(counts))
                else:
                    cl = 0
                if np.any(~mask):
                    w_right = weights[~mask]
                    y_right = y[~mask]
                    counts = np.bincount(y_right, weights=w_right, minlength=C)
                    cr = int(np.argmax(counts))
                else:
                    cr = 0
                pred = np.where(mask, cl, cr)
                err = np.sum(weights[pred != y])
                if err < best_err:
                    best_err = err
                    best_j = j
                    best_th = th
                    best_cl = cl
                    best_cr = cr
                    if err == 0:
                        break
            if best_err == 0:
                break

        if best_err >= 1.0 - 1.0 / C or best_err == 0:
            for tt in range(t, T):
                feat_arr[tt] = 0
                thresh_arr[tt] = 0
                cl_arr[tt] = 0
                cr_arr[tt] = 0
                alpha_arr[tt] = 0.0
            break

        alpha = math.log((1.0 - best_err) / best_err) + math.log(C - 1)
        mask = X[:, best_j] <= best_th
        pred = np.where(mask, best_cl, best_cr)
        weights *= np.exp(alpha * (pred != y).astype(np.float64))

        feat_arr[t] = best_j
        thresh_arr[t] = best_th
        cl_arr[t] = best_cl
        cr_arr[t] = best_cr
        alpha_arr[t] = alpha

    return feat_arr, thresh_arr, cl_arr, cr_arr, alpha_arr


def predict_boost(X, feat, thresh, cl, cr, alpha):
    n = X.shape[0]
    T = len(alpha)
    C = 10
    scores = np.zeros((n, C), dtype=np.float32)
    for t in range(T):
        if alpha[t] == 0:
            break
        mask = X[:, feat[t]] <= thresh[t]
        pred = np.where(mask, cl[t], cr[t])
        np.add.at(scores, (np.arange(n), pred), alpha[t])
    return np.argmax(scores, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    n_val = n // 5
    n_train = n - n_val
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    best_T = CANDIDATE_T[0]
    best_acc = -1.0

    for T in CANDIDATE_T:
        feat, thresh, cl, cr, alpha = train_boost(X_train, y_train, C, T)
        y_pred = predict_boost(X_val, feat, thresh, cl, cr, alpha)
        acc = np.mean(y_pred == y_val)
        if acc > best_acc:
            best_acc = acc
            best_T = T

    feat, thresh, cl, cr, alpha = train_boost(X, y, C, best_T)

    magic = 0x424F4F53
    out = struct.pack("<4i", magic, d, C, best_T)
    out += feat.tobytes()
    out += thresh.tobytes()
    out += cl.tobytes()
    out += cr.tobytes()
    out += alpha.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x424F4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], T = hd[3];
    if (C != 10 || d != 64 || T <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    if (nw != 16 + 8L * T) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *feat = wb + 16;
    unsigned char *thresh = feat + T;
    unsigned char *cl = thresh + T;
    unsigned char *cr = cl + T;
    float *alpha = (float *)(cr + T);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int t = 0; t < T; t++) {
            float a = alpha[t];
            if (a == 0.0f) break;
            unsigned char f = feat[t];
            unsigned char val = xi[f];
            unsigned char pred = (val <= thresh[t]) ? cl[t] : cr[t];
            scores[pred] += a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```