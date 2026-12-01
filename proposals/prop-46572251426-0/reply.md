```hypothesis
Family: label-boost (AdaBoost with decision stumps on raw byte features).
Why: Decision stumps capture non-linear per-feature thresholds and categorical equalities, which suit the mixed ordinal/categorical Adult data. AdaBoost combines them additively, often outperforming linear models with minimal inference cost (only a few hundred stumps). The model is deterministic, trains fast, and inference is a simple loop over stumps with branchless conditionals.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-mlp16 (~2300 Ir/item), the family does not meet its goal.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_STUMPS = 200  # upper bound for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int8)
    y = np.where(y == 0, -1, 1)  # -1 / +1
    n, d = X.shape
    types = card["input"]["types"]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    # Precompute possible split points per feature
    # ordinal: thresholds 0..254 (<=), categorical: values 0..255 (==)
    split_points = []
    for t in types:
        if t == "ordinal":
            split_points.append((0, list(range(255))))   # (type_id, thresholds)
        else:
            split_points.append((1, list(range(256))))   # (type_id, values)

    best_T = 1
    best_acc = -1.0
    best_stumps = None

    # We'll train incrementally and evaluate on tune set
    w = np.ones(n_tr, dtype=np.float64) / n_tr
    stumps = []  # each: (feat, split_type, threshold, alpha)

    for T in range(1, MAX_STUMPS + 1):
        # Find best stump
        best_err = 1.0
        best_feat = 0
        best_stype = 0
        best_thresh = 0
        best_polarity = 1  # +1 means condition true -> +1, false -> -1

        for feat in range(d):
            stype, vals = split_points[feat]
            col = X_tr[:, feat]
            if stype == 0:  # ordinal <= threshold
                for thresh in vals:
                    cond = (col <= thresh)
                    # Try both polarities
                    for pol in (1, -1):
                        pred = np.where(cond, pol, -pol)
                        err = np.sum(w * (pred != y_tr))
                        if err < best_err:
                            best_err = err
                            best_feat = feat
                            best_stype = stype
                            best_thresh = thresh
                            best_polarity = pol
            else:  # categorical == value
                for val in vals:
                    cond = (col == val)
                    for pol in (1, -1):
                        pred = np.where(cond, pol, -pol)
                        err = np.sum(w * (pred != y_tr))
                        if err < best_err:
                            best_err = err
                            best_feat = feat
                            best_stype = stype
                            best_thresh = val
                            best_polarity = pol

        if best_err >= 0.5:
            break
        alpha = 0.5 * math.log((1.0 - best_err) / best_err)
        stumps.append((best_feat, best_stype, best_thresh, alpha * best_polarity))

        # Update weights
        col = X_tr[:, best_feat]
        if best_stype == 0:
            cond = (col <= best_thresh)
        else:
            cond = (col == best_thresh)
        pred = np.where(cond, best_polarity, -best_polarity)
        w *= np.exp(-alpha * y_tr * pred)
        w /= np.sum(w)

        # Evaluate on tune set
        if X_tune.size > 0:
            tune_pred = np.zeros(X_tune.shape[0], dtype=np.float64)
            for (feat, stype, thresh, alpha_pol) in stumps:
                col = X_tune[:, feat]
                if stype == 0:
                    cond = (col <= thresh)
                else:
                    cond = (col == thresh)
                tune_pred += np.where(cond, alpha_pol, -alpha_pol)
            tune_pred = np.where(tune_pred > 0, 1, -1)
            acc = np.mean(tune_pred == y_tune)
            if acc > best_acc:
                best_acc = acc
                best_T = T
                best_stumps = stumps.copy()

    # If no tune improvement, use all stumps
    if best_stumps is None:
        best_stumps = stumps
        best_T = len(stumps)

    # Retrain on full data with best_T
    # We'll just retrain from scratch for simplicity (deterministic)
    X_full, y_full = X, y
    n_full = n
    w = np.ones(n_full, dtype=np.float64) / n_full
    final_stumps = []
    for _ in range(best_T):
        best_err = 1.0
        best_feat = 0
        best_stype = 0
        best_thresh = 0
        best_polarity = 1
        for feat in range(d):
            stype, vals = split_points[feat]
            col = X_full[:, feat]
            if stype == 0:
                for thresh in vals:
                    cond = (col <= thresh)
                    for pol in (1, -1):
                        pred = np.where(cond, pol, -pol)
                        err = np.sum(w * (pred != y_full))
                        if err < best_err:
                            best_err = err
                            best_feat = feat
                            best_stype = stype
                            best_thresh = thresh
                            best_polarity = pol
            else:
                for val in vals:
                    cond = (col == val)
                    for pol in (1, -1):
                        pred = np.where(cond, pol, -pol)
                        err = np.sum(w * (pred != y_full))
                        if err < best_err:
                            best_err = err
                            best_feat = feat
                            best_stype = stype
                            best_thresh = val
                            best_polarity = pol
        if best_err >= 0.5:
            break
        alpha = 0.5 * math.log((1.0 - best_err) / best_err)
        final_stumps.append((best_feat, best_stype, best_thresh, alpha * best_polarity))
        col = X_full[:, best_feat]
        if best_stype == 0:
            cond = (col <= best_thresh)
        else:
            cond = (col == best_thresh)
        pred = np.where(cond, best_polarity, -best_polarity)
        w *= np.exp(-alpha * y_full * pred)
        w /= np.sum(w)

    # Write weights.bin
    # Magic: 0x41444142 ("ADAB"), d, T, then per stump: feat(u8), stype(u8), thresh(u8), pad(u8), alpha(f32)
    magic = 0x41444142
    T = len(final_stumps)
    out = struct.pack("<3i", magic, d, T)
    for (feat, stype, thresh, alpha) in final_stumps:
        out += struct.pack("<BBBf", feat, stype, thresh, alpha)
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
    if (nw < 12 || hd[0] != 0x41444142) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], T = hd[2];
    if (d != 14 || T < 1 || nw != 12 + (long)T * 8) { fprintf(stderr, "bad weights size\n"); return 3; }

    struct Stump { uint8_t feat, stype, thresh, pad; float alpha; };
    const struct Stump *stumps = (const struct Stump *)(hd + 3);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float sum = 0.0f;
        for (int t = 0; t < T; t++) {
            const struct Stump *st = &stumps[t];
            uint8_t val = xi[st->feat];
            int cond = (st->stype == 0) ? (val <= st->thresh) : (val == st->thresh);
            sum += cond ? st->alpha : -st->alpha;
        }
        out_byte = (sum > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```