```hypothesis
Family: label-stump (AdaBoost on decision stumps over raw byte features).
Why: Adult has 6 ordinal and 8 categorical byte columns; stumps natively handle both types without one-hot expansion, capturing non-linear thresholds and category-specific effects. Inference requires only T integer comparisons and additions (≈6T bytes model), far cheaper than linear's dot product over expanded features. Tuning T on the last 20% of train.in should yield >0.8524 accuracy at <719 Ir/item.
Failure: If dev accuracy ≤ 0.8524 or Ir/item ≥ 719, the family does not improve on label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    cat_mask = 0
    for i, t in enumerate(types):
        if t == "categorical":
            cat_mask |= (1 << i)
    
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    y_bin = 2 * y - 1  # -1, +1
    
    # Validation split: last 20% in file order
    val_start = int(0.8 * n)
    X_tr, X_val = X[:val_start], X[val_start:]
    y_tr, y_val = y_bin[:val_start], y_bin[val_start:]
    n_tr = X_tr.shape[0]
    
    T_candidates = [10, 20, 50, 100, 200, 500]
    best_T = T_candidates[0]
    best_val_acc = -1.0
    
    for T in T_candidates:
        weights = np.ones(n_tr, dtype=np.float64) / n_tr
        stumps = []
        
        for _ in range(T):
            best_err = 1.0
            best_feat = 0
            best_thresh = 0
            best_pred = None
            
            for feat in range(d):
                vals = X_tr[:, feat]
                is_cat = (cat_mask >> feat) & 1
                unique_vals = np.unique(vals)
                
                if is_cat:
                    for thresh in unique_vals:
                        pred = (vals == thresh).astype(np.float64) * 2 - 1
                        err = np.sum(weights * (pred != y_tr))
                        if err < best_err - 1e-12:
                            best_err = err
                            best_feat = feat
                            best_thresh = thresh
                            best_pred = pred
                else:
                    for thresh in unique_vals[:-1]:
                        pred = (vals > thresh).astype(np.float64) * 2 - 1
                        err = np.sum(weights * (pred != y_tr))
                        if err < best_err - 1e-12:
                            best_err = err
                            best_feat = feat
                            best_thresh = thresh
                            best_pred = pred
            
            if best_err >= 0.5 or best_pred is None:
                while len(stumps) < T:
                    stumps.append((0, 0, 0.0))
                break
            
            alpha = 0.5 * np.log((1.0 - best_err) / best_err)
            if best_err == 0:
                alpha = 10.0
            stumps.append((best_feat, best_thresh, alpha))
            
            weights *= np.exp(-alpha * y_tr * best_pred)
            weights /= np.sum(weights)
        
        # Validation accuracy
        if len(X_val) > 0:
            scores = np.zeros(len(X_val), dtype=np.float64)
            for feat, thresh, alpha in stumps:
                if alpha == 0:
                    continue
                vals = X_val[:, feat]
                is_cat = (cat_mask >> feat) & 1
                if is_cat:
                    cond = (vals == thresh).astype(np.float64)
                else:
                    cond = (vals > thresh).astype(np.float64)
                scores += alpha * cond
            preds = (scores > 0).astype(np.int64)
            acc = np.mean(preds == (y_val + 1) // 2)
        else:
            acc = 0.0
        
        if acc > best_val_acc:
            best_val_acc = acc
            best_T = T
    
    # Retrain on full data with best_T
    weights = np.ones(n, dtype=np.float64) / n
    stumps = []
    for _ in range(best_T):
        best_err = 1.0
        best_feat = 0
        best_thresh = 0
        best_pred = None
        
        for feat in range(d):
            vals = X[:, feat]
            is_cat = (cat_mask >> feat) & 1
            unique_vals = np.unique(vals)
            
            if is_cat:
                for thresh in unique_vals:
                    pred = (vals == thresh).astype(np.float64) * 2 - 1
                    err = np.sum(weights * (pred != y_bin))
                    if err < best_err - 1e-12:
                        best_err = err
                        best_feat = feat
                        best_thresh = thresh
                        best_pred = pred
            else:
                for thresh in unique_vals[:-1]:
                    pred = (vals > thresh).astype(np.float64) * 2 - 1
                    err = np.sum(weights * (pred != y_bin))
                    if err < best_err - 1e-12:
                        best_err = err
                        best_feat = feat
                        best_thresh = thresh
                        best_pred = pred
        
        if best_err >= 0.5 or best_pred is None:
            while len(stumps) < best_T:
                stumps.append((0, 0, 0.0))
            break
        
        alpha = 0.5 * np.log((1.0 - best_err) / best_err)
        if best_err == 0:
            alpha = 10.0
        stumps.append((best_feat, best_thresh, alpha))
        
        weights *= np.exp(-alpha * y_bin * best_pred)
        weights /= np.sum(weights)
    
    # Write weights.bin: magic(4), d(4), T(4), cat_mask(2), reserved(2), then T*(feat:1, thresh:1, alpha:4)
    magic = 0x53545550  # 'STUP'
    T_actual = len(stumps)
    header = struct.pack("<IIHHH", magic, d, T_actual, cat_mask, 0)
    body = bytearray()
    for feat, thresh, alpha in stumps:
        body.append(feat)
        body.append(thresh)
        body.extend(struct.pack("<f", alpha))
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8)&255, (k>>16)&255, (k>>24)&255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *w = slurp(argv[1], &nw);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    
    uint32_t magic = w[0] | (w[1]<<8) | (w[2]<<16) | ((uint32_t)w[3]<<24);
    if (magic != 0x53545550) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    
    int32_t d = (int32_t)(w[4] | (w[5]<<8) | (w[6]<<16) | ((uint32_t)w[7]<<24));
    int32_t T = (int32_t)(w[8] | (w[9]<<8) | (w[10]<<16) | ((uint32_t)w[11]<<24));
    uint16_t cat_mask = w[12] | (w[13]<<8);
    
    if (d != 14) { fprintf(stderr, "bad weights: d=%d expected 14\n", d); return 3; }
    if (T < 0) { fprintf(stderr, "bad weights: T negative\n"); return 3; }
    
    long expected = 16 + (long)T * 6;
    if (nw != expected) { fprintf(stderr, "bad weights: size %ld != %ld\n", nw, expected); return 3; }
    
    const unsigned char *stumps = w + 16;
    long pos = 0;
    
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        float score = 0.0f;
        for (int t = 0; t < T; t++) {
            unsigned char feat = stumps[t*6 + 0];
            unsigned char thresh = stumps[t*6 + 1];
            float alpha;
            memcpy(&alpha, stumps + t*6 + 2, 4);
            
            if (alpha == 0.0f) continue;
            
            unsigned char xval = xi[feat];
            int cond = (cat_mask & (1 << feat)) ? (xval == thresh) : (xval > thresh);
            score += alpha * cond;
        }
        
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    
    return 0;
}
```