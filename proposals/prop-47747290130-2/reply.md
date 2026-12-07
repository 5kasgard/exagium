```hypothesis
Family: label-adaboost (AdaBoost with decision stumps on raw byte features).
Why: Adult has non-linear feature interactions (e.g., education×occupation, capital-gain×hours) that linear models miss; stumps capture these via axis-aligned splits. Inference is ultra-fast (100 threshold checks, ~500 Ir/item) and weights are tiny (~1 KB). The raw byte encoding (ordinal=quantile bins, categorical=indices) makes ordinal thresholds meaningful and categorical equality tests effective.
Failure: If dev accuracy ≤ 0.855 at ≥ 1000 Ir/item, the model doesn't justify its complexity over label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
T = 100  # number of stumps

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    y = np.where(y_bytes == 0, -1, 1).astype(np.float32)
    d = card["input"]["bytes"]
    C = card["classes"]
    feature_types = np.array([0 if t == "ordinal" else 1 for t in card["input"]["types"]], dtype=np.uint8)
    
    n = X.shape[0]
    weights = np.full(n, 1.0 / n, dtype=np.float32)
    
    stumps = []
    
    for _ in range(T):
        best_err = 1.0
        best_feat = -1
        best_thresh = 0
        best_polarity = 1
        
        total_pos = np.sum(weights * (y == 1))
        total_neg = np.sum(weights * (y == -1))
        
        for j in range(d):
            x = X[:, j]
            if feature_types[j] == 0:
                order = np.argsort(x, kind='stable')
                x_s = x[order]
                y_s = y[order]
                w_s = weights[order]
                
                w_pos = w_s * (y_s == 1)
                w_neg = w_s * (y_s == -1)
                cum_pos = np.cumsum(w_pos)
                cum_neg = np.cumsum(w_neg)
                
                unique_vals, first_idx = np.unique(x_s, return_index=True)
                
                left_neg = np.zeros_like(unique_vals, dtype=np.float32)
                left_pos = np.zeros_like(unique_vals, dtype=np.float32)
                mask = first_idx > 0
                if np.any(mask):
                    idx = first_idx[mask] - 1
                    left_neg[mask] = cum_neg[idx]
                    left_pos[mask] = cum_pos[idx]
                right_pos = total_pos - left_pos
                right_neg = total_neg - left_neg
                
                err1 = left_neg + right_pos
                err2 = left_pos + right_neg
                
                min_err1 = np.min(err1) if len(err1) > 0 else 1.0
                min_err2 = np.min(err2) if len(err2) > 0 else 1.0
                
                if min_err1 <= min_err2:
                    local_best_err = min_err1
                    local_polarity = 1
                    best_idx = np.argmin(err1)
                    best_thresh_local = unique_vals[best_idx]
                else:
                    local_best_err = min_err2
                    local_polarity = -1
                    best_idx = np.argmin(err2)
                    best_thresh_local = unique_vals[best_idx]
                
                if total_pos < local_best_err:
                    local_best_err = total_pos
                    local_polarity = -1
                    best_thresh_local = 0
                if total_neg < local_best_err:
                    local_best_err = total_neg
                    local_polarity = 1
                    best_thresh_local = 256
                
                if local_best_err < best_err:
                    best_err = local_best_err
                    best_feat = j
                    best_thresh = best_thresh_local
                    best_polarity = local_polarity
            else:
                cats = np.unique(x)
                sum_w = np.bincount(x, weights=weights, minlength=256).astype(np.float32)
                sum_w_pos = np.bincount(x, weights=weights * (y == 1), minlength=256).astype(np.float32)
                sum_w_neg = np.bincount(x, weights=weights * (y == -1), minlength=256).astype(np.float32)
                
                err1 = sum_w_neg[cats] + (total_pos - sum_w_pos[cats])
                err2 = sum_w_pos[cats] + (total_neg - sum_w_neg[cats])
                
                min_err1 = np.min(err1) if len(err1) > 0 else 1.0
                min_err2 = np.min(err2) if len(err2) > 0 else 1.0
                
                if min_err1 <= min_err2:
                    local_best_err = min_err1
                    local_polarity = 1
                    best_cat_idx = np.argmin(err1)
                    best_thresh_local = cats[best_cat_idx]
                else:
                    local_best_err = min_err2
                    local_polarity = -1
                    best_cat_idx = np.argmin(err2)
                    best_thresh_local = cats[best_cat_idx]
                
                if local_best_err < best_err:
                    best_err = local_best_err
                    best_feat = j
                    best_thresh = best_thresh_local
                    best_polarity = local_polarity
        
        if best_feat == -1 or best_err >= 0.5:
            break
        
        alpha = 0.5 * np.log((1.0 - best_err) / best_err)
        signed_alpha = alpha * best_polarity
        
        stumps.append((best_feat, best_thresh, signed_alpha))
        
        x_best = X[:, best_feat]
        if feature_types[best_feat] == 0:
            h = np.where(x_best < best_thresh, 1.0, -1.0)
        else:
            h = np.where(x_best == best_thresh, 1.0, -1.0)
        
        weights *= np.exp(-signed_alpha * y * h)
        weights /= np.sum(weights)
    
    T_actual = len(stumps)
    header = struct.pack("<4i", 0x41444142, d, T_actual, C)
    header += feature_types.tobytes()
    stump_data = bytearray()
    for feat_idx, thresh, alpha in stumps:
        stump_data.append(feat_idx)
        stump_data.extend(struct.pack("<H", thresh))
        stump_data.extend(struct.pack("<f", alpha))
    
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(stump_data)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 + 14) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x41444142) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1];
    int T = hd[2];
    int C = hd[3];
    if (d != 14 || C != 2) { fprintf(stderr, "bad weights: d=%d C=%d\n", d, C); return 3; }
    unsigned char *feature_types = wb + 16;
    if (nw != 16 + 14 + T * 7) { fprintf(stderr, "bad weights size: expected %d got %ld\n", 16+14+T*7, nw); return 3; }
    
    unsigned char *stumps = wb + 16 + 14;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        float score = 0.0f;
        for (int t = 0; t < T; t++) {
            unsigned char *st = stumps + t * 7;
            uint8_t feat_idx = st[0];
            uint16_t thresh = st[1] | (st[2] << 8);
            float alpha = *(float*)(st + 3);
            
            uint8_t feat_val = xi[feat_idx];
            float h = (feature_types[feat_idx] == 0) ?
                (feat_val < thresh ? 1.0f : -1.0f) :
                (feat_val == thresh ? 1.0f : -1.0f);
            score += alpha * h;
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```