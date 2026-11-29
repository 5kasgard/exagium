```hypothesis
The label-stump family uses gradient-boosted decision stumps (one-level trees) on the 64 ordinal pixels. Each stump tests one pixel against a threshold (0..15) and adds a learned weight to one class score. Boosting captures the strong univariate stroke patterns in optdigits (e.g., "pixel (3,4) > 8 ⇒ digit 1") with minimal interaction overhead. Inference is ~S comparisons and conditional adds (S≈150), far cheaper than label-linear's 640 adds. We expect >0.965 dev accuracy at <3000 Ir/item. Failure: validation accuracy ≤0.961 or Ir/item >5000.
```
```python
import json, struct, sys
import numpy as np

CANDIDATE_STUMPS = [50, 100, 150, 200, 250, 300]
REG = 1.0
SHRINKAGE = 0.1
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_stumps(X, y, X_val, y_val, max_stumps, reg, shrinkage, rng):
    n, d = X.shape
    C = 10
    scores = np.zeros((n, C), np.float32)
    val_scores = np.zeros((X_val.shape[0], C), np.float32)
    stumps = []
    
    best_val_acc = -1.0
    best_stumps = []
    
    y_onehot = np.zeros((n, C), np.float32)
    y_onehot[np.arange(n), y] = 1.0
    
    y_val_onehot = np.zeros((X_val.shape[0], C), np.float32)
    y_val_onehot[np.arange(X_val.shape[0]), y_val] = 1.0
    
    for step in range(max_stumps):
        probs = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        g = y_onehot - probs
        h = probs * (1 - probs)
        
        best_gain = -1.0
        best_split = None
        best_w_left = best_w_right = 0.0
        
        for j in range(d):
            xj = X[:, j]
            for c in range(C):
                g_c = g[:, c]
                h_c = h[:, c]
                sum_g = np.zeros(17, np.float32)
                sum_h = np.zeros(17, np.float32)
                np.add.at(sum_g, xj, g_c)
                np.add.at(sum_h, xj, h_c)
                
                cum_g = np.cumsum(sum_g)
                cum_h = np.cumsum(sum_h)
                total_g = cum_g[-1]
                total_h = cum_h[-1]
                
                for t in range(16):
                    left_g = cum_g[t]
                    left_h = cum_h[t]
                    right_g = total_g - left_g
                    right_h = total_h - left_h
                    
                    gain = 0.5 * (left_g*left_g/(left_h+reg) + right_g*right_g/(right_h+reg) - total_g*total_g/(total_h+reg))
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (j, t, c)
                        best_w_left = left_g / (left_h + reg)
                        best_w_right = right_g / (right_h + reg)
        
        if best_gain <= 0 or best_split is None:
            break
            
        j, t, c = best_split
        w_left = best_w_left * shrinkage
        w_right = best_w_right * shrinkage
        
        stumps.append((j, t, c, w_left, w_right))
        
        mask = X[:, j] <= t
        scores[mask, c] += w_left
        scores[~mask, c] += w_right
        
        mask_val = X_val[:, j] <= t
        val_scores[mask_val, c] += w_left
        val_scores[~mask_val, c] += w_right
        
        if (step + 1) in CANDIDATE_STUMPS:
            val_pred = np.argmax(val_scores, axis=1)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_stumps = stumps.copy()
    
    if not best_stumps:
        best_stumps = stumps
    
    return best_stumps

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    
    n_total = len(X_all)
    n_tune = n_total // 5
    n_train = n_total - n_tune
    
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]
    
    rng = np.random.default_rng(SEED)
    max_stumps = max(CANDIDATE_STUMPS)
    stumps = train_stumps(X_train, y_train, X_tune, y_tune, max_stumps, REG, SHRINKAGE, rng)
    
    S = len(stumps)
    C = 10
    d = 64
    out = struct.pack("<4i", 0x5354554D, S, C, d)
    for (j, t, c, wl, wr) in stumps:
        out += struct.pack("<4B2f", j, t, c, 0, wl, wr)
    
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
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x5354554D) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t S = *(int32_t*)(wb+4);
    int32_t C = *(int32_t*)(wb+8);
    int32_t d = *(int32_t*)(wb+12);
    if (C != 10 || d != 64 || S < 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + (long)S * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *stumps = wb + 16;
    
    float scores[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        
        for (int s = 0; s < S; s++) {
            unsigned char *st = stumps + (long)s * 12;
            uint8_t feat = st[0];
            uint8_t thresh = st[1];
            uint8_t cls = st[2];
            float w_left = *(float*)(st + 4);
            float w_right = *(float*)(st + 8);
            
            if (xi[feat] <= thresh) scores[cls] += w_left;
            else scores[cls] += w_right;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```