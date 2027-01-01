```hypothesis
Family label-anomfeat: 6 handcrafted features (mean, variance, max |Δ1|, max |Δ2|, lag‑1 autocorrelation, ΣΔ1²) + logistic regression.  
Why: anomalies are spike (±8σ), level shift (+6σ), frequency change – each strongly affects at least one feature.  
A linear model on 64×256 one‑hot bytes (16k params) overfits noise; 6 features capture the signal structure with 7 params.  
Failure: dev accuracy ≤ label‑linear or instructions/item not significantly lower.
```

```python
import json, math, struct, sys

import numpy as np

# hyper‑parameters (tuned on last 20% of train.in)
SEED = 1
LR = 3e-3
L2_GRID = [1e-5, 1e-4, 1e-3, 1e-2]
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 6), dtype=np.float32)
    x = X.astype(np.float32)
    f[:,0] = x.mean(axis=1)                       # mean
    f[:,1] = x.var(axis=1)                        # variance
    d1 = np.abs(np.diff(x, axis=1))
    f[:,2] = d1.max(axis=1)                       # max |Δ1|
    d2 = np.abs(np.diff(x, n=2, axis=1))
    f[:,3] = d2.max(axis=1)                       # max |Δ2|
    # lag‑1 autocorrelation
    xc = x - f[:,0:1]
    num = (xc[:,:-1] * xc[:,1:]).sum(axis=1)
    den = (xc**2).sum(axis=1)
    f[:,4] = np.where(den>0, num/den, 0.0)
    f[:,5] = (d1**2).sum(axis=1)                  # ΣΔ1²
    return f

def logistic_train(Z, y, C, l2, rng, max_epochs):
    n, d = Z.shape
    W = (rng.uniform(-1,1,(d,C))*math.sqrt(6.0/d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_W = (z.T @ probs) / len(yy) + l2 * W
            grad_b = probs.sum(axis=0) / len(yy)
            t += 1
            # Adam
            mW = 0.9*mW + 0.1*grad_W; vW = 0.999*vW + 0.001*grad_W*grad_W
            mb = 0.9*mb + 0.1*grad_b; vb = 0.999*vb + 0.001*grad_b*grad_b
            W -= LR * (mW/(1-0.9**t)) / (np.sqrt(vW/(1-0.999**t)) + 1e-8)
            b -= LR * (mb/(1-0.9**t)) / (np.sqrt(vb/(1-0.999**t)) + 1e-8)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tu, y_tu = X[split:], y[split:]

    f_tr = extract_features(X_tr)
    f_tu = extract_features(X_tu)

    # standardize on training split
    mu = f_tr.mean(axis=0)
    sd = f_tr.std(axis=0)
    sd[sd==0] = 1.0
    Z_tr = (f_tr - mu) / sd
    Z_tu = (f_tu - mu) / sd

    rng = np.random.default_rng(SEED)
    best_l2, best_acc = None, -1
    for l2 in L2_GRID:
        W, b = logistic_train(Z_tr, y_tr, C, l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES/len(y_tr))))
        scores = Z_tu @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_l2 = acc, l2

    # retrain on all data with best_l2
    f_all = extract_features(X)
    mu_all = f_all.mean(axis=0)
    sd_all = f_all.std(axis=0)
    sd_all[sd_all==0] = 1.0
    Z_all = (f_all - mu_all) / sd_all
    W_final, b_final = logistic_train(Z_all, y, C, best_l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES/n)))

    # write weights: magic, n_feat, mu[6], sd[6], W[6*C], b[C]
    magic = 0x414E4F4D  # "ANOM"
    n_feat = 6
    out = struct.pack("<2i", magic, n_feat)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4+4+6*4*3+2*4) { fprintf(stderr, "bad weights size\n"); return 3; }
    uint32_t *hdr = (uint32_t*)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_feat = hdr[1];
    if (n_feat != 6) { fprintf(stderr, "unexpected n_feat %d\n", n_feat); return 3; }
    float *mu = (float*)(hdr+2);
    float *sd = mu + 6;
    float *W  = sd + 6;
    float *b  = W + 6*2;  /* C=2 */
    if (nw != 4+4+6*4*3+2*4) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[6], znorm[6], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* feature extraction */
        float sum = 0.0f;
        for (int j=0;j<64;j++) sum += xi[j];
        float mean = sum / 64.0f;
        feat[0] = mean;

        float var = 0.0f, autocorr_num = 0.0f;
        float max_d1 = 0.0f, max_d2 = 0.0f, sum_sq_d1 = 0.0f;
        float prev = xi[0] - mean;
        float prev2 = 0.0f;
        for (int j=1;j<64;j++) {
            float cur = xi[j] - mean;
            var += cur*cur;
            autocorr_num += prev * cur;
            float d1 = fabsf(cur - prev);
            if (d1 > max_d1) max_d1 = d1;
            sum_sq_d1 += d1*d1;
            if (j>=2) {
                float d2 = fabsf(cur - 2*prev + prev2);
                if (d2 > max_d2) max_d2 = d2;
            }
            prev2 = prev;
            prev = cur;
        }
        var /= 64.0f;
        feat[1] = var;
        feat[2] = max_d1;
        feat[3] = max_d2;
        feat[4] = (var > 0) ? autocorr_num / (64.0f * var) : 0.0f;
        feat[5] = sum_sq_d1;

        /* normalize */
        for (int j=0;j<6;j++) znorm[j] = (feat[j] - mu[j]) / sd[j];

        /* linear scores */
        for (int c=0;c<2;c++) score[c] = b[c];
        for (int j=0;j<6;j++) {
            float z = znorm[j];
            score[0] += z * W[j*2 + 0];
            score[1] += z * W[j*2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```