```hypothesis
Family: label-anomfeat (linear classifier on 20 hand-crafted temporal features).
Why: The anomalies (spike, level shift, frequency change) create distinct signatures in mean, variance, deltas, and autocorrelation that a linear model on raw bytes cannot capture efficiently. Fixed features avoid learned embedding tables, reducing weights to ~340 bytes and inference to a few hundred FLOPs.
Failure: If dev accuracy does not exceed label-linear by ≥1% (absolute) or if inference cost exceeds 2× label-linear.
```

```python
"""label-anomfeat: linear classifier on hand-crafted features for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (20): mean, std, min, max, range, mad, frac>mean+2std, frac<mean-2std,
mean_diff_halves, std_diff_halves, mean_abs_delta, std_delta, max_abs_delta,
frac_large_delta, delta_energy, zero_crossings, acf1, acf2, acf4, acf8.
Exported: magic 0x414E4F4D, n_feat, n_class, feat_mean[n_feat], feat_std[n_feat], W[n_feat,n_class], b[n_class]."""
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"
N_FEAT = 20
N_CLASS = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)  # work in byte space
    # basic stats
    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-6
    f[:,0] = mean
    f[:,1] = std
    f[:,2] = x.min(axis=1)
    f[:,3] = x.max(axis=1)
    f[:,4] = f[:,3] - f[:,2]  # range
    f[:,5] = np.mean(np.abs(x - mean[:,None]), axis=1)  # mad
    # fractions beyond 2 std
    upper = mean + 2*std
    lower = mean - 2*std
    f[:,6] = np.mean(x > upper[:,None], axis=1)
    f[:,7] = np.mean(x < lower[:,None], axis=1)
    # half-window differences
    first = x[:,:32]
    second = x[:,32:]
    f[:,8] = first.mean(axis=1) - second.mean(axis=1)
    f[:,9] = first.std(axis=1) - second.std(axis=1)
    # deltas
    d = x[:,1:] - x[:,:-1]  # (n,63)
    abs_d = np.abs(d)
    f[:,10] = abs_d.mean(axis=1)
    f[:,11] = d.std(axis=1) + 1e-6
    f[:,12] = abs_d.max(axis=1)
    f[:,13] = np.mean(abs_d > 2*f[:,11][:,None], axis=1)
    f[:,14] = np.mean(d*d, axis=1)  # energy
    # zero crossings of (x - mean)
    centered = x - mean[:,None]
    signs = np.sign(centered)
    zero_cross = np.sum((signs[:,1:] * signs[:,:-1]) < 0, axis=1)
    f[:,15] = zero_cross.astype(np.float32)
    # autocorrelations at lags 1,2,4,8
    var = np.sum(centered*centered, axis=1) + 1e-6
    for idx, lag in enumerate([1,2,4,8]):
        if lag < 64:
            acf = np.sum(centered[:,lag:] * centered[:,:-lag], axis=1) / var
        else:
            acf = np.zeros(n)
        f[:,16+idx] = acf
    return f

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    F = compute_features(X)
    # normalize features on training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32)
    feat_std[feat_std < 1e-6] = 1.0
    Z = (F - feat_mean) / feat_std  # (n, 20)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, N_CLASS)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(N_CLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<3i", MAGIC, N_FEAT, N_CLASS)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Computes 20 features per 64-byte window, normalizes, linear classification. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 20 || n_class != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 12 + 4L*n_feat*2 + 4L*n_feat*n_class + 4L*n_class;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *feat_mean = (float *)(hd + 3);
    float *feat_std  = feat_mean + n_feat;
    float *W = feat_std + n_feat;
    float *b = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float
        float xf[64];
        for (int j=0;j<64;j++) xf[j] = (float)xi[j];

        // mean, std
        float mean = 0.0f;
        for (int j=0;j<64;j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f;
        for (int j=0;j<64;j++) { float d = xf[j]-mean; var += d*d; }
        float std = sqrtf(var/64.0f) + 1e-6f;

        // min, max
        float xmin = xf[0], xmax = xf[0];
        for (int j=1;j<64;j++) { if (xf[j]<xmin) xmin=xf[j]; if (xf[j]>xmax) xmax=xf[j]; }

        // mad
        float mad = 0.0f;
        for (int j=0;j<64;j++) mad += fabsf(xf[j]-mean);
        mad /= 64.0f;

        // fractions beyond 2 std
        float upper = mean + 2.0f*std, lower = mean - 2.0f*std;
        int cnt_upper=0, cnt_lower=0;
        for (int j=0;j<64;j++) { if (xf[j]>upper) cnt_upper++; if (xf[j]<lower) cnt_lower++; }
        float frac_upper = cnt_upper / 64.0f;
        float frac_lower = cnt_lower / 64.0f;

        // half-window differences
        float mean1=0.0f, mean2=0.0f, var1=0.0f, var2=0.0f;
        for (int j=0;j<32;j++) mean1 += xf[j];
        for (int j=32;j<64;j++) mean2 += xf[j];
        mean1 /= 32.0f; mean2 /= 32.0f;
        for (int j=0;j<32;j++) { float d=xf[j]-mean1; var1 += d*d; }
        for (int j=32;j<64;j++) { float d=xf[j]-mean2; var2 += d*d; }
        float std1 = sqrtf(var1/32.0f), std2 = sqrtf(var2/32.0f);
        float mean_diff = mean1 - mean2;
        float std_diff = std1 - std2;

        // deltas
        float abs_delta_sum=0.0f, delta_sq_sum=0.0f, max_abs_delta=0.0f;
        float deltas[63];
        for (int j=0;j<63;j++) {
            float d = xf[j+1] - xf[j];
            deltas[j] = d;
            float ad = fabsf(d);
            abs_delta_sum += ad;
            delta_sq_sum += d*d;
            if (ad > max_abs_delta) max_abs_delta = ad;
        }
        float mean_abs_delta = abs_delta_sum / 63.0f;
        float delta_var = delta_sq_sum/63.0f - (abs_delta_sum/63.0f)*(abs_delta_sum/63.0f);
        if (delta_var < 0) delta_var = 0;
        float std_delta = sqrtf(delta_var) + 1e-6f;
        int cnt_large_delta = 0;
        for (int j=0;j<63;j++) if (fabsf(deltas[j]) > 2.0f*std_delta) cnt_large_delta++;
        float frac_large_delta = cnt_large_delta / 63.0f;
        float delta_energy = delta_sq_sum;

        // zero crossings of centered signal
        int zero_cross = 0;
        float prev_sign = (xf[0] > mean) ? 1.0f : -1.0f;
        for (int j=1;j<64;j++) {
            float cur_sign = (xf[j] > mean) ? 1.0f : -1.0f;
            if (cur_sign * prev_sign < 0) zero_cross++;
            prev_sign = cur_sign;
        }

        // autocorrelations at lags 1,2,4,8
        float acf[4] = {0};
        float centered[64];
        for (int j=0;j<64;j++) centered[j] = xf[j] - mean;
        float denom = 0.0f;
        for (int j=0;j<64;j++) denom += centered[j]*centered[j];
        denom += 1e-6f;
        int lags[4] = {1,2,4,8};
        for (int li=0; li<4; li++) {
            int lag = lags[li];
            float num = 0.0f;
            for (int j=0; j<64-lag; j++) num += centered[j]*centered[j+lag];
            acf[li] = num / denom;
        }

        // assemble feature vector
        feat[0] = mean; feat[1] = std; feat[2] = xmin; feat[3] = xmax;
        feat[4] = xmax - xmin; feat[5] = mad; feat[6] = frac_upper; feat[7] = frac_lower;
        feat[8] = mean_diff; feat[9] = std_diff;
        feat[10] = mean_abs_delta; feat[11] = std_delta; feat[12] = max_abs_delta;
        feat[13] = frac_large_delta; feat[14] = delta_energy;
        feat[15] = (float)zero_cross;
        feat[16] = acf[0]; feat[17] = acf[1]; feat[18] = acf[2]; feat[19] = acf[3];

        // normalize and classify
        for (int c=0; c<n_class; c++) logits[c] = b[c];
        for (int f=0; f<n_feat; f++) {
            float z = (feat[f] - feat_mean[f]) / feat_std[f];
            for (int c=0; c<n_class; c++) logits[c] += z * W[(long)f*n_class + c];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```