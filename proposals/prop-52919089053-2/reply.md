```hypothesis
Family: anomfeat_mlp (feature-based MLP for anomaly detection). Handcrafted temporal features (robust statistics, differences, autocorrelations, split-halves) capture spikes, level shifts, and frequency changes better than per-position linear models. A small 1-hidden-layer MLP (22→16→2) on these features should exceed label-linear's ~0.97 accuracy at ~2k instructions/item. Failure would be dev accuracy ≤0.97 or instructions >10k.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
N_FEAT, N_HID, N_CLASS = 22, 16, 2
MAGIC = 0x414E4F4D  # 'ANOM'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # encoding: (x+4)/8*255 rounded and clipped to 0..255
    # inverse: x = byte * 8/255 - 4
    return (arr.astype(np.float32) * (8.0 / 255.0) - 4.0)

def compute_features(x):  # x: (n, 64) float32
    n = x.shape[0]
    feats = np.zeros((n, N_FEAT), np.float32)
    for i in range(n):
        xi = x[i]
        # basic stats
        mu = xi.mean()
        sd = xi.std() or 1.0
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = xi.max()
        feats[i, 3] = xi.min()
        # median & MAD
        sorted_xi = np.sort(xi)
        med = sorted_xi[32]  # 64 samples, median at 32 (0-indexed)
        mad = np.median(np.abs(xi - med))
        feats[i, 4] = med
        feats[i, 5] = mad
        # first differences
        d1 = xi[1:] - xi[:-1]
        feats[i, 6] = d1.mean()
        feats[i, 7] = d1.std() or 1.0
        feats[i, 8] = d1.max()
        feats[i, 9] = d1.min()
        ad1 = np.abs(d1)
        feats[i, 10] = ad1.mean()
        feats[i, 11] = ad1.max()
        # second differences
        d2 = d1[1:] - d1[:-1]
        feats[i, 12] = d2.mean()
        feats[i, 13] = d2.std() or 1.0
        feats[i, 14] = np.abs(d2).max()
        # autocorrelations
        xc = xi - mu
        var = (xc * xc).sum()
        for li, lag in enumerate([1, 2, 4, 8]):
            if var > 0:
                feats[i, 15 + li] = (xc[:-lag] * xc[lag:]).sum() / var
            else:
                feats[i, 15 + li] = 0.0
        # split halves
        h = 32
        feats[i, 19] = xi[:h].mean() - xi[h:].mean()
        feats[i, 20] = xi[:h].std() - xi[h:].std()
        # spike count (|x - med| > 5 * mad)
        if mad > 0:
            feats[i, 21] = np.sum(np.abs(xi - med) > 5.0 * mad)
        else:
            feats[i, 21] = 0.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == N_CLASS
    
    X = bytes_to_float(X_bytes)
    Z = compute_features(X)  # (n, 22)
    
    # normalize features
    f_mu = Z.mean(axis=0)
    f_sd = Z.std(axis=0)
    f_sd[f_sd == 0] = 1.0
    Z = (Z - f_mu) / f_sd
    
    n, k = Z.shape
    assert k == N_FEAT
    
    rng = np.random.default_rng(SEED)
    # init
    W1 = (rng.uniform(-1, 1, (k, N_HID)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(N_HID, np.float32)
    W2 = (rng.uniform(-1, 1, (N_HID, C)) * math.sqrt(6.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + grad
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backprop
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU grad
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    # pack weights
    # magic, version, n_feat, n_hid, n_class
    header = struct.pack("<5i", MAGIC, 1, N_FEAT, N_HID, N_CLASS)
    body = (
        f_mu.astype("<f4").tobytes() +
        f_sd.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

// insertion sort for median (n=64 small)
static void sort_f32(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j+1] = a[j]; j--; }
        a[j+1] = key;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights magic/ver\n"); return 3; }
    int n_feat = hd[2], n_hid = hd[3], n_class = hd[4];
    if (n_feat != 22 || n_hid != 16 || n_class != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)n_feat*2*4 + (long)n_feat*n_hid*4 + n_hid*4 + (long)n_hid*n_class*4 + n_class*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    
    const float *ptr = (const float *)(hd + 5);
    const float *f_mu = ptr; ptr += n_feat;
    const float *f_sd = ptr; ptr += n_feat;
    const float *W1 = ptr; ptr += (long)n_feat * n_hid;
    const float *b1 = ptr; ptr += n_hid;
    const float *W2 = ptr; ptr += (long)n_hid * n_class;
    const float *b2 = ptr;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * n_hid);
    float *logits = malloc(sizeof(float) * n_class);
    float xf[64];
    float sorted[64];
    float d1[63], d2[62];
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // bytes to float
        for (int j = 0; j < 64; j++) xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        
        // features
        float sum = 0, sum2 = 0;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xf[j];
            sum += v; sum2 += v*v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
            sorted[j] = v;
        }
        float mu = sum / 64.0f;
        float sd = sqrtf(fmaxf(sum2/64.0f - mu*mu, 1e-6f));
        sort_f32(sorted, 64);
        float med = sorted[32];
        float mad_sum = 0;
        for (int j = 0; j < 64; j++) mad_sum += fabsf(xf[j] - med);
        float mad = mad_sum / 64.0f;  // mean abs dev from median (approx MAD)
        
        feat[0] = mu; feat[1] = sd; feat[2] = maxv; feat[3] = minv; feat[4] = med; feat[5] = mad;
        
        // first diff
        float d1_sum = 0, d1_sum2 = 0, d1_max = -1e9, d1_min = 1e9, ad1_sum = 0, ad1_max = 0;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            d1[j] = d;
            d1_sum += d; d1_sum2 += d*d;
            if (d > d1_max) d1_max = d;
            if (d < d1_min) d1_min = d;
            float ad = fabsf(d);
            ad1_sum += ad; if (ad > ad1_max) ad1_max = ad;
        }
        float d1_mu = d1_sum / 63.0f;
        float d1_sd = sqrtf(fmaxf(d1_sum2/63.0f - d1_mu*d1_mu, 1e-6f));
        feat[6] = d1_mu; feat[7] = d1_sd; feat[8] = d1_max; feat[9] = d1_min; feat[10] = ad1_sum/63.0f; feat[11] = ad1_max;
        
        // second diff
        float d2_sum = 0, d2_sum2 = 0, ad2_max = 0;
        for (int j = 0; j < 62; j++) {
            float d = d1[j+1] - d1[j];
            d2[j] = d;
            d2_sum += d; d2_sum2 += d*d;
            float ad = fabsf(d); if (ad > ad2_max) ad2_max = ad;
        }
        float d2_mu = d2_sum / 62.0f;
        float d2_sd = sqrtf(fmaxf(d2_sum2/62.0f - d2_mu*d2_mu, 1e-6f));
        feat[12] = d2_mu; feat[13] = d2_sd; feat[14] = ad2_max;
        
        // autocorr lags 1,2,4,8
        float var = 0;
        for (int j = 0; j < 64; j++) { float xc = xf[j] - mu; var += xc*xc; }
        int lags[4] = {1,2,4,8};
        for (int li = 0; li < 4; li++) {
            int lag = lags[li];
            float ac = 0;
            if (var > 0) {
                for (int j = 0; j < 64-lag; j++) ac += (xf[j]-mu)*(xf[j+lag]-mu);
                ac /= var;
            }
            feat[15+li] = ac;
        }
        
        // split halves
        float sum_fh = 0, sum2_fh = 0, sum_sh = 0, sum2_sh = 0;
        for (int j = 0; j < 32; j++) { sum_fh += xf[j]; sum2_fh += xf[j]*xf[j]; }
        for (int j = 32; j < 64; j++) { sum_sh += xf[j]; sum2_sh += xf[j]*xf[j]; }
        float mu_fh = sum_fh/32.0f, mu_sh = sum_sh/32.0f;
        float sd_fh = sqrtf(fmaxf(sum2_fh/32.0f - mu_fh*mu_fh, 1e-6f));
        float sd_sh = sqrtf(fmaxf(sum2_sh/32.0f - mu_sh*mu_sh, 1e-6f));
        feat[19] = mu_fh - mu_sh;
        feat[20] = sd_fh - sd_sh;
        
        // spike count
        int spikes = 0;
        if (mad > 0) {
            float thresh = 5.0f * mad;
            for (int j = 0; j < 64; j++) if (fabsf(xf[j] - med) > thresh) spikes++;
        }
        feat[21] = (float)spikes;
        
        // normalize
        for (int j = 0; j < n_feat; j++) feat[j] = (feat[j] - f_mu[j]) / f_sd[j];
        
        // MLP forward: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < n_hid; h++) {
            float acc = b1[h];
            for (int j = 0; j < n_feat; j++) acc += feat[j] * W1[(long)j * n_hid + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < n_class; c++) {
            float acc = b2[c];
            for (int h = 0; h < n_hid; h++) acc += hidden[h] * W2[(long)h * n_class + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < n_class; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```