```hypothesis
Family: label-dft. Anomalies in noisy sinusoids (spike, level shift, frequency change) distort the spectral signature: spikes spread energy broadband, level shifts boost DC, frequency changes split peaks. A 33-bin DFT (64-sample) captures this; 5 spectral features (DC, peak, flatness, HF ratio, total power) + logistic regression should exceed label-linear's raw-byte linear model. If dev accuracy ≤ label-linear, spectral features add no value for this quantization/noise level.
```
```python
"""label-dft: DFT spectral features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_BINS = 33
NUM_FEATS = 5

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def generate_tables(d, num_bins):
    n = np.arange(d, dtype=np.float32)
    k = np.arange(num_bins, dtype=np.float32)[:, None]
    angle = 2 * np.pi * k * n / d
    cos_table = np.cos(angle, dtype=np.float32)
    sin_table = np.sin(angle, dtype=np.float32)
    return cos_table, sin_table

def extract_features(x_bytes, cos_table, sin_table):
    d = x_bytes.shape[0]
    x = x_bytes.astype(np.float32)
    re = cos_table @ x
    im = sin_table @ x
    power = re * re + im * im
    dc = power[0]
    peak = power[1:].max()
    p_ac = power[1:]
    eps = 1e-10
    log_p = np.log(p_ac + eps)
    gm = np.exp(log_p.mean())
    am = p_ac.mean()
    flatness = gm / (am + eps)
    hf_power = p_ac[16:].sum()
    total_ac = p_ac.sum()
    hf_ratio = hf_power / (total_ac + eps)
    total_power = power.sum()
    return np.array([dc, peak, flatness, hf_ratio, total_power], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes_list = records(sys.argv[2])
    y_list = records(sys.argv[3])
    n_total = len(X_bytes_list)
    assert n_total == 4000
    X = np.frombuffer(b"".join(X_bytes_list), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_list], dtype=np.int64)
    n_tune = n_total // 5
    n_train = n_total - n_tune
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]
    
    cos_table, sin_table = generate_tables(d, NUM_BINS)
    
    print("Extracting features...", file=sys.stderr)
    feats_train = np.stack([extract_features(X[i], cos_table, sin_table) for i in range(n_train)])
    feats_tune = np.stack([extract_features(X[n_train + i], cos_table, sin_table) for i in range(n_tune)])
    
    feat_mean = feats_train.mean(axis=0).astype(np.float32)
    feat_std = feats_train.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    feats_train_z = (feats_train - feat_mean) / feat_std
    feats_tune_z = (feats_tune - feat_mean) / feat_std
    
    C = 2
    k = NUM_FEATS
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    print(f"Training {max_epochs} epochs...", file=sys.stderr)
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_train_z[idx], y_train[idx]
            logits = z @ W + b
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    tune_logits = feats_tune_z @ W + b
    tune_pred = tune_logits.argmax(axis=1)
    tune_acc = (tune_pred == y_tune).mean()
    print(f"Tune accuracy: {tune_acc:.4f}", file=sys.stderr)
    
    print("Retraining on full data...", file=sys.stderr)
    feats_full = np.stack([extract_features(X[i], cos_table, sin_table) for i in range(n_total)])
    feat_mean_full = feats_full.mean(axis=0).astype(np.float32)
    feat_std_full = feats_full.std(axis=0).astype(np.float32)
    feat_std_full[feat_std_full == 0] = 1.0
    feats_full_z = (feats_full - feat_mean_full) / feat_std_full
    
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n_total))
    for epoch in range(max_epochs_full):
        order = rng.permutation(n_total)
        for s in range(0, n_total, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_full_z[idx], y[idx]
            logits = z @ W + b
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    MAGIC = 0x44465431
    header = struct.pack("<5i", MAGIC, d, NUM_BINS, NUM_FEATS, C)
    out = header
    out += cos_table.astype("<f4").tobytes()
    out += sin_table.astype("<f4").tobytes()
    out += feat_mean_full.astype("<f4").tobytes()
    out += feat_std_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    
    open(sys.argv[4], "wb").write(out)
    print(f"Saved weights: {len(out)} bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
```
```c
/* label-dft: DFT spectral features + logistic regression for anomaly detection.
 * ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 20 || hd[0] != 0x44465431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_bins = hd[2], num_feats = hd[3], C = hd[4];
    if (d != 64 || num_bins != 33 || num_feats != 5 || C != 2) {
        fprintf(stderr, "bad weights params: d=%d bins=%d feats=%d C=%d\n", d, num_bins, num_feats, C); return 3;
    }
    long expected = 20 
        + (long)num_bins * d * 4 * 2
        + (long)num_feats * 4 * 2
        + (long)num_feats * C * 4
        + (long)C * 4;
    if (nw != expected) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3;
    }
    
    const float *cos_table = (const float *)(hd + 5);
    const float *sin_table = cos_table + (long)num_bins * d;
    const float *feat_mean = sin_table + (long)num_bins * d;
    const float *feat_std = feat_mean + num_feats;
    const float *W = feat_std + num_feats;
    const float *b = W + (long)num_feats * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    float *re = malloc(sizeof(float) * num_bins);
    float *im = malloc(sizeof(float) * num_bins);
    float *power = malloc(sizeof(float) * num_bins);
    float *feats = malloc(sizeof(float) * num_feats);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int bin = 0; bin < num_bins; bin++) {
            float sum_re = 0.0f, sum_im = 0.0f;
            const float *ct = cos_table + (long)bin * d;
            const float *st = sin_table + (long)bin * d;
            for (int n = 0; n < d; n++) {
                float xn = (float)xi[n];
                sum_re += xn * ct[n];
                sum_im += xn * st[n];
            }
            re[bin] = sum_re;
            im[bin] = sum_im;
            power[bin] = sum_re * sum_re + sum_im * sum_im;
        }
        
        feats[0] = power[0];
        float peak = 0.0f;
        for (int bin = 1; bin < num_bins; bin++) if (power[bin] > peak) peak = power[bin];
        feats[1] = peak;
        
        float log_sum = 0.0f, sum_p = 0.0f;
        const float eps = 1e-10f;
        for (int bin = 1; bin < num_bins; bin++) {
            float p = power[bin] + eps;
            log_sum += logf(p);
            sum_p += power[bin];
        }
        float gm = expf(log_sum / (num_bins - 1));
        float am = sum_p / (num_bins - 1);
        feats[2] = gm / (am + eps);
        
        float hf_sum = 0.0f;
        for (int bin = 16; bin < num_bins; bin++) hf_sum += power[bin];
        feats[3] = hf_sum / (sum_p + eps);
        
        float total_p = 0.0f;
        for (int bin = 0; bin < num_bins; bin++) total_p += power[bin];
        feats[4] = total_p;
        
        for (int f = 0; f < num_feats; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < num_feats; f++) {
                sum += feats[f] * W[(long)f * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    
    return 0;
}
```