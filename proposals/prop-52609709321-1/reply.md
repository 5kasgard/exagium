```hypothesis
The anomaly windows have distinct statistical signatures (mean shift, spike, frequency change) that are not well captured by per-byte linear models. A small set of handcrafted features (mean, std, differences, autocorrelations) fed into a tiny MLP (16 hidden units) should achieve >0.98 accuracy with very low inference cost (~2000 instructions/item). If dev accuracy is below 0.97, the feature set is insufficient.
```
```python
"""anofeat-mlp: Handcrafted features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses last 20% of train.in as validation
to choose hidden size H from {8,16,32,64}, then retrains on all data.
Features (F=10) computed per 64-byte window: mean, std, min, max,
mean|diff|, max|diff|, autocorr lag1, lag2, zero-crossing rate, skewness.
Exports: magic 0x414E4F4D, F, H, C=2; float32 feature_mean[F], feature_std[F],
W1[F,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [8, 16, 32, 64]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X_bytes):  # X_bytes: (N, 64) uint8
    N = X_bytes.shape[0]
    # convert to float approx original scale: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (N,64)
    feats = np.zeros((N, 10), dtype=np.float32)
    # mean, std, min, max
    feats[:,0] = X.mean(axis=1)
    feats[:,1] = X.std(axis=1)
    feats[:,2] = X.min(axis=1)
    feats[:,3] = X.max(axis=1)
    # first differences
    diff = X[:,1:] - X[:,:-1]  # (N,63)
    feats[:,4] = np.abs(diff).mean(axis=1)
    feats[:,5] = np.abs(diff).max(axis=1)
    # autocorrelation lag1, lag2 (with mean subtracted)
    Xc = X - X.mean(axis=1, keepdims=True)
    denom = (Xc * Xc).sum(axis=1) + 1e-8
    feats[:,6] = (Xc[:,:-1] * Xc[:,1:]).sum(axis=1) / denom
    feats[:,7] = (Xc[:,:-2] * Xc[:,2:]).sum(axis=1) / denom
    # zero-crossing rate on mean-subtracted
    signs = np.sign(Xc)
    zero_cross = ((signs[:,:-1] * signs[:,1:]) < 0).sum(axis=1)
    feats[:,8] = zero_cross / 63.0
    # skewness
    m3 = ((Xc)**3).mean(axis=1)
    m2 = (Xc**2).mean(axis=1)
    feats[:,9] = m3 / (m2**1.5 + 1e-8)
    return feats

def softmax_cross_entropy_grad(logits, y):
    # logits (B,C), y (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B  # (B,C)

def train_mlp(X, y, H, rng, epochs):
    N, F = X.shape
    C = 2
    # init
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # backward
            g = softmax_cross_entropy_grad(logits, yb)  # (B,C)
            gh = g @ W2.T * (h > 0)  # (B,H)
            grads = [
                xb.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h_relu.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(X, y, params):
    W1, b1, W2, b2 = params
    h = np.maximum(X @ W1 + b1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    # split: last 20% validation
    val_size = N // 5
    train_idx = np.arange(N - val_size)
    val_idx = np.arange(N - val_size, N)
    # compute features on all
    feats = compute_features(X_bytes)
    # normalize using training set only
    feat_mean = feats[train_idx].mean(axis=0)
    feat_std = feats[train_idx].std(axis=0) + 1e-8
    feats_norm = (feats - feat_mean) / feat_std
    X_train, y_train = feats_norm[train_idx], y[train_idx]
    X_val, y_val = feats_norm[val_idx], y[val_idx]
    # hyperparameter search on validation
    rng = np.random.default_rng(SEED)
    best_H, best_val_acc = None, -1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))
    for H in H_CHOICES:
        params = train_mlp(X_train, y_train, H, rng, epochs)
        val_acc = accuracy(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc, best_H = val_acc, H
    # retrain on all data with best_H
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    final_params = train_mlp(feats_norm, y, best_H, rng, epochs_full)
    W1, b1, W2, b2 = final_params
    # export
    F = feats.shape[1]
    C = 2
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, F, best_H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes. Computes 10 features, normalizes, runs tiny MLP.
 * Weights format: magic 0x414E4F4D, F, H, C=2; float32 mean[F], std[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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
    uint8_t *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wdata;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)F*4*2 + (size_t)F*H*4 + H*4 + (size_t)H*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }
    float *mean = (float*)(hd + 4);
    float *std  = mean + F;
    float *W1 = std + F;
    float *b1 = W1 + (size_t)F * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (size_t)H * C;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float: (byte/255)*8 - 4
        float sum = 0, sum2 = 0, minv = 1e9, maxv = -1e9;
        float prev = (xi[0]/255.0f)*8.0f - 4.0f;
        sum += prev; sum2 += prev*prev; minv = fminf(minv, prev); maxv = fmaxf(maxv, prev);
        float mean_abs_diff = 0, max_abs_diff = 0;
        float xc[64];
        xc[0] = prev;
        for (int j = 1; j < 64; j++) {
            float val = (xi[j]/255.0f)*8.0f - 4.0f;
            xc[j] = val;
            sum += val; sum2 += val*val;
            minv = fminf(minv, val); maxv = fmaxf(maxv, val);
            float diff = val - prev;
            float ad = fabsf(diff);
            mean_abs_diff += ad;
            max_abs_diff = fmaxf(max_abs_diff, ad);
            prev = val;
        }
        float mean_val = sum / 64.0f;
        float std_val = sqrtf(fmaxf(0.0f, sum2/64.0f - mean_val*mean_val));
        // autocorr lag1, lag2
        float denom = 0;
        for (int j = 0; j < 64; j++) {
            xc[j] -= mean_val;
            denom += xc[j]*xc[j];
        }
        denom += 1e-8f;
        float ac1 = 0, ac2 = 0;
        for (int j = 0; j < 63; j++) ac1 += xc[j]*xc[j+1];
        for (int j = 0; j < 62; j++) ac2 += xc[j]*xc[j+2];
        ac1 /= denom; ac2 /= denom;
        // zero-crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xc[j]*xc[j+1] < 0) zc++;
        float zcr = zc / 63.0f;
        // skewness
        float m3 = 0, m2 = 0;
        for (int j = 0; j < 64; j++) {
            float v = xc[j];
            m2 += v*v; m3 += v*v*v;
        }
        m2 /= 64.0f; m3 /= 64.0f;
        float skew = m3 / (powf(m2, 1.5f) + 1e-8f);
        // assemble features
        feat[0] = mean_val; feat[1] = std_val; feat[2] = minv; feat[3] = maxv;
        feat[4] = mean_abs_diff / 63.0f; feat[5] = max_abs_diff;
        feat[6] = ac1; feat[7] = ac2; feat[8] = zcr; feat[9] = skew;
        // normalize
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - mean[f]) / std[f];
        // forward: hidden = ReLU(feat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < F; f++) acc += feat[f] * W1[(size_t)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```