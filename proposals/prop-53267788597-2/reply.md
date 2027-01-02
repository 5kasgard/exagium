```hypothesis
Family: tsstat (time-series statistics + tiny MLP). The anomaly types (spike, level shift, frequency change) on 64-sample quantized sinusoids are classic signal-processing targets. Hand-crafted features (moments, autocorrelations, FFT bands, AR prediction errors) capture these directly; a 1-hidden-layer MLP (16 units) on ~22 normalized features adds nonlinear separation cheaply. This should beat label-linear (which treats bytes independently) and match the 0.98+ frontier at ~5k instructions/item. Failure mode: if feature extraction has a bug or the MLP overfits the 10% anomaly rate, dev accuracy drops below 0.97.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 42
HIDDEN_SIZES = [8, 16, 32]
LEARNING_RATES = [1e-3, 3e-3, 1e-2]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x):
    feats = []
    xc = x - x.mean()
    std = x.std() + 1e-8
    # basic stats
    feats.append(x.mean())
    feats.append(std)
    feats.append(x.min())
    feats.append(x.max())
    feats.append(x.max() - x.min())
    # zero crossing
    feats.append(np.sum((xc[:-1] * xc[1:]) < 0) / 63.0)
    # level shift
    mid = 32
    feats.append(x[:mid].mean() - x[mid:].mean())
    feats.append(x[:mid].std() / (x[mid:].std() + 1e-8))
    # spike / diff stats
    diff = np.abs(x[1:] - x[:-1])
    feats.append(diff.max())
    feats.append(diff.mean())
    # autocorrelation
    for lag in [1, 2, 4, 8, 16]:
        if lag < len(x):
            feats.append(np.corrcoef(x[:-lag], x[lag:])[0, 1])
        else:
            feats.append(0.0)
    # FFT features
    fft = np.fft.rfft(x)
    mag = np.abs(fft)
    total = mag.sum() + 1e-8
    feats.append(float(np.argmax(mag[1:]) + 1))
    feats.append(mag[1:6].sum() / total)
    feats.append(mag[6:16].sum() / total)
    feats.append(mag[16:].sum() / total)
    # AR prediction error (order 2 and 4)
    def ar_error(order):
        r = np.correlate(x, x, mode='full')[len(x)-1:len(x)-1+order+1]
        r = r / r[0]
        R = np.zeros((order, order))
        for i in range(order):
            for j in range(order):
                R[i, j] = r[abs(i-j)]
        rhs = r[1:order+1]
        try:
            a = np.linalg.solve(R, rhs)
            pred = np.zeros_like(x)
            for i in range(order, len(x)):
                pred[i] = np.sum(a * x[i-order:i][::-1])
            return float(np.mean((x[order:] - pred[order:])**2))
        except:
            return 0.0
    feats.append(ar_error(2))
    feats.append(ar_error(4))
    return np.array(feats, dtype=np.float32)

def train_mlp(X_train, y_train, X_val, y_val, hidden, lr, l2, batch, max_epochs, patience, rng):
    n, F = X_train.shape
    C = 2
    W1 = rng.normal(0, np.sqrt(2.0/F), (F, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = rng.normal(0, np.sqrt(2.0/hidden), (hidden, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = 0
    best_params = None
    wait = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            x, y = X_train[idx], y_train[idx]
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(y)), y] -= 1.0
            grad_logits /= len(y)
            grad_W2 = h_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        h_val = np.maximum(X_val @ W1 + b1, 0)
        logits_val = h_val @ W2 + b2
        preds = logits_val.argmax(axis=1)
        val_acc = (preds == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_params is not None:
        params = best_params
    return params

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_size = n // 5
    train_size = n - val_size
    print("Extracting features...", file=sys.stderr)
    all_feats = np.stack([extract_features(dequantize(X_bytes[i])) for i in range(n)])
    F = all_feats.shape[1]
    train_feats = all_feats[:train_size]
    val_feats = all_feats[train_size:]
    train_y = y[:train_size]
    val_y = y[train_size:]
    feat_mean = train_feats.mean(axis=0)
    feat_std = train_feats.std(axis=0) + 1e-8
    train_feats = (train_feats - feat_mean) / feat_std
    val_feats = (val_feats - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    best_acc = 0
    best_h = 16
    best_lr = 3e-3
    for h in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            params = train_mlp(train_feats, train_y, val_feats, val_y, h, lr, L2, BATCH, MAX_EPOCHS, PATIENCE, rng)
            W1, b1, W2, b2 = params
            h_val = np.maximum(val_feats @ W1 + b1, 0)
            logits = h_val @ W2 + b2
            preds = logits.argmax(axis=1)
            acc = (preds == val_y).mean()
            print(f"h={h}, lr={lr}: val_acc={acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_h = h
                best_lr = lr
                best_params = params
    print(f"Best: h={best_h}, lr={best_lr}, acc={best_acc:.4f}", file=sys.stderr)
    all_feats_norm = (all_feats - feat_mean) / feat_std
    final_params = train_mlp(all_feats_norm, y, all_feats_norm, y, best_h, best_lr, L2, BATCH, MAX_EPOCHS, PATIENCE, rng)
    W1, b1, W2, b2 = final_params
    magic = 0x54535331
    out = struct.pack("<4i", magic, F, best_h, 2)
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

static void fft64_real(const float *in, float *re, float *im) {
    const int N = 64;
    float tmp_re[64], tmp_im[64];
    for (int i = 0; i < N; i++) { tmp_re[i] = in[i]; tmp_im[i] = 0.0f; }
    for (int len = 2; len <= N; len <<= 1) {
        float angle = -2.0f * M_PI / len;
        float wlen_re = cosf(angle), wlen_im = sinf(angle);
        for (int i = 0; i < N; i += len) {
            float w_re = 1.0f, w_im = 0.0f;
            for (int j = 0; j < len/2; j++) {
                int u = i + j, v = i + j + len/2;
                float t_re = w_re * tmp_re[v] - w_im * tmp_im[v];
                float t_im = w_re * tmp_im[v] + w_im * tmp_re[v];
                tmp_re[v] = tmp_re[u] - t_re;
                tmp_im[v] = tmp_im[u] - t_im;
                tmp_re[u] = tmp_re[u] + t_re;
                tmp_im[u] = tmp_im[u] + t_im;
                float nw_re = w_re * wlen_re - w_im * wlen_im;
                float nw_im = w_re * wlen_im + w_im * wlen_re;
                w_re = nw_re; w_im = nw_im;
            }
        }
    }
    for (int i = 0; i <= N/2; i++) { re[i] = tmp_re[i]; im[i] = tmp_im[i]; }
}

static float median64(float *a) {
    for (int i = 1; i < 64; i++) {
        float key = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j+1] = a[j]; j--; }
        a[j+1] = key;
    }
    return (a[31] + a[32]) * 0.5f;
}

static void extract_features(const unsigned char *bytes, float *feat, const float *feat_mean, const float *feat_std) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    float mean = 0.0f, minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) { mean += x[i]; if (x[i] < minv) minv = x[i]; if (x[i] > maxv) maxv = x[i]; }
    mean /= 64.0f;
    float var = 0.0f, zc = 0.0f, mad_sum = 0.0f;
    float xcpy[64]; memcpy(xcpy, x, sizeof(xcpy));
    float med = median64(xcpy);
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d*d; mad_sum += fabsf(x[i] - med); }
    var /= 64.0f; float std = sqrtf(var) + 1e-8f;
    for (int i = 0; i < 63; i++) if ((x[i]-mean)*(x[i+1]-mean) < 0) zc += 1.0f;
    zc /= 63.0f;
    float mean1 = 0.0f, mean2 = 0.0f, var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < 32; i++) { mean1 += x[i]; }
    for (int i = 32; i < 64; i++) { mean2 += x[i]; }
    mean1 /= 32.0f; mean2 /= 32.0f;
    for (int i = 0; i < 32; i++) { float d = x[i] - mean1; var1 += d*d; }
    for (int i = 32; i < 64; i++) { float d = x[i] - mean2; var2 += d*d; }
    var1 /= 32.0f; var2 /= 32.0f;
    float std1 = sqrtf(var1) + 1e-8f, std2 = sqrtf(var2) + 1e-8f;
    float maxdiff = 0.0f, meandiff = 0.0f;
    for (int i = 0; i < 63; i++) { float d = fabsf(x[i+1]-x[i]); if (d > maxdiff) maxdiff = d; meandiff += d; }
    meandiff /= 63.0f;
    int fidx = 0;
    feat[fidx++] = (mean - feat_mean[0]) / feat_std[0];
    feat[fidx++] = (std - feat_mean[1]) / feat_std[1];
    feat[fidx++] = (minv - feat_mean[2]) / feat_std[2];
    feat[fidx++] = (maxv - feat_mean[3]) / feat_std[3];
    feat[fidx++] = ((maxv-minv) - feat_mean[4]) / feat_std[4];
    feat[fidx++] = (zc - feat_mean[5]) / feat_std[5];
    feat[fidx++] = ((mean1-mean2) - feat_mean[6]) / feat_std[6];
    feat[fidx++] = ((std1/std2) - feat_mean[7]) / feat_std[7];
    feat[fidx++] = (maxdiff - feat_mean[8]) / feat_std[8];
    feat[fidx++] = (meandiff - feat_mean[9]) / feat_std[9];
    for (int lag = 1; lag <= 16; lag *= 2) {
        if (lag < 64) {
            float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
            for (int i = 0; i < 64-lag; i++) { float a = x[i]-mean, b = x[i+lag]-mean; num += a*b; den1 += a*a; den2 += b*b; }
            float acf = (den1>0 && den2>0) ? num / sqrtf(den1*den2) : 0.0f;
            feat[fidx++] = (acf - feat_mean[fidx]) / feat_std[fidx];
        } else {
            feat[fidx++] = (0.0f - feat_mean[fidx]) / feat_std[fidx];
        }
    }
    float fft_re[33], fft_im[33];
    fft64_real(x, fft_re, fft_im);
    float mag[33]; float total = 0.0f;
    for (int i = 0; i <= 32; i++) { mag[i] = sqrtf(fft_re[i]*fft_re[i] + fft_im[i]*fft_im[i]); total += mag[i]; }
    total += 1e-8f;
    int peak = 1; for (int i = 2; i <= 32; i++) if (mag[i] > mag[peak]) peak = i;
    feat[fidx++] = ((float)peak - feat_mean[fidx]) / feat_std[fidx];
    float e_low = 0.0f, e_mid = 0.0f, e_high = 0.0f;
    for (int i = 1; i < 6; i++) e_low += mag[i];
    for (int i = 6; i < 16; i++) e_mid += mag[i];
    for (int i = 16; i <= 32; i++) e_high += mag[i];
    feat[fidx++] = ((e_low/total) - feat_mean[fidx]) / feat_std[fidx];
    feat[fidx++] = ((e_mid/total) - feat_mean[fidx]) / feat_std[fidx];
    feat[fidx++] = ((e_high/total) - feat_mean[fidx]) / feat_std[fidx];
    auto ar_error = [&](int order) {
        float r[5] = {0};
        for (int k = 0; k <= order; k++) {
            float sum = 0.0f;
            for (int i = 0; i < 64-k; i++) sum += x[i]*x[i+k];
            r[k] = sum / (64-k);
        }
        if (r[0] == 0) return 0.0f;
        for (int k = 0; k <= order; k++) r[k] /= r[0];
        float R[4][4] = {{0}};
        for (int i = 0; i < order; i++) for (int j = 0; j < order; j++) R[i][j] = r[abs(i-j)];
        float rhs[4]; for (int i = 0; i < order; i++) rhs[i] = r[i+1];
        float a[4] = {0};
        if (order == 2) {
            float det = R[0][0]*R[1][1] - R[0][1]*R[1][0];
            if (fabsf(det) < 1e-8) return 0.0f;
            a[0] = (rhs[0]*R[1][1] - rhs[1]*R[0][1]) / det;
            a[1] = (R[0][0]*rhs[1] - R[1][0]*rhs[0]) / det;
        } else if (order == 4) {
            for (int i = 0; i < 4; i++) {
                int piv = i; for (int r_i = i+1; r_i < 4; r_i++) if (fabsf(R[r_i][i]) > fabsf(R[piv][i])) piv = r_i;
                if (fabsf(R[piv][i]) < 1e-8) return 0.0f;
                if (piv != i) { for (int c = 0; c < 4; c++) { float t = R[i][c]; R[i][c] = R[piv][c]; R[piv][c] = t; } float t = rhs[i]; rhs[i] = rhs[piv]; rhs[piv] = t; }
                float div = R[i][i]; for (int c = i; c < 4; c++) R[i][c] /= div; rhs[i] /= div;
                for (int r_i = 0; r_i < 4; r_i++) if (r_i != i) { float mult = R[r_i][i]; for (int c = i; c < 4; c++) R[r_i][c] -= mult * R[i][c]; rhs[r_i] -= mult * rhs[i]; }
            }
            for (int i = 0; i < 4; i++) a[i] = rhs[i];
        }
        float mse = 0.0f; int cnt = 0;
        for (int i = order; i < 64; i++) {
            float pred = 0.0f; for (int j = 0; j < order; j++) pred += a[j] * x[i-1-j];
            float err = x[i] - pred; mse += err*err; cnt++;
        }
        return cnt ? mse/cnt : 0.0f;
    };
    feat[fidx++] = (ar_error(2) - feat_mean[fidx]) / feat_std[fidx];
    feat[fidx++] = (ar_error(4) - feat_mean[fidx]) / feat_std[fidx];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54535331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L*F*2 + 4L*F*H + 4L*H + 4L*H*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, feat_mean, feat_std);
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```