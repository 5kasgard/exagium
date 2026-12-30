```hypothesis
Family: anomlp (anomaly MLP on handcrafted temporal features). The 64-sample quantized sinusoids carry three anomaly types (spike, level shift, frequency change) that are detectable with a small set of statistical and autocorrelation features. A tiny MLP (16 features -> 16 ReLU -> 2) trained on these features should exceed linear accuracy while staying far cheaper than generic conv/MLP families because feature extraction is O(64) and the MLP is fixed at 16x16. If dev accuracy does not reach ~0.98 or inference cost exceeds ~50k instructions/item, the approach fails.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
NUM_FEATURES = 16
HIDDEN = 16
CLASSES = 2
SEED = 1
# Hyperparameters to tune on the last 20% of train.in
LR_CANDIDATES = [1e-3, 3e-3, 1e-2]
L2_CANDIDATES = [1e-5, 1e-4, 1e-3]
BATCH = 64
MAX_EPOCHS = 100
SAMPLES_PER_EPOCH = 600000  # same as label-linear

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, NUM_FEATURES), dtype=np.float64)
    x = X.astype(np.float64)
    mean = x.mean(axis=1)
    var = x.var(axis=1)
    f[:, 0] = mean
    f[:, 1] = var
    f[:, 2] = x[:, :32].mean(axis=1)
    f[:, 3] = x[:, 32:].mean(axis=1)
    f[:, 4] = f[:, 2] - f[:, 3]
    f[:, 5] = x.max(axis=1)
    f[:, 6] = x.min(axis=1)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 7] = diff.max(axis=1)
    f[:, 8] = diff.mean(axis=1)
    centered = x - mean[:, None]
    zero_cross = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1) / 63.0
    f[:, 9] = zero_cross
    # autocorrelations at lags 1,2,4,8,16,32
    lags = [1, 2, 4, 8, 16, 32]
    for idx, lag in enumerate(lags):
        if lag < 64:
            num = (centered[:, :-lag] * centered[:, lag:]).sum(axis=1)
            den = (centered * centered).sum(axis=1)
            f[:, 10 + idx] = np.where(den > 0, num / den, 0.0)
    return f

def softmax_grad(logits, y):
    # logits: (batch, C), y: (batch,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

def train_mlp(Z, y, lr, l2, rng, epochs):
    n, d = Z.shape
    # init
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)  # (batch, C)
            # backward
            grad_W2 = h.T @ g + l2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
            grad_W1 = z.T @ gh + l2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_accuracy(Z, y, params):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    # compute features
    f_tr = compute_features(X_tr)
    f_val = compute_features(X_val)
    # normalize on training set
    f_mean = f_tr.mean(axis=0)
    f_std = f_tr.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z_tr = ((f_tr - f_mean) / f_std).astype(np.float32)
    Z_val = ((f_val - f_mean) / f_std).astype(np.float32)
    # hyperparameter search
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_lr = LR_CANDIDATES[0]
    best_l2 = L2_CANDIDATES[0]
    for lr in LR_CANDIDATES:
        for l2 in L2_CANDIDATES:
            params = train_mlp(Z_tr, y_tr, lr, l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / split)))
            acc = eval_accuracy(Z_val, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_lr = lr
                best_l2 = l2
    # retrain on all data with best hyperparameters
    f_all = compute_features(X)
    f_mean_all = f_all.mean(axis=0)
    f_std_all = f_all.std(axis=0)
    f_std_all[f_std_all == 0] = 1.0
    Z_all = ((f_all - f_mean_all) / f_std_all).astype(np.float32)
    final_params = train_mlp(Z_all, y, best_lr, best_l2, rng, min(MAX_EPOCHS, math.ceil(SAMPLES_PER_EPOCH / n)))
    W1, b1, W2, b2 = final_params
    # write weights: magic, num_features, hidden, classes, mean, std, W1, b1, W2, b2
    magic = 0x414E4F4D  # "ANOM"
    out = struct.pack("<4i", magic, NUM_FEATURES, HIDDEN, CLASSES)
    out += f_mean_all.astype("<f4").tobytes()
    out += f_std_all.astype("<f4").tobytes()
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], hidden = hd[2], classes = hd[3];
    if (nfeat != 16 || hidden != 16 || classes != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 16 + 4L * (2 * nfeat + nfeat * hidden + hidden + hidden * classes + classes);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + nfeat;
    const float *W1 = std + nfeat;
    const float *b1 = W1 + (long)nfeat * hidden;
    const float *W2 = b1 + hidden;
    const float *b2 = W2 + (long)hidden * classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(nfeat * sizeof(float));
    float *hidden_act = malloc(hidden * sizeof(float));
    float *logits = malloc(classes * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float samples[64];
        for (int j = 0; j < 64; j++) samples[j] = (float)xi[j];
        float mean_s = 0.0f, var_s = 0.0f;
        for (int j = 0; j < 64; j++) mean_s += samples[j];
        mean_s /= 64.0f;
        for (int j = 0; j < 64; j++) { float d = samples[j] - mean_s; var_s += d * d; }
        var_s /= 64.0f;
        float mean_first = 0.0f, mean_second = 0.0f;
        for (int j = 0; j < 32; j++) mean_first += samples[j];
        for (int j = 32; j < 64; j++) mean_second += samples[j];
        mean_first /= 32.0f; mean_second /= 32.0f;
        float max_val = samples[0], min_val = samples[0];
        for (int j = 1; j < 64; j++) {
            if (samples[j] > max_val) max_val = samples[j];
            if (samples[j] < min_val) min_val = samples[j];
        }
        float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = fabsf(samples[j+1] - samples[j]);
            sum_abs_diff1 += d;
            if (d > max_abs_diff1) max_abs_diff1 = d;
        }
        float mean_abs_diff1 = sum_abs_diff1 / 63.0f;
        float zero_cross = 0.0f;
        for (int j = 0; j < 63; j++) {
            float c1 = samples[j] - mean_s;
            float c2 = samples[j+1] - mean_s;
            if (c1 * c2 < 0.0f) zero_cross += 1.0f;
        }
        zero_cross /= 63.0f;
        int lags[6] = {1, 2, 4, 8, 16, 32};
        float autocorr[6] = {0};
        float den = 0.0f;
        for (int j = 0; j < 64; j++) den += (samples[j] - mean_s) * (samples[j] - mean_s);
        for (int li = 0; li < 6; li++) {
            int lag = lags[li];
            if (lag < 64 && den > 0.0f) {
                float num = 0.0f;
                for (int j = 0; j < 64 - lag; j++) {
                    num += (samples[j] - mean_s) * (samples[j+lag] - mean_s);
                }
                autocorr[li] = num / den;
            }
        }
        feat[0] = mean_s;
        feat[1] = var_s;
        feat[2] = mean_first;
        feat[3] = mean_second;
        feat[4] = mean_first - mean_second;
        feat[5] = max_val;
        feat[6] = min_val;
        feat[7] = max_abs_diff1;
        feat[8] = mean_abs_diff1;
        feat[9] = zero_cross;
        for (int li = 0; li < 6; li++) feat[10 + li] = autocorr[li];

        // normalize
        for (int j = 0; j < nfeat; j++) {
            feat[j] = (feat[j] - mean[j]) / std[j];
        }

        // hidden layer
        for (int h = 0; h < hidden; h++) {
            float sum = b1[h];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[(long)j * hidden + h];
            hidden_act[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < classes; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden; h++) sum += hidden_act[h] * W2[(long)h * classes + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```