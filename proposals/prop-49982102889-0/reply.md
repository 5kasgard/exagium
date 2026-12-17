```hypothesis
Family: label-tstat (time-series statistical features + logistic regression).
Why: The input is 64-sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) manifest in global statistics (mean, variance, differences, autocorrelation) rather than individual byte positions. A linear model on 16 handcrafted temporal features captures these patterns with far fewer parameters (16*2=32 weights) than label-linear's 64*256*2=32768, yielding higher accuracy at lower inference cost.
Failure mode: If anomalies are only detectable via precise per-sample patterns (e.g., specific phase-aligned spikes), the summary statistics may lose information and underperform label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def extract_features(X):
    n = X.shape[0]
    f = np.zeros((n, 16), dtype=np.float32)
    Xf = X.astype(np.float32)
    f[:,0] = Xf.mean(axis=1)
    f[:,1] = Xf.std(axis=1)
    f[:,2] = Xf.max(axis=1)
    f[:,3] = Xf.min(axis=1)
    f[:,4] = f[:,2] - f[:,3]
    diff1 = Xf[:,1:] - Xf[:,:-1]
    f[:,5] = diff1.mean(axis=1)
    f[:,6] = diff1.std(axis=1)
    f[:,7] = diff1.max(axis=1)
    f[:,8] = diff1.min(axis=1)
    diff2 = diff1[:,1:] - diff1[:,:-1]
    f[:,9] = diff2.mean(axis=1)
    f[:,10] = diff2.std(axis=1)
    xm = Xf - f[:,0:1]
    num = (xm[:,:-1] * xm[:,1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    f[:,11] = num / den
    num2 = (xm[:,:-2] * xm[:,2:]).sum(axis=1)
    f[:,12] = num2 / den
    signs = np.sign(xm)
    zero_cross = ((signs[:,:-1] * signs[:,1:]) < 0).sum(axis=1)
    f[:,13] = zero_cross.astype(np.float32)
    f[:,14] = (Xf * Xf).sum(axis=1)
    f[:,15] = np.abs(diff1).mean(axis=1)
    return f

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_grad(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def train_logreg(Z, y, C, lr, l2, epochs, batch, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b

def eval_acc(Z, y, W, b):
    logits = Z @ W + b
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    F = extract_features(X_bytes)
    n = F.shape[0]
    split = int(n * 0.8)
    F_train, F_val = F[:split], F[split:]
    y_train, y_val = y[:split], y[split:]

    f_mean = F_train.mean(axis=0).astype(np.float32)
    f_std = F_train.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z_train = ((F_train - f_mean) / f_std).astype(np.float32)
    Z_val = ((F_val - f_mean) / f_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    param_grid = [(1e-3, 1e-4), (3e-3, 1e-4), (1e-2, 1e-4), (3e-3, 1e-3), (3e-3, 1e-5)]
    best_acc = -1
    best_params = None
    best_W, best_b = None, None
    for lr, l2 in param_grid:
        W, b = train_logreg(Z_train, y_train, C, lr, l2, MAX_EPOCHS, BATCH, rng)
        acc = eval_acc(Z_val, y_val, W, b)
        if acc > best_acc:
            best_acc = acc
            best_params = (lr, l2)
            best_W, best_b = W.copy(), b.copy()

    Z_all = ((F - f_mean) / f_std).astype(np.float32)
    rng2 = np.random.default_rng(SEED)
    W_final, b_final = train_logreg(Z_all, y, C, best_params[0], best_params[1], MAX_EPOCHS, BATCH, rng2)

    magic = 0x46545354
    n_feat = 16
    out = struct.pack("<3i", magic, n_feat, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x46545354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int expected = 12 + n_feat * 4 * 2 + n_feat * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %d\n", nw, expected); return 3; }

    float *f_mean = (float *)(hd + 3);
    float *f_std = f_mean + n_feat;
    float *W = f_std + n_feat;
    float *b = W + n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float z[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        feat[0] = mean;
        float var = sum2 / 64.0f - mean * mean;
        if (var < 0) var = 0;
        feat[1] = sqrtf(var);
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;

        float diff1_sum = 0.0f, diff1_sum2 = 0.0f;
        float diff1_max = -1e9f, diff1_min = 1e9f;
        float diff1_abs_sum = 0.0f;
        float diff1[63];
        for (int j = 0; j < 63; j++) {
            float d = (float)xi[j+1] - (float)xi[j];
            diff1[j] = d;
            diff1_sum += d;
            diff1_sum2 += d * d;
            diff1_abs_sum += fabsf(d);
            if (d > diff1_max) diff1_max = d;
            if (d < diff1_min) diff1_min = d;
        }
        feat[5] = diff1_sum / 63.0f;
        float diff1_var = diff1_sum2 / 63.0f - feat[5] * feat[5];
        if (diff1_var < 0) diff1_var = 0;
        feat[6] = sqrtf(diff1_var);
        feat[7] = diff1_max;
        feat[8] = diff1_min;

        float diff2_sum = 0.0f, diff2_sum2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            diff2_sum += d;
            diff2_sum2 += d * d;
        }
        feat[9] = diff2_sum / 62.0f;
        float diff2_var = diff2_sum2 / 62.0f - feat[9] * feat[9];
        if (diff2_var < 0) diff2_var = 0;
        feat[10] = sqrtf(diff2_var);

        float xm[64];
        float den = 0.0f;
        for (int j = 0; j < 64; j++) {
            xm[j] = (float)xi[j] - mean;
            den += xm[j] * xm[j];
        }
        den += 1e-8f;
        float num1 = 0.0f, num2 = 0.0f;
        for (int j = 0; j < 63; j++) num1 += xm[j] * xm[j+1];
        for (int j = 0; j < 62; j++) num2 += xm[j] * xm[j+2];
        feat[11] = num1 / den;
        feat[12] = num2 / den;

        int zc = 0;
        for (int j = 0; j < 63; j++) {
            if (xm[j] == 0.0f || xm[j+1] == 0.0f) continue;
            if ((xm[j] > 0) != (xm[j+1] > 0)) zc++;
        }
        feat[13] = (float)zc;

        feat[14] = sum2;
        feat[15] = diff1_abs_sum / 63.0f;

        for (int j = 0; j < 16; j++) {
            z[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < n_feat; j++) {
                sum += z[j] * W[j * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```