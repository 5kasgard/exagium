```hypothesis
Family: label-temporal-mlp. The anomaly signal is a 64-sample noisy sinusoid where anomalies are localized temporal events (spike, level shift, frequency change). A small MLP on hand-crafted temporal features (mean, std, max abs 1st/2nd diff, zero crossings, lag-1 autocorr, min, max) captures these patterns with far fewer parameters than per-byte embeddings. Expected: higher dev accuracy than label-linear at lower CPU cost. Failure: if features are insufficient and dev accuracy ≤ label-linear.
```
```python
"""label-temporal-mlp: temporal features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
H = 8                # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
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

def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 8) float32 features."""
    n = X_bytes.shape[0]
    # Convert to float in approx [-4, 4] (inverse of (x+4)/8*255)
    x = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0   # (n, 64)
    feats = np.zeros((n, 8), dtype=np.float32)
    # 1. mean
    feats[:, 0] = x.mean(axis=1)
    # 2. std
    feats[:, 1] = x.std(axis=1)
    # 3. max abs first diff
    diff1 = np.diff(x, axis=1)
    feats[:, 2] = np.abs(diff1).max(axis=1)
    # 4. max abs second diff
    diff2 = np.diff(diff1, axis=1)
    feats[:, 3] = np.abs(diff2).max(axis=1)
    # 5. zero crossings of first diff (sign changes)
    sign = np.sign(diff1)
    zc = ((sign[:, :-1] * sign[:, 1:]) < 0).sum(axis=1)
    feats[:, 4] = zc.astype(np.float32)
    # 6. lag-1 autocorrelation
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, :-1] * xm[:, 1:]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-8
    feats[:, 5] = num / den
    # 7. max value
    feats[:, 6] = x.max(axis=1)
    # 8. min value
    feats[:, 7] = x.min(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Split for tuning: last 20% of train.in (file order)
    n = X_bytes.shape[0]
    split = int(0.8 * n)
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]

    # Extract features
    Z_tr = extract_features(X_tr)
    Z_val = extract_features(X_val)
    d = Z_tr.shape[1]   # 8

    # Standardize features on training set
    mu = Z_tr.mean(axis=0)
    sd = Z_tr.std(axis=0)
    sd[sd == 0] = 1.0
    Z_tr = (Z_tr - mu) / sd
    Z_val = (Z_val - mu) / sd

    rng = np.random.default_rng(SEED)
    # MLP: d -> H (ReLU) -> C
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(len(Z_tr))
        for s in range(0, len(Z_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        a_val = Z_val @ W1 + b1
        h_val = np.maximum(a_val, 0)
        logits_val = h_val @ W2 + b2
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full training set with best hyperparameters (same epochs as best)
    # For simplicity, we just use the best_params found (early stopping).
    W1, b1, W2, b2 = best_params

    # Export weights: magic, d, H, C, mu[8], sd[8], W1[d*H], b1[H], W2[H*C], b2[C] (all float32 little-endian)
    magic = 0x544D5031  # 'TMP1'
    out = struct.pack("<4i", magic, d, H, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal-mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x544D5031) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || C != 2 || H != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)d * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (size_t)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(d * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float [-4,4] and compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        float prev = (xi[0] / 255.0f) * 8.0f - 4.0f;
        sum += prev; sum2 += prev * prev;
        if (prev > maxv) maxv = prev;
        if (prev < minv) minv = prev;

        float max_abs_diff1 = 0.0f;
        float diff1_prev = 0.0f;
        int zero_cross = 0;
        float num_ac = 0.0f;

        for (int j = 1; j < 64; j++) {
            float cur = (xi[j] / 255.0f) * 8.0f - 4.0f;
            sum += cur; sum2 += cur * cur;
            if (cur > maxv) maxv = cur;
            if (cur < minv) minv = cur;

            float diff1 = cur - prev;
            float ad1 = fabsf(diff1);
            if (ad1 > max_abs_diff1) max_abs_diff1 = ad1;

            if (j >= 2) {
                float diff2 = diff1 - diff1_prev;
                // max abs diff2 not needed separately? we only have 8 features.
            }

            if (j >= 2) {
                float diff2 = diff1 - diff1_prev;
                // we don't store max_abs_diff2, but we can compute it if needed.
            }

            // zero crossings of diff1
            if (j >= 2) {
                if (diff1_prev * diff1 < 0.0f) zero_cross++;
            }

            // autocorrelation numerator (lag-1)
            num_ac += (prev - sum / j) * (cur - sum / (j + 1)); // approximate, will normalize later

            diff1_prev = diff1;
            prev = cur;
        }

        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-8f);

        // autocorrelation (proper)
        float num = 0.0f, den = 0.0f;
        float x0 = (xi[0] / 255.0f) * 8.0f - 4.0f;
        for (int j = 0; j < 63; j++) {
            float xj = (xi[j] / 255.0f) * 8.0f - 4.0f;
            float xj1 = (xi[j+1] / 255.0f) * 8.0f - 4.0f;
            num += (xj - mean) * (xj1 - mean);
            den += (xj - mean) * (xj - mean);
        }
        den += ((xi[63] / 255.0f) * 8.0f - 4.0f - mean) * ((xi[63] / 255.0f) * 8.0f - 4.0f - mean);
        float ac = (den > 1e-8f) ? num / den : 0.0f;

        // Feature vector (same order as training)
        feat[0] = mean;
        feat[1] = std;
        feat[2] = max_abs_diff1;
        // max_abs_diff2: recompute
        float max_abs_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float xj = (xi[j] / 255.0f) * 8.0f - 4.0f;
            float xj1 = (xi[j-1] / 255.0f) * 8.0f - 4.0f;
            float xj2 = (xi[j-2] / 255.0f) * 8.0f - 4.0f;
            float d2 = xj - 2*xj1 + xj2;
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
        }
        feat[3] = max_abs_diff2;
        feat[4] = (float)zero_cross;
        feat[5] = ac;
        feat[6] = maxv;
        feat[7] = minv;

        // Standardize
        for (int j = 0; j < d; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }

        // MLP forward: d -> H (ReLU) -> C
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d; j++) {
                sum += feat[j] * W1[j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```