```hypothesis
Propose a feature-based logistic regression family "anomfeat" that extracts 8 handcrafted features from the normalized 64-sample windows: mean, std, max absolute first difference, max absolute second difference, level-shift (first vs second half mean), zero-crossing rate, autocorrelation at lag 1 and lag 2. These features directly target the three anomaly types (spike, level shift, frequency change). The model is extremely lightweight (628-byte weights) and inference requires only ~1k FLOPs/item. It should beat label-linear (0.9695) and approach featlog (0.9795) at far lower cost. If dev accuracy < 0.97, the feature set is insufficient.
```

```python
import json, struct, sys, math
import numpy as np

SEED = 12345
VAL_SPLIT = 0.2
L2 = 1e-4
LR = 0.1
BATCH = 64
MAX_EPOCHS = 2000
PATIENCE = 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):
    d = len(x)
    mean = x.mean()
    std = x.std()
    diff1 = np.diff(x)
    max_abs_diff1 = np.abs(diff1).max()
    diff2 = np.diff(diff1)
    max_abs_diff2 = np.abs(diff2).max()
    level_shift = x[:32].mean() - x[32:].mean()
    zero_cross = np.sum((x[:-1] * x[1:]) < 0) / (d - 1)
    sum_sq = np.sum(x * x)
    if sum_sq > 0:
        autocorr1 = np.sum(x[:-1] * x[1:]) / sum_sq
        autocorr2 = np.sum(x[:-2] * x[2:]) / sum_sq
    else:
        autocorr1 = 0.0
        autocorr2 = 0.0
    return np.array([mean, std, max_abs_diff1, max_abs_diff2,
                     level_shift, zero_cross, autocorr1, autocorr2], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    rng = np.random.default_rng(SEED)

    pos_means = X_bytes.mean(axis=0).astype(np.float64)
    pos_stds = X_bytes.std(axis=0).astype(np.float64)
    pos_stds[pos_stds == 0] = 1.0
    X_norm = (X_bytes - pos_means) / pos_stds

    features = np.array([compute_features(x) for x in X_norm], dtype=np.float64)
    feat_means = features.mean(axis=0)
    feat_stds = features.std(axis=0)
    feat_stds[feat_stds == 0] = 1.0
    features_norm = (features - feat_means) / feat_stds

    val_size = int(n * VAL_SPLIT)
    train_size = n - val_size
    train_idx = np.arange(train_size)
    val_idx = np.arange(train_size, n)

    X_train = features_norm[train_idx]
    y_train = y[train_idx]
    X_val = features_norm[val_idx]
    y_val = y[val_idx]

    n_feat = 8
    w = np.zeros(n_feat, dtype=np.float64)
    b = 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = 0.0, 0.0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    best_val_loss = float('inf')
    best_w, best_b = w.copy(), b
    patience_counter = 0

    for epoch in range(MAX_EPOCHS):
        perm = rng.permutation(train_size)
        for i in range(0, train_size, BATCH):
            idx = perm[i:i + BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            logits = x_batch @ w + b
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - y_batch
            dw = (x_batch.T @ grad) / len(idx) + L2 * w
            db = grad.mean()
            t += 1
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * db * db
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            b -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

        val_logits = X_val @ w + b
        val_p = 1.0 / (1.0 + np.exp(-val_logits))
        val_loss = -np.mean(y_val * np.log(val_p + 1e-12) + (1 - y_val) * np.log(1 - val_p + 1e-12)) + 0.5 * L2 * np.sum(w * w)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_w, best_b = w.copy(), b
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    w_final, b_final = best_w, best_b

    magic = 0x414E4F4D
    version = 1
    n_pos = d
    n_feat = 8
    out = struct.pack("<4i", magic, version, n_pos, n_feat)
    out += pos_means.astype(np.float32).tobytes()
    out += pos_stds.astype(np.float32).tobytes()
    out += feat_means.astype(np.float32).tobytes()
    out += feat_stds.astype(np.float32).tobytes()
    out += w_final.astype(np.float32).tobytes()
    out += struct.pack("<f", b_final)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t version = *(int32_t*)(wb + 4);
    int32_t n_pos = *(int32_t*)(wb + 8);
    int32_t n_feat = *(int32_t*)(wb + 12);
    if (version != 1 || n_pos != 64 || n_feat != 8) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 64L * 4 * 2 + 8L * 4 * 2 + 8L * 4 + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *pos_means = (const float*)(wb + 16);
    const float *pos_stds = pos_means + 64;
    const float *feat_means = pos_stds + 64;
    const float *feat_stds = feat_means + 8;
    const float *w = feat_stds + 8;
    const float *b = w + 8;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float feats[8];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) {
            float std = pos_stds[j];
            x_norm[j] = std > 0.0f ? (xi[j] - pos_means[j]) / std : 0.0f;
        }
        float sum = 0.0f, sum_sq = 0.0f;
        for (int j = 0; j < 64; j++) { sum += x_norm[j]; }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) { float d = x_norm[j] - mean; sum_sq += d * d; }
        float std = sqrtf(sum_sq / 64.0f);

        float max_abs_diff1 = 0.0f;
        float diff1[63];
        for (int j = 0; j < 63; j++) {
            float d = x_norm[j + 1] - x_norm[j];
            diff1[j] = d;
            float ad = fabsf(d);
            if (ad > max_abs_diff1) max_abs_diff1 = ad;
        }
        float max_abs_diff2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j + 1] - diff1[j];
            float ad = fabsf(d);
            if (ad > max_abs_diff2) max_abs_diff2 = ad;
        }
        float sum_first = 0.0f, sum_second = 0.0f;
        for (int j = 0; j < 32; j++) sum_first += x_norm[j];
        for (int j = 32; j < 64; j++) sum_second += x_norm[j];
        float level_shift = sum_first / 32.0f - sum_second / 32.0f;

        int zero_cross = 0;
        for (int j = 0; j < 63; j++) if (x_norm[j] * x_norm[j + 1] < 0.0f) zero_cross++;
        float zero_cross_rate = zero_cross / 63.0f;

        float autocorr1 = 0.0f, autocorr2 = 0.0f;
        if (sum_sq > 0.0f) {
            float num1 = 0.0f, num2 = 0.0f;
            for (int j = 0; j < 63; j++) num1 += x_norm[j] * x_norm[j + 1];
            for (int j = 0; j < 62; j++) num2 += x_norm[j] * x_norm[j + 2];
            autocorr1 = num1 / sum_sq;
            autocorr2 = num2 / sum_sq;
        }

        feats[0] = mean; feats[1] = std; feats[2] = max_abs_diff1; feats[3] = max_abs_diff2;
        feats[4] = level_shift; feats[5] = zero_cross_rate; feats[6] = autocorr1; feats[7] = autocorr2;

        for (int j = 0; j < 8; j++) {
            float std_f = feat_stds[j];
            feats[j] = std_f > 0.0f ? (feats[j] - feat_means[j]) / std_f : 0.0f;
        }

        float logit = b[0];
        for (int j = 0; j < 8; j++) logit += feats[j] * w[j];
        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```