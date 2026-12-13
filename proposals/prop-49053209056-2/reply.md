```hypothesis
We propose a target-encoded linear model (family "label-tenc"). Each categorical feature is replaced by a smoothed target mean encoding (prior=10), then all 14 features are standardized and fed to a logistic regression trained with Adam (same hyperparameters as label-linear). This captures non-linear category effects while keeping inference extremely fast (14 multiply-adds per item). It should beat label-linear on accuracy because target encoding provides a non-linear transformation. If it does not beat label-linear, it would show that target encoding overfits or the categories are not predictive beyond linear one-hot.
```
```python
"""Target-encoded linear model for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x54454E43, d=14, types[14] (0=ordinal,1=categorical),
then per feature: ordinal->mean,std; categorical->target_enc[256],mean_enc,std_enc,
then W1[14*2], b1[2] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PRIOR = 10.0
MAGIC = 0x54454E43  # "TENC"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    n = X.shape[0]

    # Compute target encodings and normalization
    feat_mean = np.zeros(d, np.float32)
    feat_std = np.zeros(d, np.float32)
    cat_enc = []  # list of (target_enc[256], mean_enc, std_enc) for categorical
    Z = np.zeros((n, d), np.float32)

    global_mean = y.mean()
    for j, t in enumerate(types):
        col = X[:, j]
        if t == "ordinal":
            mu = col.mean()
            sd = col.std() or 1.0
            feat_mean[j] = mu
            feat_std[j] = sd
            Z[:, j] = (col - mu) / sd
        else:
            # categorical: target encoding
            cnt = np.bincount(col, minlength=256).astype(np.float64)
            sum_y = np.bincount(col, weights=y, minlength=256).astype(np.float64)
            target_enc = (sum_y + PRIOR * global_mean) / (cnt + PRIOR)
            enc_col = target_enc[col]
            mu_enc = enc_col.mean()
            sd_enc = enc_col.std() or 1.0
            feat_mean[j] = mu_enc
            feat_std[j] = sd_enc
            Z[:, j] = (enc_col - mu_enc) / sd_enc
            cat_enc.append((target_enc.astype(np.float32), np.float32(mu_enc), np.float32(sd_enc)))
        # for ordinal we still store mean/std in feat_mean/std

    # Linear model (logistic regression) on Z
    W1 = np.zeros((d, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t_step = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W1 + b1
            g = softmax_grad(logits, yy)
            grad_W1 = z.T @ g + L2 * W1
            grad_b1 = g.sum(0)
            grads = [grad_W1, grad_b1]
            t_step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t_step)
                v_hat = v / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = bytearray()
    out += struct.pack("<I", MAGIC)
    out += struct.pack("<i", d)
    # types: 0 ordinal, 1 categorical
    type_bytes = bytearray(1 if t == "categorical" else 0 for t in types)
    out += type_bytes
    cat_idx = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            out += struct.pack("<ff", feat_mean[j], feat_std[j])
        else:
            target_enc, mu_enc, sd_enc = cat_enc[cat_idx]
            cat_idx += 1
            out += target_enc.tobytes()
            out += struct.pack("<ff", mu_enc, sd_enc)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Target-encoded linear model inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: one byte class index (0 or 1). */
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
    if (nw < 4) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x54454E43) { fprintf(stderr, "bad magic\n"); return 3; }
    if (nw < 8) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    if (d != 14) { fprintf(stderr, "expected d=14, got %d\n", d); return 3; }
    if (nw < 8 + 14) { fprintf(stderr, "weights too small for types\n"); return 3; }
    unsigned char types[14];
    memcpy(types, wb + 8, 14);
    size_t offset = 8 + 14;
    float feat_mean[14], feat_std[14];
    float *cat_enc[14] = {0};
    float cat_mean_enc[14], cat_std_enc[14];
    for (int j = 0; j < 14; j++) {
        if (types[j] == 0) { // ordinal
            if (offset + 8 > (size_t)nw) { fprintf(stderr, "truncated ordinal params\n"); return 3; }
            memcpy(&feat_mean[j], wb + offset, 4);
            memcpy(&feat_std[j], wb + offset + 4, 4);
            offset += 8;
        } else { // categorical
            if (offset + 256 * 4 + 8 > (size_t)nw) { fprintf(stderr, "truncated categorical params\n"); return 3; }
            cat_enc[j] = (float*)(wb + offset);
            offset += 256 * 4;
            memcpy(&cat_mean_enc[j], wb + offset, 4);
            memcpy(&cat_std_enc[j], wb + offset + 4, 4);
            offset += 8;
        }
    }
    // weights: W1[14*2], b1[2]
    if (offset + 14 * 2 * 4 + 2 * 4 != (size_t)nw) { fprintf(stderr, "bad weights size: offset=%zu nw=%ld\n", offset, nw); return 3; }
    float *W1 = (float*)(wb + offset);
    float *b1 = (float*)(wb + offset + 14 * 2 * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[14];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        for (int j = 0; j < 14; j++) {
            if (types[j] == 0) {
                z[j] = (xi[j] - feat_mean[j]) / feat_std[j];
            } else {
                float enc = cat_enc[j][xi[j]];
                z[j] = (enc - cat_mean_enc[j]) / cat_std_enc[j];
            }
        }
        float logits[2] = {b1[0], b1[1]};
        for (int j = 0; j < 14; j++) {
            logits[0] += z[j] * W1[j * 2];
            logits[1] += z[j] * W1[j * 2 + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```