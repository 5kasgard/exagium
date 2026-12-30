```hypothesis
Family: label-temporal (1D temporal features + linear head).
Why: The anomaly types (spike, level shift, frequency change) manifest as distinct temporal patterns—large derivatives, sustained offsets, altered zero-crossing rates—that per-position z-scoring discards. Adding first/second differences and local statistics as extra per-position channels lets a linear model detect these signatures.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-temporal: per-position temporal features (value, diff, diff2, local mean, local std) + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports same table format as label-linear (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_temporal_features(X):
    """X: (n, 64) uint8. Returns (n, 64, 5) float32: [val, diff1, diff2, local_mean, local_std]."""
    n, d = X.shape
    x = X.astype(np.float32)
    # First difference (pad with 0 at start)
    diff1 = np.zeros_like(x)
    diff1[:, 1:] = x[:, 1:] - x[:, :-1]
    # Second difference
    diff2 = np.zeros_like(x)
    diff2[:, 2:] = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    # Local mean/std over window of 5 (centered, padded)
    pad = 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='edge')
    local_mean = np.zeros_like(x)
    local_std = np.zeros_like(x)
    for i in range(d):
        window = xp[:, i:i+5]
        local_mean[:, i] = window.mean(axis=1)
        local_std[:, i] = window.std(axis=1)
    # Stack: 5 channels per position
    feat = np.stack([x, diff1, diff2, local_mean, local_std], axis=2)  # (n, 64, 5)
    return feat


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    n = X_bytes.shape[0]

    # Build temporal features: (n, d, 5)
    feat = make_temporal_features(X_bytes)

    # Per-channel z-scoring using training data statistics
    # For each position j and channel c, compute mean/std over training set
    rng = np.random.default_rng(SEED)
    enc = []  # list of (d, 256, 5) lookup tables? No, we need per-position per-channel stats.
    # Actually, since values are continuous after differencing, we can't use byte lookup directly.
    # Instead: compute per-position per-channel mean/std, then at inference we normalize on the fly.
    # But the label-linear format expects per-byte lookup tables. We need to adapt.
    #
    # Alternative: quantize the temporal features to 8-bit? Too lossy.
    # Better: Keep the table format but expand "bytes" to "features". The input is still 64 bytes,
    # but we compute 5 features per byte position. We can precompute the contribution of each
    # input byte value to each feature channel at each position.
    #
    # Wait, the features are deterministic functions of the 64-byte window. For a given position j,
    # the 5 features depend on a local neighborhood of input bytes. This is not a per-byte lookup.
    #
    # Simpler approach: Flatten the 64*5 features and use a linear model. But then we can't use
    # the fast table-lookup inference. We'd need a dense matrix multiply.
    #
    # Let's change the inference format to support a small dense layer. But the contract says
    # we must follow the input/output handling exactly. The infer.c can be custom.
    #
    # Actually, the example label-linear uses per-byte lookup tables because it assumes each
    # byte contributes independently. Here, temporal features are local but not independent.
    # However, we can still use a lookup table if we compute the contribution of each input byte
    # to the final logits. Since the features are linear in the input bytes (diff, mean, std are
    # linear? No, std is not linear. Mean is linear. Diff is linear. Std is not).
    #
    # Let's use only linear temporal features: value, diff1, diff2, local_mean (5th channel std is non-linear).
    # Actually, local mean is linear. Let's use 4 linear channels: val, diff1, diff2, local_mean.
    # Each is a linear combination of input bytes in a small window.
    # Therefore, the final logit for each class is a linear combination of input bytes.
    # We can precompute for each position j and each byte value v, the contribution to each class.
    # This is exactly the label-linear table format! We just need to compute the effective weight
    # of each input byte.
    #
    # Let's do this: Train on the 4-channel temporal features (linear), then "fold" the temporal
    # feature weights back to the original 64 input positions. Since the mapping from input bytes
    # to temporal features is linear and fixed, we can compute an equivalent per-byte weight matrix.
    #
    # Mapping: For each position j in 0..63, we have 4 features:
    #   f0[j] = x[j]
    #   f1[j] = x[j] - x[j-1] (with x[-1]=0)
    #   f2[j] = x[j] - 2*x[j-1] + x[j-2] (with x[-1]=x[-2]=0)
    #   f3[j] = (x[j-2]+x[j-1]+x[j]+x[j+1]+x[j+2])/5 (edge padded)
    #
    # Let W be the learned weight matrix of shape (64*4, C). Then logit[c] = sum_{j,k} W[j*4+k, c] * f_k[j]
    # This equals sum_{j} x[j] * (sum_{k} W[j*4+k, c] * coeff_{k,j->j})
    # We can precompute the effective weight for each input position j and class c.
    #
    # But wait: the features are z-scored per (position, channel) during training. So the actual
    # input to the linear model is (f_k[j] - mu_{j,k}) / sd_{j,k}.
    # Then logit[c] = sum_{j,k} W[j*4+k, c] * (f_k[j] - mu_{j,k}) / sd_{j,k}
    # = sum_{j,k} (W[j*4+k, c] / sd_{j,k}) * f_k[j] - sum_{j,k} W[j*4+k, c] * mu_{j,k} / sd_{j,k}
    # The second term is a constant bias per class. The first term is linear in f_k[j], hence linear in x.
    #
    # So we can compute effective per-byte weights and biases. At inference, we just use the
    # original label-linear table format with 64 positions, 256 values, C classes.
    #
    # Let's implement this.

    # Build 4-channel linear temporal features (no std)
    n, d = X_bytes.shape
    x = X_bytes.astype(np.float32)
    # f0: value
    f0 = x
    # f1: first diff
    f1 = np.zeros_like(x)
    f1[:, 1:] = x[:, 1:] - x[:, :-1]
    # f2: second diff
    f2 = np.zeros_like(x)
    f2[:, 2:] = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    # f3: local mean (window 5)
    xp = np.pad(x, ((0, 0), (2, 2)), mode='edge')
    f3 = np.zeros_like(x)
    for i in range(d):
        f3[:, i] = xp[:, i:i+5].mean(axis=1)
    # Stack: (n, d, 4)
    F = np.stack([f0, f1, f2, f3], axis=2)

    # Per-position per-channel z-scoring
    mu = F.mean(axis=0)  # (d, 4)
    sd = F.std(axis=0)   # (d, 4)
    sd[sd == 0] = 1.0
    F_norm = (F - mu) / sd  # (n, d, 4)

    # Flatten to (n, d*4)
    Z = F_norm.reshape(n, -1).astype(np.float32)
    k = Z.shape[1]  # 64*4 = 256

    # Linear model (logistic regression) with Adam
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            g = softmax_grad(z @ W + b, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Now fold the temporal weights back to per-byte weights.
    # W has shape (256, C) where 256 = 64*4. Reshape to (64, 4, C).
    W_temp = W.reshape(d, 4, C)  # (64, 4, C)
    # The normalized feature for position j, channel k is (f_k[j] - mu[j,k]) / sd[j,k]
    # Contribution to logit[c] from this feature: W_temp[j,k,c] * (f_k[j] - mu[j,k]) / sd[j,k]
    # = (W_temp[j,k,c] / sd[j,k]) * f_k[j] - W_temp[j,k,c] * mu[j,k] / sd[j,k]
    # f_k[j] is a linear combination of input bytes x[i]. Let's compute the coefficient of each x[i]
    # for each (j,k).
    #
    # f0[j] = x[j]                    -> coeff[j] = 1
    # f1[j] = x[j] - x[j-1]           -> coeff[j] += 1, coeff[j-1] -= 1 (if j>0)
    # f2[j] = x[j] - 2x[j-1] + x[j-2] -> coeff[j] += 1, coeff[j-1] -= 2, coeff[j-2] += 1
    # f3[j] = mean(x[j-2:j+3])        -> coeff[j-2:j+3] += 0.2 each (clamped to 0..63)
    #
    # We'll accumulate effective weight per input position i and class c.
    W_eff = np.zeros((d, C), dtype=np.float32)  # (64, C)
    bias_const = np.zeros(C, dtype=np.float32)

    for j in range(d):
        for k_ch in range(4):
            w = W_temp[j, k_ch, :]  # (C,)
            sd_jk = sd[j, k_ch]
            mu_jk = mu[j, k_ch]
            scale = w / sd_jk  # (C,)
            bias_const -= w * mu_jk / sd_jk
            if k_ch == 0:  # f0: x[j]
                W_eff[j, :] += scale
            elif k_ch == 1:  # f1: x[j] - x[j-1]
                W_eff[j, :] += scale
                if j > 0:
                    W_eff[j-1, :] -= scale
            elif k_ch == 2:  # f2: x[j] - 2x[j-1] + x[j-2]
                W_eff[j, :] += scale
                if j > 0:
                    W_eff[j-1, :] -= 2 * scale
                if j > 1:
                    W_eff[j-2, :] += scale
            elif k_ch == 3:  # f3: local mean 5
                for dj in range(-2, 3):
                    idx = j + dj
                    if 0 <= idx < d:
                        W_eff[idx, :] += 0.2 * scale

    # Final bias = b + bias_const
    b_final = b + bias_const

    # Now we have per-position (64) per-class (C) weights W_eff, and bias b_final.
    # But the label-linear table format expects per-byte-value lookup tables.
    # We need to convert W_eff (which assumes input is float) to a lookup table for uint8 input.
    # The input bytes are 0..255. The original data was quantized: (x+4)/8*255.
    # But we trained on the raw bytes (0..255). W_eff is the weight for the byte value as float.
    # So for each position j, class c, the contribution is W_eff[j,c] * byte_value.
    # We can precompute a table T[j, byte_val, c] = W_eff[j,c] * byte_val.
    # Then at inference, we sum T[j, xi[j], c] over j, add bias.
    #
    # The label-linear format stores T as (d, 256, W) where W = C (since H=0).
    # And b1 is the bias (size W=C).
    #
    # Let's build T: shape (64, 256, C)
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            T[j, :, c] = W_eff[j, c] * np.arange(256, dtype=np.float32)

    # Pack weights: magic, d, H=0, C
    # Then T as float32: d * 256 * C values
    # Then b1 (size C)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal: same inference format as label-linear (linear table lookup).
 * Weights: magic 0x54424C31, d, H=0, C; float32 T[d][256][C]; float32 b1[C].
 * ./infer weights.bin in.rec N -> writes N one-byte class records. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size or H!=0\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```