```hypothesis
Family: label-temporal-linear. Anomalies (spikes, level shifts, frequency changes) manifest as distinct patterns in first/second differences of the 64-sample windows. A linear model on [original bytes, diff1, diff2] captures these with only 3× the features of label-linear. If dev accuracy does not exceed label-linear by >1.5%, the temporal features are not adding sufficient signal.
```
```python
"""label-temporal-linear: linear model on bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x54424C32, d_orig, d_diff1, d_diff2, H, C; float32 tables then biases."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54424C32  # TBL2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_features(X):
    """X: (n, 64) uint8. Returns (Z, feature_info) where Z is (n, d) float32."""
    n = X.shape[0]
    # Original bytes
    orig = X.astype(np.float32)
    # First differences: 63 values, range -255..255
    diff1 = (X[:, 1:].astype(np.int16) - X[:, :-1].astype(np.int16)).astype(np.float32)
    # Second differences: 62 values, range -510..510
    diff2 = (diff1[:, 1:] - diff1[:, :-1]).astype(np.float32)
    # Concatenate
    Z = np.concatenate([orig, diff1, diff2], axis=1)
    d_orig, d_diff1, d_diff2 = 64, 63, 62
    return Z, (d_orig, d_diff1, d_diff2)


def compute_stats(Z):
    """Per-feature mean and std (with floor)."""
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def build_tables(mu, sd, W1, d_orig, d_diff1, d_diff2):
    """Build lookup tables for each feature position and possible value."""
    # Original: 256 values per position
    T_orig = np.zeros((d_orig, 256, W1.shape[1]), dtype=np.float32)
    for j in range(d_orig):
        vals = np.arange(256, dtype=np.float32)
        enc = (vals - mu[j]) / sd[j]
        T_orig[j] = (enc[:, None] * W1[j, :]).astype(np.float32)

    # Diff1: 511 values (-255..255) per position
    T_diff1 = np.zeros((d_diff1, 511, W1.shape[1]), dtype=np.float32)
    off1 = d_orig
    for j in range(d_diff1):
        vals = np.arange(-255, 256, dtype=np.float32)
        enc = (vals - mu[off1 + j]) / sd[off1 + j]
        T_diff1[j] = (enc[:, None] * W1[off1 + j, :]).astype(np.float32)

    # Diff2: 1021 values (-510..510) per position
    T_diff2 = np.zeros((d_diff2, 1021, W1.shape[1]), dtype=np.float32)
    off2 = d_orig + d_diff1
    for j in range(d_diff2):
        vals = np.arange(-510, 511, dtype=np.float32)
        enc = (vals - mu[off2 + j]) / sd[off2 + j]
        T_diff2[j] = (enc[:, None] * W1[off2 + j, :]).astype(np.float32)

    return T_orig, T_diff1, T_diff2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Split for tuning (last 20%)
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    # Build features on full training set for stats
    Z_full, (d_orig, d_diff1, d_diff2) = make_features(X_train)
    mu, sd = compute_stats(Z_full)
    d = Z_full.shape[1]

    # Encode training and tuning sets
    def encode(X_set):
        Z, _ = make_features(X_set)
        return ((Z - mu) / sd).astype(np.float32)

    Z_train = encode(X_train)
    Z_tune = encode(X_tune)

    # Hyperparameter search on tuning set (simple: just try H values)
    best_H, best_acc = H, -1.0
    for H_try in [0, 8, 16, 32]:
        rng = np.random.default_rng(SEED)
        if H_try:
            W1 = (rng.uniform(-1, 1, (d, H_try)) * math.sqrt(6.0 / d)).astype(np.float32)
            b1 = np.zeros(H_try, np.float32)
            W2 = (rng.uniform(-1, 1, (H_try, C)) * math.sqrt(6.0 / H_try)).astype(np.float32)
            b2 = np.zeros(C, np.float32)
            params = [W1, b1, W2, b2]
        else:
            W1 = np.zeros((d, C), np.float32)
            b1 = np.zeros(C, np.float32)
            params = [W1, b1]

        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0
        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_train)))):
            order = rng.permutation(len(Z_train))
            for s in range(0, len(Z_train), BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_train[idx], y_train[idx]
                def sg(S):
                    S = S - S.max(axis=1, keepdims=True)
                    P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                    P[np.arange(len(yy)), yy] -= 1.0
                    return (P / len(yy)).astype(np.float32)
                if H_try:
                    a = z @ W1 + b1
                    h = np.maximum(a, 0)
                    g = sg(h @ W2 + b2)
                    gh = (g @ W2.T) * (a > 0)
                    grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
                else:
                    g = sg(z @ W1 + b1)
                    grads = [z.T @ g + L2 * W1, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # Evaluate on tuning set
        if H_try:
            a = Z_tune @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
        else:
            logits = Z_tune @ W1 + b1
        pred = logits.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_H = acc, H_try

    # Retrain on full training set with best_H
    Z_full_all, _ = make_features(X)
    mu_full, sd_full = compute_stats(Z_full_all)
    Z_all = ((Z_full_all - mu_full) / sd_full).astype(np.float32)

    rng = np.random.default_rng(SEED)
    if best_H:
        W1 = (rng.uniform(-1, 1, (d, best_H)) * math.sqrt(6.0 / d)).astype(np.float32)
        b1 = np.zeros(best_H, np.float32)
        W2 = (rng.uniform(-1, 1, (best_H, C)) * math.sqrt(6.0 / best_H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((d, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_all)))):
        order = rng.permutation(len(Z_all))
        for s in range(0, len(Z_all), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if best_H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables using full-set statistics
    T_orig, T_diff1, T_diff2 = build_tables(mu_full, sd_full, W1, d_orig, d_diff1, d_diff2)
    W = best_H if best_H else C

    # Pack weights
    # Header: magic, d_orig, d_diff1, d_diff2, H, C
    hdr = struct.pack("<6i", MAGIC, d_orig, d_diff1, d_diff2, best_H, C)
    # Tables: T_orig [d_orig, 256, W], T_diff1 [d_diff1, 511, W], T_diff2 [d_diff2, 1021, W]
    tables = np.concatenate([
        T_orig.reshape(-1),
        T_diff1.reshape(-1),
        T_diff2.reshape(-1)
    ]).astype("<f4").tobytes()
    # Biases
    out = hdr + tables + b1.astype("<f4").tobytes()
    if best_H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-temporal-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: 64 orig + 63 diff1 + 62 diff2.
 * Tables: T_orig[64][256][W], T_diff1[63][511][W], T_diff2[62][1021][W].
 * Output: one byte class per record (4-byte LE length + byte). */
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
    if (nw < 24 || hd[0] != 0x54424C32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d_orig = hd[1], d_diff1 = hd[2], d_diff2 = hd[3], H = hd[4], C = hd[5], W = H ? H : C;
    if (C < 1 || C > 256 || d_orig != 64 || d_diff1 != 63 || d_diff2 != 62) {
        fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected size: header(24) + tables + b1[W] + (W2[H*C] + b2[C] if H)
    long table_bytes = 4L * ((long)d_orig * 256 * W + (long)d_diff1 * 511 * W + (long)d_diff2 * 1021 * W);
    long bias_bytes = 4L * W;
    long extra_bytes = H ? 4L * ((long)H * C + C) : 0;
    if (nw != 24 + table_bytes + bias_bytes + extra_bytes) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 24 + table_bytes + bias_bytes + extra_bytes);
        return 3;
    }

    const float *ptr = (const float *)(hd + 6);
    const float *T_orig = ptr;
    ptr += (long)d_orig * 256 * W;
    const float *T_diff1 = ptr;
    ptr += (long)d_diff1 * 511 * W;
    const float *T_diff2 = ptr;
    ptr += (long)d_diff2 * 1021 * W;
    const float *b1 = ptr;
    ptr += W;
    const float *W2 = H ? ptr : NULL;
    const float *b2 = H ? (ptr + (long)H * C) : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Initialize accumulator with bias
        for (int w = 0; w < W; w++) acc[w] = b1[w];

        // Original bytes: 64 positions, 256 values each
        for (int j = 0; j < 64; j++) {
            const float *t = T_orig + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        // First differences: 63 positions, values -255..255 -> index 0..510
        for (int j = 0; j < 63; j++) {
            int diff = (int)xi[j + 1] - (int)xi[j];
            int idx = diff + 255; // 0..510
            const float *t = T_diff1 + ((long)j * 511 + idx) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        // Second differences: 62 positions, values -510..510 -> index 0..1020
        for (int j = 0; j < 62; j++) {
            int diff1 = (int)xi[j + 1] - (int)xi[j];
            int diff2 = (int)xi[j + 2] - (int)xi[j + 1];
            int d2 = diff2 - diff1;
            int idx = d2 + 510; // 0..1020
            const float *t = T_diff2 + ((long)j * 1021 + idx) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }

        const float *logits = acc;
        if (H) {
            for (int c = 0; c < C; c++) sc[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) sc[c] += h * W2[(long)u * C + c];
            }
            logits = sc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(acc); free(sc);
    return 0;
}
```