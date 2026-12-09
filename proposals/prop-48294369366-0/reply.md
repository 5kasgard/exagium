```hypothesis
We propose label-mlp8: a one-hidden-layer MLP with 8 ReLU units. Optdigits pixels have nonlinear spatial correlations; a tiny MLP captures them better than linear while staying cheap. We select H=8 and learning rate on the tuning split (last 20% of train), then retrain on all data. Expected dev accuracy >0.965 with ~2x linear inference cost. If dev accuracy ≤0.965, the hypothesis fails.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters for final training (may be overridden by tuning)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Tuning grid
H_CHOICES = [4, 8, 16]
LR_CHOICES = [1e-3, 3e-3]
TUNE_EPOCHS = 50  # fewer epochs for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types, fit=True, stats=None):
    """Return encoded matrix Z and per-feature encoding matrices E_list.
    If fit=True, compute stats from X; else use provided stats."""
    n, d = X.shape
    E_list = []
    off = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            if fit:
                mu, sd = v.mean(), v.std() or 1.0
                stats_j = (mu, sd)
            else:
                mu, sd = stats[j]
            E = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
            E_list.append(E)
        else:
            if fit:
                vals = np.unique(X[:, j])
                stats_j = vals
            else:
                vals = stats[j]
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            E_list.append(E)
        off += E_list[-1].shape[1]
    if fit:
        stats = [stats_j for stats_j in ([])]  # placeholder, we'll collect below
    # Build Z
    Z = np.concatenate([E_list[j][X[:, j]] for j in range(d)], axis=1).astype(np.float32)
    if fit:
        # collect stats for later reuse
        stats = []
        for j, t in enumerate(types):
            v = X[:, j].astype(np.float64)
            if t == "ordinal":
                mu, sd = v.mean(), v.std() or 1.0
                stats.append((mu, sd))
            else:
                vals = np.unique(X[:, j])
                stats.append(vals)
    return Z, E_list, stats


def train_mlp(Z_train, y_train, Z_val, y_val, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, rng_seed):
    n, k = Z_train.shape
    C = int(y_train.max() + 1)
    rng = np.random.default_rng(rng_seed)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = -1.0
    best_params = None
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_train[idx], y_train[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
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
        # validation accuracy
        a_val = Z_val @ W1 + b1
        h_val = np.maximum(a_val, 0)
        logits_val = h_val @ W2 + b2
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_val_acc, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Hyperparameter search on tuning split
    best_config = None
    best_val_acc = -1.0
    best_params = None
    best_stats = None
    best_E_list = None

    for H in H_CHOICES:
        for LR in LR_CHOICES:
            # Encode using training split only
            Z_train, E_list, stats = encode_features(X_train, types, fit=True)
            Z_tune, _, _ = encode_features(X_tune, types, fit=False, stats=stats)
            val_acc, params = train_mlp(Z_train, y_train, Z_tune, y_tune, H, LR, L2, BATCH, SAMPLES, TUNE_EPOCHS, SEED)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_config = (H, LR)
                best_params = params
                best_stats = stats
                best_E_list = E_list
                print(f"Tune: H={H}, LR={LR}, val_acc={val_acc:.4f}", file=sys.stderr)

    H, LR = best_config
    print(f"Selected: H={H}, LR={LR}, val_acc={best_val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    Z_full, E_list_full, stats_full = encode_features(X, types, fit=True)
    # We don't have a validation set now, just train for full epochs
    n_full = Z_full.shape[0]
    rng = np.random.default_rng(SEED)
    k = Z_full.shape[1]
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_full))
    for _ in range(epochs):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_full[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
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

    # Build lookup tables T: for each feature j (0..d-1), for each byte value 0..255, the contribution to hidden units (size H)
    d = X.shape[1]
    W = H
    T = np.zeros((d, 256, W), dtype=np.float32)
    for j in range(d):
        E = best_E_list[j] if best_E_list is not None else E_list_full[j]
        # E shape (256, feat_dim_j)
        # Contribution to hidden: E @ W1[off:off+feat_dim_j]
        off = 0
        for jj in range(j):
            off += best_E_list[jj].shape[1] if best_E_list is not None else E_list_full[jj].shape[1]
        feat_dim = E.shape[1]
        T[j] = E @ params[0][off:off+feat_dim]  # (256, H)

    # Write weights
    # Magic: 0x4D4C5031 ('MLP1')
    magic = 0x4D4C5031
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # W2
    out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-mlp8 inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (0..9).
 * Weight format: magic(0x4D4C5031), d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            for (int c = 0; c < C; c++) scores[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```