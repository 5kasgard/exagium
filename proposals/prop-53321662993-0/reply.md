```hypothesis
A convolutional character n-gram model (CharCNN) with learned embeddings and multi-kernel 1D convolutions will capture variable-length character dependencies more effectively than Kneser-Ney smoothing. By learning distributed representations and hierarchical n-gram features up to length 8, it should exceed 0.52 dev accuracy. Failure would be dev accuracy ≤ 0.5157 or inference cost > 2× label-gbdt.
```
```python
"""CharCNN: convolutional character n-gram model for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: embedding(65,E) -> multi-kernel conv1d(k in K, F filters each, ReLU) -> max-over-time pool -> linear(C).
Train: Adam, cross-entropy, L2. Hyperparams chosen on last 20% tuning split, then retrain on all data.
Export: int32 magic 0x434E4E31, d, E, nk, C; int32 kernel_sizes[nk]; int32 F; float32 emb[65*E];
        for each kernel: float32 W[F*k*E], b[F]; float32 W_out[total_F*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Fixed architecture
E = 64
KERNEL_SIZES = [1, 2, 3, 4, 5, 6, 7, 8]
F = 32
C = 65
D = 16

# Tuning grid
GRID = [
    {"lr": 1e-3, "l2": 1e-4, "epochs": 20},
    {"lr": 3e-3, "l2": 1e-4, "epochs": 15},
    {"lr": 1e-3, "l2": 1e-5, "epochs": 25},
]
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(rng):
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / (C + E))).astype(np.float32)
    conv_W = []
    conv_b = []
    for k in KERNEL_SIZES:
        fan_in = k * E
        W = (rng.uniform(-1, 1, (F, k, E)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
        b = np.zeros(F, np.float32)
        conv_W.append(W)
        conv_b.append(b)
    total_F = len(KERNEL_SIZES) * F
    W_out = (rng.uniform(-1, 1, (total_F, C)) * math.sqrt(6.0 / (total_F + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)
    return [emb] + conv_W + conv_b + [W_out, b_out]

def param_shapes():
    shapes = [(C, E)]
    for k in KERNEL_SIZES:
        shapes.append((F, k, E))
        shapes.append((F,))
    total_F = len(KERNEL_SIZES) * F
    shapes.append((total_F, C))
    shapes.append((C,))
    return shapes

def flatten_params(params):
    return np.concatenate([p.ravel() for p in params])

def unflatten_params(flat, shapes):
    params = []
    idx = 0
    for s in shapes:
        sz = int(np.prod(s))
        params.append(flat[idx:idx+sz].reshape(s))
        idx += sz
    return params

def im2col_batch(X_emb, k):
    # X_emb: (B, D, E) -> (B, D-k+1, k*E)
    B, D, E = X_emb.shape
    out_len = D - k + 1
    cols = np.lib.stride_tricks.sliding_window_view(X_emb, (k, E), axis=(1, 2))
    # cols: (B, out_len, 1, k, E) -> (B, out_len, k*E)
    return cols.reshape(B, out_len, k * E)

def forward(params, X, y=None):
    # X: (B, D) int
    shapes = param_shapes()
    emb = params[0]
    conv_W = params[1:1+2*len(KERNEL_SIZES):2]
    conv_b = params[2:2+2*len(KERNEL_SIZES):2]
    W_out = params[-2]
    b_out = params[-1]
    B = X.shape[0]
    # Embedding
    X_emb = emb[X]  # (B, D, E)
    pooled = []
    cache = {"X_emb": X_emb, "conv_out": [], "max_idx": []}
    for ki, k in enumerate(KERNEL_SIZES):
        W = conv_W[ki]  # (F, k, E)
        b = conv_b[ki]  # (F,)
        # im2col
        cols = im2col_batch(X_emb, k)  # (B, L, k*E)
        L = cols.shape[1]
        W_flat = W.reshape(F, k * E)  # (F, k*E)
        # (B, L, k*E) @ (k*E, F) -> (B, L, F)
        conv_out = np.matmul(cols, W_flat.T) + b  # (B, L, F)
        # Max over time
        max_idx = np.argmax(conv_out, axis=1)  # (B, F)
        max_val = np.take_along_axis(conv_out, max_idx[:, None, :], axis=1).squeeze(1)  # (B, F)
        pooled.append(max_val)
        cache["conv_out"].append(conv_out)
        cache["max_idx"].append(max_idx)
    concat = np.concatenate(pooled, axis=1)  # (B, total_F)
    logits = concat @ W_out + b_out  # (B, C)
    cache["concat"] = concat
    if y is not None:
        # Cross-entropy loss
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
        return logits, probs, loss, cache
    return logits, None, None, cache

def backward(params, cache, y, probs, l2):
    B = y.shape[0]
    shapes = param_shapes()
    total_F = len(KERNEL_SIZES) * F
    # dL/dlogits
    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    # Output layer
    concat = cache["concat"]  # (B, total_F)
    W_out = params[-2]
    dW_out = concat.T @ dlogits + l2 * W_out
    db_out = dlogits.sum(axis=0)
    dconcat = dlogits @ W_out.T  # (B, total_F)
    # Split per kernel
    grads = [None] * len(params)
    grads[-2] = dW_out.astype(np.float32)
    grads[-1] = db_out.astype(np.float32)
    offset = 0
    for ki, k in enumerate(KERNEL_SIZES):
        Fk = F
        dpool = dconcat[:, offset:offset+Fk]  # (B, F)
        offset += Fk
        conv_out = cache["conv_out"][ki]  # (B, L, F)
        max_idx = cache["max_idx"][ki]    # (B, F)
        B, L, F_ = conv_out.shape
        # dL/dconv_out: zero except at max indices
        dconv = np.zeros_like(conv_out)
        dconv[np.arange(B)[:, None], max_idx, np.arange(F_)] = dpool
        # dL/dW, dL/db
        cols = im2col_batch(cache["X_emb"], k)  # (B, L, k*E)
        cols_flat = cols.reshape(B * L, k * E)
        dconv_flat = dconv.reshape(B * L, F)
        W = params[1 + 2*ki]  # (F, k, E)
        dW_flat = dconv_flat.T @ cols_flat + l2 * W.reshape(F, k*E)
        db = dconv_flat.sum(axis=0)
        grads[1 + 2*ki] = dW_flat.reshape(F, k, E).astype(np.float32)
        grads[2 + 2*ki] = db.astype(np.float32)
        # dL/dcols
        dcols_flat = dconv_flat @ W.reshape(F, k*E)
        dcols = dcols_flat.reshape(B, L, k*E)
        # dL/dX_emb via col2im (accumulate)
        if ki == 0:
            dX_emb = np.zeros_like(cache["X_emb"])
        # Scatter add: for each position in window, add gradient
        # dcols[b, l, :] corresponds to X_emb[b, l:l+k, :]
        # We can use a loop over k (small) for simplicity
        for kk in range(k):
            dX_emb[:, kk:kk+L, :] += dcols[:, :, kk*E:(kk+1)*E]
    # Embedding gradient
    X = cache.get("X_idx")
    if X is None:
        # Reconstruct from X_emb? We need input indices.
        # Store X in cache during forward
        pass
    # We'll pass X separately
    return grads, dX_emb

def backward_emb(dX_emb, X, E, C):
    # dX_emb: (B, D, E), X: (B, D) int
    # dEmb: (C, E)
    dEmb = np.zeros((C, E), np.float32)
    B, D = X.shape
    for b in range(B):
        for d in range(D):
            dEmb[X[b, d]] += dX_emb[b, d]
    return dEmb

def evaluate(params, X, y):
    logits, _, _, _ = forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_one_config(params_init, X_tr, y_tr, X_val, y_val, cfg, rng):
    params = [p.copy() for p in params_init]
    shapes = param_shapes()
    flat = flatten_params(params)
    # Adam state
    m = np.zeros_like(flat)
    v = np.zeros_like(flat)
    t = 0
    n = X_tr.shape[0]
    best_val = 0.0
    best_flat = None
    for epoch in range(cfg["epochs"]):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_tr[idx]
            yb = y_tr[idx]
            t += 1
            logits, probs, loss, cache = forward(params, Xb, yb)
            cache["X_idx"] = Xb
            grads, dX_emb = backward(params, cache, yb, probs, cfg["l2"])
            dEmb = backward_emb(dX_emb, Xb, E, C)
            grads[0] = dEmb
            g_flat = flatten_params(grads)
            m = 0.9 * m + 0.1 * g_flat
            v = 0.999 * v + 0.001 * g_flat * g_flat
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            flat -= cfg["lr"] * m_hat / (np.sqrt(v_hat) + 1e-8)
            params = unflatten_params(flat, shapes)
        val_acc = evaluate(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_flat = flat.copy()
    if best_flat is not None:
        flat = best_flat
        params = unflatten_params(flat, shapes)
    return params, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    assert X.shape[1] == D
    assert y.max() < C
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    params_init = init_params(rng)
    best_params = None
    best_score = -1.0
    best_cfg = None
    for cfg in GRID:
        params, score = train_one_config(params_init, X_tr, y_tr, X_val, y_val, cfg, rng)
        if score > best_score:
            best_score = score
            best_params = params
            best_cfg = cfg
    # Retrain on all data with best config
    print(f"Best config: {best_cfg}, val_acc={best_score:.4f}", file=sys.stderr)
    params, _ = train_one_config(best_params, X, y, X_val, y_val, best_cfg, rng)
    # Pack weights
    shapes = param_shapes()
    emb = best_params[0]
    conv_W = best_params[1:1+2*len(KERNEL_SIZES):2]
    conv_b = best_params[2:2+2*len(KERNEL_SIZES):2]
    W_out = best_params[-2]
    b_out = best_params[-1]
    total_F = len(KERNEL_SIZES) * F
    out = struct.pack("<5i", 0x434E4E31, D, E, len(KERNEL_SIZES), C)
    out += struct.pack(f"<{len(KERNEL_SIZES)}i", *KERNEL_SIZES)
    out += struct.pack("<i", F)
    out += emb.astype("<f4").tobytes()
    for W, b in zip(conv_W, conv_b):
        out += W.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* CharCNN inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: int32 magic=0x434E4E31, d, E, nk, C; int32 kernel_sizes[nk]; int32 F;
 * float32 emb[65*E]; for each kernel: float32 W[F*k*E], b[F]; float32 W_out[total_F*C], b_out[C]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], nk = hd[3], C = hd[4];
    if (d != 16 || C != 65 || nk <= 0 || nk > 16 || E <= 0 || E > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    int32_t *kernels = hd + 5;
    int F = kernels[nk];
    float *ptr = (float *)(kernels + nk + 1);
    long expected = 5 + nk + 1; // int32 count
    expected = (expected * 4 + 3) / 4; // align to float
    // But we just use pointer arithmetic
    float *emb = ptr; ptr += 65 * E;
    float **conv_W = malloc(nk * sizeof(float*));
    float **conv_b = malloc(nk * sizeof(float*));
    for (int ki = 0; ki < nk; ki++) {
        int k = kernels[ki];
        conv_W[ki] = ptr; ptr += F * k * E;
        conv_b[ki] = ptr; ptr += F;
    }
    int total_F = nk * F;
    float *W_out = ptr; ptr += total_F * C;
    float *b_out = ptr; ptr += C;
    // Validate size
    long used = (unsigned char *)ptr - wb;
    if (used != nw) { fprintf(stderr, "weights size mismatch: used=%ld file=%ld\n", used, nw); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc((d) * F * sizeof(float)); // max len d
    float *pooled = malloc(total_F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // Convolutions + max pooling
        int poff = 0;
        for (int ki = 0; ki < nk; ki++) {
            int ks = kernels[ki];
            int L = d - ks + 1;
            const float *W = conv_W[ki];
            const float *b = conv_b[ki];
            for (int f = 0; f < F; f++) {
                float maxv = -1e30f;
                for (int l = 0; l < L; l++) {
                    float sum = b[f];
                    const float *wf = W + f * ks * E;
                    for (int kk = 0; kk < ks; kk++) {
                        const float *xk = x_emb + (l + kk) * E;
                        for (int e = 0; e < E; e++) {
                            sum += xk[e] * wf[kk * E + e];
                        }
                    }
                    if (sum > maxv) maxv = sum;
                }
                pooled[poff++] = maxv;
            }
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < total_F; f++) {
                sum += pooled[f] * W_out[f * C + c];
            }
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        float bestv = logits[0];
        for (int c = 1; c < C; c++) {
            if (logits[c] > bestv) { bestv = logits[c]; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```