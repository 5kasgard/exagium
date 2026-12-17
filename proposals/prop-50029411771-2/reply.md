```hypothesis
Family: label-cnn1d (1D CNN with multi-kernel max-pooling + linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample quantized sinusoids.
A small CNN with kernels 3/5/7 captures these translation-invariantly; max-pooling gives fixed-size features.
A linear head on pooled features + global mean/std is cheap and expressive.
Failure mode: If dev accuracy ≤ label-linear (≈90%) or CPU cost exceeds 2× label-linear, the family is not worthwhile.
```
```python
"""label-cnn1d: 1D CNN with kernels 3,5,7 (8 filters each), ReLU, global max-pool, + mean/std, linear head.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Two-phase: tune on last 20% of train, then retrain on all.
Weights format (little-endian):
  magic(0x434E4E31), d, n_kernels, kernel_sizes[3], filters_per_kernel[3], extra_feats, n_classes
  mean[d], std[d] (float32)
  filters[total_filters][max_kernel] (float32, padded with 0)
  W_lin[(total_filters+extra_feats) x n_classes] (float32)
  b_lin[n_classes] (float32)
"""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10
VAL_FRACTION = 0.2
KERNEL_SIZES = [3, 5, 7]
FILTERS_PER_KERNEL = 8
EXTRA_FEATS = 2  # mean, std of normalized window


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / np.where(std > 0, std, 1.0)


def conv1d_maxpool(X, W, kernel_sizes, filters_per_kernel):
    """X: (N, d) float32, W: list of (K, F) per kernel. Returns (N, total_F) float32."""
    N, d = X.shape
    outs = []
    for ks, Wk in zip(kernel_sizes, W):
        F = Wk.shape[1]
        out_len = d - ks + 1
        if out_len <= 0:
            outs.append(np.zeros((N, F), np.float32))
            continue
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(X, ks, axis=1)  # (N, out_len, ks)
        # (N, out_len, ks) @ (ks, F) -> (N, out_len, F)
        conv = np.einsum('nlk,kf->nlf', cols, Wk)
        conv = np.maximum(conv, 0)  # ReLU
        pooled = conv.max(axis=1)   # (N, F)
        outs.append(pooled)
    return np.concatenate(outs, axis=1) if outs else np.zeros((N, 0), np.float32)


def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def evaluate(Z, y, W_lin, b_lin):
    logits = Z @ W_lin + b_lin
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_phase(X, y, mean, std, kernel_sizes, filters_per_kernel, W_lin, b_lin, filters, epochs, rng, verbose=False):
    N, d = X.shape
    total_F = sum(filters_per_kernel)
    W_lin = W_lin.copy()
    b_lin = b_lin.copy()
    filters = [f.copy() for f in filters]
    state_W = [np.zeros_like(f) for f in filters]
    state_b = [np.zeros_like(f) for f in filters]
    state_Wlin = np.zeros_like(W_lin)
    state_blin = np.zeros_like(b_lin)
    t = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            # forward
            Z = conv1d_maxpool(xb, filters, kernel_sizes, filters_per_kernel)
            # extra features
            x_norm = normalize(xb, mean, std)
            mu = x_norm.mean(axis=1, keepdims=True)
            sg = x_norm.std(axis=1, keepdims=True)
            Z = np.concatenate([Z, mu, sg], axis=1)
            logits = Z @ W_lin + b_lin
            # loss grad
            g = softmax_cross_entropy_grad(logits, yb)
            # linear grads
            grad_Wlin = Z.T @ g + L2 * W_lin
            grad_blin = g.sum(axis=0)
            # backprop to pooled features
            gZ = g @ W_lin.T  # (B, total_F+2)
            gZ_pool = gZ[:, :total_F]
            # backprop through max-pool + ReLU + conv
            # For each kernel group
            pos = 0
            grad_filters = []
            for ks, Fk in zip(kernel_sizes, filters_per_kernel):
                if Fk == 0:
                    grad_filters.append(np.zeros((ks, Fk), np.float32))
                    continue
                gk = gZ_pool[:, pos:pos + Fk]  # (B, Fk)
                pos += Fk
                # max-pool gradient: route to max position
                # recompute conv to find max indices
                cols = np.lib.stride_tricks.sliding_window_view(xb, ks, axis=1)  # (B, out_len, ks)
                conv = np.einsum('blk,kf->blf', cols, filters[k_idx])
                conv_relu = np.maximum(conv, 0)
                max_idx = conv_relu.argmax(axis=1)  # (B, Fk)
                # scatter gradient
                g_conv = np.zeros_like(conv_relu)
                for b in range(xb.shape[0]):
                    for f in range(Fk):
                        g_conv[b, max_idx[b, f], f] = gk[b, f]
                # ReLU mask
                g_conv *= (conv > 0)
                # gradient wrt filters: (ks, Fk)
                gf = np.einsum('blk,blf->kf', cols, g_conv) / xb.shape[0]
                gf += L2 * filters[k_idx]
                grad_filters.append(gf)
            # Adam updates
            t += 1
            beta1, beta2 = 0.9, 0.999
            for k_idx, (f, gf, m, v) in enumerate(zip(filters, grad_filters, state_W, state_b)):
                m *= beta1; m += (1 - beta1) * gf
                v *= beta2; v += (1 - beta2) * gf * gf
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                f -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m, v = state_Wlin, state_blin
            m *= beta1; m += (1 - beta1) * grad_Wlin
            v *= beta2; v += (1 - beta2) * grad_Wlin * grad_Wlin
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            W_lin -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
            m, v = state_blin[0], state_blin[1]  # reuse arrays
            m *= beta1; m += (1 - beta1) * grad_blin
            v *= beta2; v += (1 - beta2) * grad_blin * grad_blin
            m_hat = m / (1 - beta1 ** t)
            v_hat = v / (1 - beta2 ** t)
            b_lin -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return filters, W_lin, b_lin


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # split for tuning
    N = X.shape[0]
    val_size = int(N * VAL_FRACTION)
    train_size = N - val_size
    idx = np.arange(N)
    rng.shuffle(idx)
    train_idx, val_idx = idx[:train_size], idx[train_size:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # per-position normalization on train
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)

    # init filters
    filters = []
    for ks in KERNEL_SIZES:
        Fk = FILTERS_PER_KERNEL
        scale = math.sqrt(6.0 / ks)
        Wk = rng.uniform(-scale, scale, (ks, Fk)).astype(np.float32)
        filters.append(Wk)

    total_F = sum(FILTERS_PER_KERNEL)
    lin_in = total_F + EXTRA_FEATS
    scale = math.sqrt(6.0 / lin_in)
    W_lin = rng.uniform(-scale, scale, (lin_in, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # Phase 1: train on train split, validate on val split with early stopping
    best_val = -1
    best_epoch = 0
    best_filters = None
    best_Wlin = None
    best_blin = None
    patience = 0
    for ep in range(MAX_EPOCHS):
        filters, W_lin, b_lin = train_phase(X_train_n, y_train, mean, std,
                                            KERNEL_SIZES, FILTERS_PER_KERNEL,
                                            W_lin, b_lin, filters, 1, rng)
        # validate
        Z_val = conv1d_maxpool(X_val_n, filters, KERNEL_SIZES, FILTERS_PER_KERNEL)
        mu = X_val_n.mean(axis=1, keepdims=True)
        sg = X_val_n.std(axis=1, keepdims=True)
        Z_val = np.concatenate([Z_val, mu, sg], axis=1)
        val_acc = evaluate(Z_val, y_val, W_lin, b_lin)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = ep
            best_filters = [f.copy() for f in filters]
            best_Wlin = W_lin.copy()
            best_blin = b_lin.copy()
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Phase 2: retrain on full data for best_epoch+1 epochs
    X_full_n = normalize(X.astype(np.float32), mean, std)
    filters = [rng.uniform(-math.sqrt(6.0/ks), math.sqrt(6.0/ks), (ks, FILTERS_PER_KERNEL)).astype(np.float32)
               for ks in KERNEL_SIZES]
    W_lin = rng.uniform(-math.sqrt(6.0/lin_in), math.sqrt(6.0/lin_in), (lin_in, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    filters, W_lin, b_lin = train_phase(X_full_n, y, mean, std,
                                        KERNEL_SIZES, FILTERS_PER_KERNEL,
                                        W_lin, b_lin, filters, best_epoch + 1, rng)

    # Save weights
    magic = 0x434E4E31  # "CNN1"
    n_kernels = len(KERNEL_SIZES)
    max_k = max(KERNEL_SIZES)
    total_F = sum(FILTERS_PER_KERNEL)
    # compute expected size
    hdr = struct.pack("<7i", magic, d, n_kernels, *KERNEL_SIZES, *FILTERS_PER_KERNEL, EXTRA_FEATS, C)
    mean_bytes = mean.astype("<f4").tobytes()
    std_bytes = std.astype("<f4").tobytes()
    # filters padded to max_k
    filter_bytes = b""
    for f in filters:
        ks, Fk = f.shape
        padded = np.zeros((max_k, Fk), np.float32)
        padded[:ks] = f
        filter_bytes += padded.astype("<f4").tobytes()
    Wlin_bytes = W_lin.astype("<f4").tobytes()
    blin_bytes = b_lin.astype("<f4").tobytes()
    out = hdr + mean_bytes + std_bytes + filter_bytes + Wlin_bytes + blin_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0/1).
 * Weights format matches train.py (little-endian).
 */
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
    if (nw < 28 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1];
    int n_kernels = hd[2];
    if (n_kernels != 3) { fprintf(stderr, "expected 3 kernels\n"); return 3; }
    int kernel_sizes[3] = {hd[3], hd[4], hd[5]};
    int filters_per_kernel[3] = {hd[6], hd[7], hd[8]};
    int extra_feats = hd[9];
    int C = hd[10];
    if (C != 2 || extra_feats != 2) { fprintf(stderr, "bad header\n"); return 3; }
    int total_F = filters_per_kernel[0] + filters_per_kernel[1] + filters_per_kernel[2];
    int lin_in = total_F + extra_feats;
    int max_k = kernel_sizes[0];
    for (int i = 1; i < 3; i++) if (kernel_sizes[i] > max_k) max_k = kernel_sizes[i];

    // pointers into weight buffer
    float *mean = (float *)(hd + 11);
    float *std = mean + d;
    float *filters = std + d;  // [3][max_k][Fk] padded
    float *Wlin = filters + 3 * max_k * 8;  // max Fk=8
    float *blin = Wlin + lin_in * C;

    // validate size
    long expected = 11*4 + d*4*2 + 3*max_k*8*4 + lin_in*C*4 + C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *pool = malloc(total_F * sizeof(float));
    float *lin = malloc(lin_in * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            float v = xi[j];
            float s = std[j];
            xnorm[j] = (v - mean[j]) / (s > 0 ? s : 1.0f);
        }
        // extra features
        float mu = 0, sq = 0;
        for (int j = 0; j < d; j++) { mu += xnorm[j]; sq += xnorm[j]*xnorm[j]; }
        mu /= d; float sg = sqrtf(sq/d - mu*mu);
        // conv + maxpool per kernel
        int pool_idx = 0;
        for (int ki = 0; ki < 3; ki++) {
            int ks = kernel_sizes[ki];
            int Fk = filters_per_kernel[ki];
            int out_len = d - ks + 1;
            if (out_len <= 0) {
                for (int f = 0; f < Fk; f++) pool[pool_idx++] = 0;
                continue;
            }
            float *Wk = filters + ki * max_k * 8;  // padded to 8 filters
            for (int f = 0; f < Fk; f++) {
                float maxv = -1e30f;
                for (int p = 0; p < out_len; p++) {
                    float sum = 0;
                    for (int kk = 0; kk < ks; kk++) {
                        sum += xnorm[p + kk] * Wk[kk * 8 + f];
                    }
                    if (sum > 0 && sum > maxv) maxv = sum;
                }
                pool[pool_idx++] = (maxv > -1e30f) ? maxv : 0;
            }
        }
        // linear layer
        memcpy(lin, pool, total_F * sizeof(float));
        lin[total_F] = mu;
        lin[total_F + 1] = sg;
        for (int c = 0; c < C; c++) {
            float sum = blin[c];
            for (int j = 0; j < lin_in; j++) sum += lin[j] * Wlin[j * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```