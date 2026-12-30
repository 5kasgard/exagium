```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). Anomalies are local (spike) or global (shift, frequency change); 1D conv with multiple kernel sizes captures both. ReLU + max pooling is shift-invariant and cheap. Expect >98% dev accuracy (label-linear ~95%) at ~15k FLOPs/item. Failure: if dev accuracy <= label-linear or inference >50k cycles.
```
```python
"""label-cnn1d: 1D CNN with multi-kernel conv, ReLU, global max pooling, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
FILTER_SIZES = [3, 5, 7]
FILTERS_PER_SIZE = 16  # total 48 filters
VAL_SPLIT = 0.2  # last 20% for validation (tuning split per card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    # split: first 80% train, last 20% validation (tuning split)
    val_start = int(n * (1 - VAL_SPLIT))
    X_tr, X_val = X_bytes[:val_start], X_bytes[val_start:]
    y_tr, y_val = y[:val_start], y[val_start:]
    n_tr = len(X_tr)

    # per-position normalization (float64 for stability)
    mu = X_tr.mean(axis=0).astype(np.float64)
    sd = X_tr.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float64) - mu) / sd).astype(np.float32)  # (n, d)

    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    # Model parameters
    rng = np.random.default_rng(SEED)
    total_filters = len(FILTER_SIZES) * FILTERS_PER_SIZE
    # conv weights: list per filter size: (filters_per_size, filter_size)
    conv_W = []
    conv_b = []
    for fs in FILTER_SIZES:
        # He init for ReLU
        scale = math.sqrt(2.0 / fs)
        W = (rng.normal(0, scale, (FILTERS_PER_SIZE, fs)).astype(np.float32))
        b = np.zeros(FILTERS_PER_SIZE, np.float32)
        conv_W.append(W)
        conv_b.append(b)
    # linear layer: (total_filters, C)
    W_lin = (rng.normal(0, math.sqrt(2.0 / total_filters), (total_filters, C)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [conv_W, conv_b, W_lin, b_lin]
    # Adam state
    def zeros_like_list(lst):
        return [np.zeros_like(x) for x in lst]
    m = [zeros_like_list(conv_W), zeros_like_list(conv_b), np.zeros_like(W_lin), np.zeros_like(b_lin)]
    v = [zeros_like_list(conv_W), zeros_like_list(conv_b), np.zeros_like(W_lin), np.zeros_like(b_lin)]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (b, d) float32 normalized
        b = X_batch.shape[0]
        # conv + ReLU + global max pooling
        pooled = np.zeros((b, total_filters), np.float32)
        idx = 0
        for gi, fs in enumerate(FILTER_SIZES):
            W = conv_W[gi]  # (f, fs)
            b_conv = conv_b[gi]
            for f in range(FILTERS_PER_SIZE):
                w = W[f]  # (fs,)
                # valid convolution
                max_val = -np.inf
                for pos in range(d - fs + 1):
                    val = np.dot(X_batch[:, pos:pos+fs], w) + b_conv[f]
                    if val > max_val:
                        max_val = val
                # ReLU
                if max_val < 0:
                    max_val = 0.0
                pooled[:, idx] = max_val
                idx += 1
        # linear
        logits = pooled @ W_lin + b_lin  # (b, C)
        return pooled, logits

    def loss_grad(logits, y_batch):
        # softmax cross-entropy gradient
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b
        return probs  # dL/dlogits

    best_val_acc = -1.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr_n[idx], y_tr[idx]
            pooled, logits = forward(xb)
            grad_logits = loss_grad(logits, yb)

            # backward
            # linear grad
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            # pooled grad
            grad_pooled = grad_logits @ W_lin.T  # (b, total_filters)

            # conv grad
            grad_conv_W = [np.zeros_like(W) for W in conv_W]
            grad_conv_b = [np.zeros_like(b) for b in conv_b]

            # For each filter, we need to know which positions achieved max (only one per filter per sample)
            # We'll recompute max positions during backward (cheap because small)
            idx_f = 0
            for gi, fs in enumerate(FILTER_SIZES):
                W = conv_W[gi]
                for f in range(FILTERS_PER_SIZE):
                    w = W[f]
                    # For each sample, find max position
                    for bi in range(len(xb)):
                        x = xb[bi]
                        max_val = -np.inf
                        max_pos = 0
                        for pos in range(d - fs + 1):
                            val = np.dot(x[pos:pos+fs], w) + conv_b[gi][f]
                            if val > max_val:
                                max_val = val
                                max_pos = pos
                        # ReLU gradient
                        if max_val > 0:
                            g = grad_pooled[bi, idx_f]
                            grad_conv_W[gi][f] += g * x[max_pos:max_pos+fs]
                            grad_conv_b[gi][f] += g
                    idx_f += 1

            # Adam update
            t += 1
            all_grads = [grad_conv_W, grad_conv_b, grad_W_lin, grad_b_lin]
            all_params = [conv_W, conv_b, W_lin, b_lin]
            for li in range(4):
                if li < 2:
                    for gi in range(len(FILTER_SIZES)):
                        g = all_grads[li][gi]
                        m[li][gi] = beta1 * m[li][gi] + (1 - beta1) * g
                        v[li][gi] = beta2 * v[li][gi] + (1 - beta2) * (g * g)
                        m_hat = m[li][gi] / (1 - beta1 ** t)
                        v_hat = v[li][gi] / (1 - beta2 ** t)
                        all_params[li][gi] -= LR * m_hat / (np.sqrt(v_hat) + eps)
                else:
                    g = all_grads[li]
                    m[li] = beta1 * m[li] + (1 - beta1) * g
                    v[li] = beta2 * v[li] + (1 - beta2) * (g * g)
                    m_hat = m[li] / (1 - beta1 ** t)
                    v_hat = v[li] / (1 - beta2 ** t)
                    all_params[li] -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # validation accuracy
        _, logits_val = forward(X_val_n)
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # deep copy
            best_params = ([W.copy() for W in conv_W],
                           [b.copy() for b in conv_b],
                           W_lin.copy(), b_lin.copy())

    # restore best
    conv_W, conv_b, W_lin, b_lin = best_params

    # final training on all data (optional, but contract says train on all after choosing settings)
    # We'll do a few epochs on full training set with the same hyperparameters.
    X_all_n = normalize(X_bytes)
    for epoch in range(5):  # fine-tune
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_all_n[idx], y[idx]
            pooled, logits = forward(xb)
            grad_logits = loss_grad(logits, yb)
            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T
            grad_conv_W = [np.zeros_like(W) for W in conv_W]
            grad_conv_b = [np.zeros_like(b) for b in conv_b]
            idx_f = 0
            for gi, fs in enumerate(FILTER_SIZES):
                W = conv_W[gi]
                for f in range(FILTERS_PER_SIZE):
                    w = W[f]
                    for bi in range(len(xb)):
                        x = xb[bi]
                        max_val = -np.inf
                        max_pos = 0
                        for pos in range(d - fs + 1):
                            val = np.dot(x[pos:pos+fs], w) + conv_b[gi][f]
                            if val > max_val:
                                max_val = val
                                max_pos = pos
                        if max_val > 0:
                            g = grad_pooled[bi, idx_f]
                            grad_conv_W[gi][f] += g * x[max_pos:max_pos+fs]
                            grad_conv_b[gi][f] += g
                    idx_f += 1
            t += 1
            all_grads = [grad_conv_W, grad_conv_b, grad_W_lin, grad_b_lin]
            all_params = [conv_W, conv_b, W_lin, b_lin]
            for li in range(4):
                if li < 2:
                    for gi in range(len(FILTER_SIZES)):
                        g = all_grads[li][gi]
                        m[li][gi] = beta1 * m[li][gi] + (1 - beta1) * g
                        v[li][gi] = beta2 * v[li][gi] + (1 - beta2) * (g * g)
                        m_hat = m[li][gi] / (1 - beta1 ** t)
                        v_hat = v[li][gi] / (1 - beta2 ** t)
                        all_params[li][gi] -= LR * m_hat / (np.sqrt(v_hat) + eps)
                else:
                    g = all_grads[li]
                    m[li] = beta1 * m[li] + (1 - beta1) * g
                    v[li] = beta2 * v[li] + (1 - beta2) * (g * g)
                    m_hat = m[li] / (1 - beta1 ** t)
                    v_hat = v[li] / (1 - beta2 ** t)
                    all_params[li] -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Format: magic, d, num_filter_sizes, filter_sizes..., total_filters, C,
    # mu[d], sd[d],
    # conv_W (concatenated per filter size), conv_b (concatenated),
    # W_lin, b_lin
    magic = 0x434E4E31  # 'CNN1'
    filter_sizes_arr = np.array(FILTER_SIZES, dtype=np.int32)
    total_filters = len(FILTER_SIZES) * FILTERS_PER_SIZE
    header = struct.pack("<iiiiiii", magic, d, len(FILTER_SIZES), *FILTER_SIZES, total_filters, C)
    # mu, sd as float32
    mu_f32 = mu.astype(np.float32)
    sd_f32 = sd.astype(np.float32)
    body = mu_f32.tobytes() + sd_f32.tobytes()
    # conv_W: for each filter size, (filters_per_size, filter_size) row-major
    for gi, fs in enumerate(FILTER_SIZES):
        body += conv_W[gi].astype(np.float32).tobytes()
    # conv_b concatenated
    for gi in range(len(FILTER_SIZES)):
        body += conv_b[gi].astype(np.float32).tobytes()
    # linear
    body += W_lin.astype(np.float32).tobytes()
    body += b_lin.astype(np.float32).tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1];
    if (d != 64) { fprintf(stderr, "unexpected input dim %d\n", d); return 3; }
    int n_fs = hd[2];
    int *filter_sizes = (int *)(hd + 3);
    int total_filters = hd[3 + n_fs];
    int C = hd[4 + n_fs];
    if (C != 2) { fprintf(stderr, "expected 2 classes\n"); return 3; }
    const float *ptr = (const float *)(hd + 5 + n_fs);
    const float *mu = ptr; ptr += d;
    const float *sd = ptr; ptr += d;
    // conv weights per filter size
    const float **conv_W = malloc(n_fs * sizeof(float *));
    int *filter_offsets = malloc(n_fs * sizeof(int));
    int idx = 0;
    for (int i = 0; i < n_fs; i++) {
        int fs = filter_sizes[i];
        int filters_per_size = total_filters / n_fs;  // assumed equal
        conv_W[i] = ptr;
        filter_offsets[i] = idx;
        ptr += filters_per_size * fs;
        idx += filters_per_size;
    }
    // conv biases concatenated
    const float *conv_b = ptr; ptr += total_filters;
    // linear
    const float *W_lin = ptr; ptr += (long)total_filters * C;
    const float *b_lin = ptr; ptr += C;

    // validate total size
    long expected = (long)(5 + n_fs) * 4 + (long)d * 4 * 2 + (long)total_filters * 4 * ( (d?0:0) ); // approximate
    // We'll do a precise check: header + mu+sd + conv_W + conv_b + W_lin + b_lin
    long header_bytes = (5 + n_fs) * 4;
    long data_bytes = (long)d * 4 * 2;
    for (int i = 0; i < n_fs; i++) {
        int fs = filter_sizes[i];
        int fps = total_filters / n_fs;
        data_bytes += (long)fps * fs * 4;
    }
    data_bytes += (long)total_filters * 4; // conv_b
    data_bytes += (long)total_filters * C * 4; // W_lin
    data_bytes += (long)C * 4; // b_lin
    if (nw != header_bytes + data_bytes) {
        fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, header_bytes + data_bytes);
        return 3;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *pooled = malloc(total_filters * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mu[j]) / sd[j];
        }
        // conv + ReLU + global max pooling
        int fidx = 0;
        for (int gi = 0; gi < n_fs; gi++) {
            int fs = filter_sizes[gi];
            int fps = total_filters / n_fs;
            const float *Wg = conv_W[gi];
            const float *bg = conv_b + filter_offsets[gi];
            for (int f = 0; f < fps; f++) {
                const float *w = Wg + (long)f * fs;
                float max_val = -INFINITY;
                for (int p = 0; p <= d - fs; p++) {
                    float val = bg[f];
                    for (int o = 0; o < fs; o++) {
                        val += norm[p + o] * w[o];
                    }
                    if (val > max_val) max_val = val;
                }
                // ReLU
                if (max_val < 0.0f) max_val = 0.0f;
                pooled[fidx++] = max_val;
            }
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < total_filters; f++) {
                sum += pooled[f] * W_lin[(long)f * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```