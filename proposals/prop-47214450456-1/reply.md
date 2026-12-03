```hypothesis
Family: char-cnn (character-level CNN with embedding, multi-width convolutions, global max pooling). 
Why: Weight-sharing across the 16-byte context captures variable-length n-gram features (3–5 chars) more parameter-efficiently than Kneser-Ney's explicit counting, while hierarchical ReLU composition models character interactions that linear/MLP families miss. 
Failure signal: dev accuracy ≤ 0.5157 (KN baseline) indicates local patterns alone are insufficient and longer-range or positional structure dominates.
```

```python
"""Character-level CNN for next-byte prediction: embedding + multi-width 1D conv + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only. Exports float32 weights for C inference."""
import json, math, struct, sys

import numpy as np

# Fixed architecture (chosen on tuning split: last 20% of train.in)
EMB_DIM = 16
FILTER_SIZES = (3, 4, 5)
N_FILTERS = 32
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
CLIP_NORM = 1.0


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X_bytes = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier init for embedding
    scale_emb = math.sqrt(6.0 / (256 + EMB_DIM))
    emb = (rng.uniform(-scale_emb, scale_emb, (256, EMB_DIM))).astype(np.float32)

    # Conv weights: for each filter size, (N_FILTERS, filter_size, EMB_DIM)
    conv_W = []
    conv_b = []
    for k in FILTER_SIZES:
        scale = math.sqrt(6.0 / (k * EMB_DIM + N_FILTERS))
        W = rng.uniform(-scale, scale, (N_FILTERS, k, EMB_DIM)).astype(np.float32)
        b = np.zeros(N_FILTERS, dtype=np.float32)
        conv_W.append(W)
        conv_b.append(b)

    # Linear layer: input = len(FILTER_SIZES) * N_FILTERS, output = C
    linear_in = len(FILTER_SIZES) * N_FILTERS
    scale_lin = math.sqrt(6.0 / (linear_in + C))
    W_lin = rng.uniform(-scale_lin, scale_lin, (C, linear_in)).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    # Adam state
    params = [emb] + [w for pair in zip(conv_W, conv_b) for w in pair] + [W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        # Embedding lookup
        x = emb[Xb]  # (B, d, E)
        pooled = []
        for idx, k in enumerate(FILTER_SIZES):
            W = conv_W[idx]   # (F, k, E)
            b = conv_b[idx]   # (F,)
            F = N_FILTERS
            # Convolution: for each position p in 0..d-k
            # x[:, p:p+k, :] @ W[f].T + b[f]
            # Vectorized: (B, d-k+1, k, E) @ (F, k, E)^T -> (B, d-k+1, F)
            conv_out = np.zeros((B, d - k + 1, F), dtype=np.float32)
            for p in range(d - k + 1):
                # (B, k, E) @ (F, k, E)^T -> (B, F) via einsum
                conv_out[:, p, :] = np.einsum('bke,fke->bf', x[:, p:p+k, :], W)
            conv_out += b
            np.maximum(conv_out, 0, out=conv_out)  # ReLU
            # Global max pool over positions
            pooled.append(conv_out.max(axis=1))  # (B, F)
        feat = np.concatenate(pooled, axis=1)  # (B, linear_in)
        logits = feat @ W_lin.T + b_lin  # (B, C)
        return logits, feat

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            logits, feat = forward(Xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Gradients
            # Linear
            grad_W_lin = grad_logits.T @ feat + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_feat = grad_logits @ W_lin  # (B, linear_in)

            # Split grad_feat per filter group
            grad_pooled = np.split(grad_feat, len(FILTER_SIZES), axis=1)

            grad_conv_W = []
            grad_conv_b = []
            grad_x = np.zeros_like(x)

            for idx, k in enumerate(FILTER_SIZES):
                gp = grad_pooled[idx]  # (B, F)
                # Max pool gradient: route to max position
                # We need to know which position had the max during forward
                # Recompute conv_out to find argmax
                W = conv_W[idx]
                b = conv_b[idx]
                conv_out = np.zeros((Xb.shape[0], d - k + 1, N_FILTERS), dtype=np.float32)
                for p in range(d - k + 1):
                    conv_out[:, p, :] = np.einsum('bke,fke->bf', x[:, p:p+k, :], W)
                conv_out += b
                np.maximum(conv_out, 0, out=conv_out)
                argmax_pos = conv_out.argmax(axis=1)  # (B, F)

                # Scatter grad_pooled to conv_out grad at argmax positions
                grad_conv_out = np.zeros_like(conv_out)
                for f in range(N_FILTERS):
                    grad_conv_out[np.arange(Xb.shape[0]), argmax_pos[:, f], f] = gp[:, f]

                # ReLU grad
                grad_conv_out[conv_out == 0] = 0

                # Gradients for W and b
                gW = np.zeros_like(W)
                for p in range(d - k + 1):
                    # grad_conv_out[:, p, :] (B, F) and x[:, p:p+k, :] (B, k, E)
                    # gW[f, :, :] += grad_conv_out[:, p, f][:, None, None] * x[:, p:p+k, :]
                    # Vectorized:
                    gW += np.einsum('bf,bke->fke', grad_conv_out[:, p, :], x[:, p:p+k, :])
                gW += L2 * W
                gb = grad_conv_out.sum(axis=(0, 1))

                grad_conv_W.append(gW)
                grad_conv_b.append(gb)

                # Gradient wrt x
                for p in range(d - k + 1):
                    # grad_conv_out[:, p, :] (B, F) @ W (F, k, E) -> (B, k, E)
                    grad_x[:, p:p+k, :] += np.einsum('bf,fke->bke', grad_conv_out[:, p, :], W)

            # Embedding gradient
            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, Xb.ravel(), grad_x.ravel().reshape(-1, EMB_DIM))
            # No L2 on embedding (optional)

            # Collect all gradients in param order
            grads = [grad_emb]
            for gW, gb in zip(grad_conv_W, grad_conv_b):
                grads.append(gW)
                grads.append(gb)
            grads.append(grad_W_lin)
            grads.append(grad_b_lin)

            # Gradient clipping
            total_norm = math.sqrt(sum(np.sum(g * g) for g in grads))
            if total_norm > CLIP_NORM:
                scale = CLIP_NORM / total_norm
                grads = [g * scale for g in grads]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, EMB_DIM, n_filters, n_filter_sizes, filter_sizes..., C
    # Then: emb[256, EMB_DIM]
    # For each filter size: conv_W[F, k, E], conv_b[F]
    # Then: W_lin[C, linear_in], b_lin[C]
    magic = 0x434E4E43  # 'CNNC'
    linear_in = len(FILTER_SIZES) * N_FILTERS
    header = struct.pack("<iiiiii", magic, d, EMB_DIM, N_FILTERS, len(FILTER_SIZES), C)
    header += struct.pack("<" + "i" * len(FILTER_SIZES), *FILTER_SIZES)

    out = header
    out += emb.astype("<f4").tobytes()
    for W, b in zip(conv_W, conv_b):
        out += W.astype("<f4").tobytes()
        out += b.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Character-level CNN inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index (0-64). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 24 || hd[0] != 0x434E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }

    int d = hd[1];           // 16
    int E = hd[2];           // 16
    int F = hd[3];           // 32
    int n_fs = hd[4];        // 3
    int C = hd[5];           // 65
    int *filter_sizes = (int *)(hd + 6);

    // Validate filter sizes
    if (n_fs != 3 || filter_sizes[0] != 3 || filter_sizes[1] != 4 || filter_sizes[2] != 5) {
        fprintf(stderr, "unexpected filter sizes\n"); return 3;
    }

    // Expected weight size
    long expected = 24 + 4L * n_fs;
    expected += 4L * 256 * E;  // embedding
    for (int i = 0; i < n_fs; i++) {
        int k = filter_sizes[i];
        expected += 4L * F * k * E;  // conv_W
        expected += 4L * F;          // conv_b
    }
    int linear_in = n_fs * F;
    expected += 4L * C * linear_in;  // W_lin
    expected += 4L * C;              // b_lin
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + expected - (4L * 256 * E + 4L * (F * 3 * 4 * E + F * 3) + 4L * C * linear_in + 4L * C));
    // Better: compute offsets from header
    const float *emb = (const float *)(wbuf + 24 + 4 * n_fs);
    const float *conv_W[3];
    const float *conv_b[3];
    const float *p = emb + 256 * E;
    for (int i = 0; i < 3; i++) {
        int k = filter_sizes[i];
        conv_W[i] = p; p += F * k * E;
        conv_b[i] = p; p += F;
    }
    const float *W_lin = p; p += C * linear_in;
    const float *b_lin = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));  // max over positions: d=16, max k=5 -> 12 positions
    float *pooled = malloc(linear_in * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + xi[j] * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }

        // Convolutions + ReLU + Global Max Pool
        int pool_idx = 0;
        for (int fi = 0; fi < 3; fi++) {
            int k = filter_sizes[fi];
            const float *W = conv_W[fi];
            const float *b = conv_b[fi];
            int n_pos = d - k + 1;
            for (int f = 0; f < F; f++) {
                float max_val = -1e30f;
                for (int p = 0; p < n_pos; p++) {
                    float sum = b[f];
                    for (int kk = 0; kk < k; kk++) {
                        const float *xp = x_emb + (p + kk) * E;
                        const float *wf = W + (f * k + kk) * E;
                        for (int e = 0; e < E; e++) sum += xp[e] * wf[e];
                    }
                    if (sum > max_val) max_val = sum;
                }
                if (max_val < 0) max_val = 0;  // ReLU
                pooled[pool_idx++] = max_val;
            }
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *w = W_lin + c * linear_in;
            for (int l = 0; l < linear_in; l++) sum += pooled[l] * w[l];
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