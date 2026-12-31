```hypothesis
We propose a tiny 1D CNN (cnn1d) for anomaly detection on 64‑sample windows. The model uses per‑position z‑score normalization, 8 filters of kernel size 5, ReLU, global max‑pooling, and a 2‑class linear head. This captures local temporal patterns (spikes, level shifts, frequency changes) far better than a linear model while staying extremely lightweight (~200 parameters, ~2k multiply‑adds per item). We expect it to beat label‑linear on dev accuracy (target >0.97) at similar or lower CPU cost. If dev accuracy ≤ label‑linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
NUM_FILTERS = 8
KERNEL_SIZE = 5
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 80
SAMPLES = 600000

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
    n, d = X.shape
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, 64)

    # Parameters
    # conv: (F, K)
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # fc: (F, C)
    W_fc = rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded indices for convolution (same padding)
    pad = KERNEL_SIZE // 2
    # We'll implement convolution via im2col for speed
    # For each sample, we need (64, 5) patches. We can precompute the indices.
    # But with small sizes, we can just loop over positions in the forward pass.
    # We'll write a vectorized forward function.

    def forward(Xn_batch):
        # Xn_batch: (B, 64)
        B = Xn_batch.shape[0]
        # Pad
        Xpad = np.pad(Xn_batch, ((0,0),(pad,pad)), mode='constant')  # (B, 64+4)
        # Convolution: for each filter, compute dot product at each position
        # We can do: (B, 64, 5) @ (F, 5)^T -> (B, 64, F)
        # Create patches: (B, 64, 5)
        patches = np.lib.stride_tricks.sliding_window_view(Xpad, KERNEL_SIZE, axis=1)  # (B, 64, 5)
        # patches is a view, but we need to write to it? No, just read.
        # Compute conv: einsum 'bik,fk->bif'
        conv_out = np.einsum('bik,fk->bif', patches, W_conv) + b_conv  # (B, 64, F)
        # ReLU
        relu_out = np.maximum(conv_out, 0)
        # Global max pool over time (axis=1)
        pooled = relu_out.max(axis=1)  # (B, F)
        # Linear
        logits = pooled @ W_fc + b_fc  # (B, C)
        return patches, conv_out, relu_out, pooled, logits

    def loss_and_grad(Xn_batch, y_batch):
        B = Xn_batch.shape[0]
        patches, conv_out, relu_out, pooled, logits = forward(Xn_batch)
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Loss
        log_probs = np.log(probs[np.arange(B), y_batch] + 1e-12)
        loss = -log_probs.mean()
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(W_conv**2) + np.sum(W_fc**2))

        # Gradients
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # fc gradients
        dW_fc = pooled.T @ dlogits + L2 * W_fc
        db_fc = dlogits.sum(axis=0)

        # pooled gradients
        dpooled = dlogits @ W_fc.T  # (B, F)

        # ReLU gradients
        drelu = np.zeros_like(relu_out)
        drelu[np.arange(B)[:,None], np.arange(64)[None,:], :] = dpooled[:, None, :]  # wait, max pool gradient
        # Actually global max pool: only the max position gets gradient
        # Find max positions per batch per filter
        max_pos = relu_out.argmax(axis=1)  # (B, F)
        drelu = np.zeros_like(relu_out)
        for b in range(B):
            for f in range(NUM_FILTERS):
                drelu[b, max_pos[b, f], f] = dpooled[b, f]

        # Conv gradients: drelu * (conv_out > 0)
        dconv = drelu * (conv_out > 0)

        # W_conv gradients: einsum 'bif,bik->fk'
        dW_conv = np.einsum('bif,bik->fk', dconv, patches) + L2 * W_conv
        db_conv = dconv.sum(axis=(0,1))

        return loss, [dW_conv, db_conv, dW_fc, db_fc]

    # Training loop
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = Xn[idx]
            yb = y[idx]
            loss, grads = loss_and_grad(Xb, yb)
            epoch_loss += loss
            batches += 1
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # print(f"Epoch {epoch}: loss {epoch_loss/batches:.4f}")

    # Save weights
    # Format: magic, d, F, K, C, then mean[64], std[64], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    blob = header
    blob += mean.astype("<f4").tobytes()
    blob += std.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_fc.astype("<f4").tobytes()
    blob += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc   = ptr; ptr += F * C;
    const float *b_fc   = ptr; ptr += C;
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(d * sizeof(float));
    float *patches = malloc(d * K * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad and create patches (same padding, K=5, pad=2)
        // We'll compute convolution directly without explicit patch matrix
        // For each filter f, each position t
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float max_val = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2; // pad=2
                    if (idx >= 0 && idx < d) sum += in_norm[idx] * wf[kk];
                }
                // ReLU
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pooled[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_fc[f * C + c];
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