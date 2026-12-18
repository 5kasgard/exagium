```hypothesis
The anomaly windows contain localized temporal patterns (spikes, level shifts, frequency changes) that a linear per-sample model cannot capture efficiently. A tiny 1D CNN with 8 filters of kernel size 5, global max pooling, and a linear head learns these local features with ~600 parameters. It should surpass label-linear accuracy on dev while adding only ~2k FLOPs per window, keeping inference well under the cost budget.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen after tuning on last 20% of train.in)
SEED = 1
KERNEL_SIZE = 5
NUM_FILTERS = 8
NUM_CLASSES = 2
INPUT_LEN = 64
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 50
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8
MAGIC = 0x434E4E31  # "CNN1"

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
    N, D = X_bytes.shape
    assert D == INPUT_LEN

    rng = np.random.default_rng(SEED)

    # Per-position standardization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    # Model parameters
    # conv_W: (NUM_FILTERS, KERNEL_SIZE)
    # conv_b: (NUM_FILTERS,)
    # fc_W:   (NUM_CLASSES, NUM_FILTERS)
    # fc_b:   (NUM_CLASSES,)
    fan_in = KERNEL_SIZE
    conv_W = rng.normal(0, math.sqrt(2.0 / fan_in), size=(NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, dtype=np.float32)
    fan_in_fc = NUM_FILTERS
    fc_W = rng.normal(0, math.sqrt(2.0 / fan_in_fc), size=(NUM_CLASSES, NUM_FILTERS)).astype(np.float32)
    fc_b = np.zeros(NUM_CLASSES, dtype=np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(x_batch):
        # x_batch: (B, D)
        B = x_batch.shape[0]
        # Conv1D valid: output length L = D - KERNEL_SIZE + 1
        L = D - KERNEL_SIZE + 1
        conv_out = np.zeros((B, L, NUM_FILTERS), dtype=np.float32)
        for f in range(NUM_FILTERS):
            for i in range(L):
                conv_out[:, i, f] = np.dot(x_batch[:, i:i+KERNEL_SIZE], conv_W[f]) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time
        pooled = conv_out.max(axis=1)  # (B, NUM_FILTERS)
        # Linear
        logits = pooled @ fc_W.T + fc_b  # (B, NUM_CLASSES)
        return logits, pooled, conv_out

    def loss_and_grad(logits, y_batch, pooled):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Linear gradients
        dfc_W = dlogits.T @ pooled + L2 * fc_W
        dfc_b = dlogits.sum(axis=0)
        # Pooled gradients
        dpooled = dlogits @ fc_W  # (B, NUM_FILTERS)
        # Backprop through max pooling
        # conv_out shape (B, L, NUM_FILTERS), we need gradient wrt conv_out
        dconv_out = np.zeros_like(conv_out)
        # For each batch and filter, find max positions
        max_pos = conv_out.argmax(axis=1)  # (B, NUM_FILTERS)
        for b in range(B):
            for f in range(NUM_FILTERS):
                dconv_out[b, max_pos[b, f], f] = dpooled[b, f]
        # ReLU gradient
        dconv_out[conv_out <= 0] = 0.0
        # Conv gradients
        dconv_W = np.zeros_like(conv_W)
        dconv_b = np.zeros_like(conv_b)
        for f in range(NUM_FILTERS):
            for i in range(L):
                dconv_W[f] += (x_batch[:, i:i+KERNEL_SIZE].T @ dconv_out[:, i, f]).astype(np.float32)
            dconv_b[f] = dconv_out[:, :, f].sum()
        dconv_W += L2 * conv_W
        return loss, [dconv_W, dconv_b, dfc_W, dfc_b]

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            logits, pooled, conv_out = forward_batch(x_batch)
            loss, grads = loss_and_grad(logits, y_batch, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * gr
                v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * (gr * gr)
                m_hat = m[i] / (1 - ADAM_BETA1 ** t)
                v_hat = v[i] / (1 - ADAM_BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    # Final evaluation on training set (optional)
    logits, _, _ = forward_batch(X_norm)
    preds = logits.argmax(axis=1)
    acc = (preds == y).mean()
    print(f"Train accuracy: {acc:.4f}", file=sys.stderr)

    # Save weights
    # Layout: magic (int32), D, KERNEL_SIZE, NUM_FILTERS, NUM_CLASSES (5 int32)
    # then mean[D], std[D], conv_W[NUM_FILTERS*KERNEL_SIZE], conv_b[NUM_FILTERS],
    # fc_W[NUM_CLASSES*NUM_FILTERS], fc_b[NUM_CLASSES] all float32
    header = struct.pack("<5i", MAGIC, D, KERNEL_SIZE, NUM_FILTERS, NUM_CLASSES)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_W.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (D != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    long expected = 20L + 4L * (2L * D + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + D;
    const float *conv_W = std + D;
    const float *conv_b = conv_W + (long)F * K;
    const float *fc_W = conv_b + F;
    const float *fc_b = fc_W + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(sizeof(float) * D);
    float *conv_out = malloc(sizeof(float) * (D - K + 1) * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // Normalize
        for (int j = 0; j < D; j++) {
            float s = std[j];
            in_norm[j] = (xi[j] - mean[j]) / (s != 0.0f ? s : 1.0f);
        }

        // Conv1D valid + ReLU
        int L = D - K + 1;
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                const float *w = conv_W + f * K;
                for (int kk = 0; kk < K; kk++) {
                    sum += in_norm[p + kk] * w[kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_val) max_val = val;
            }
            pooled[f] = max_val;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * fc_W[c * F + f];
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