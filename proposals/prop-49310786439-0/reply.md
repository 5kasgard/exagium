```hypothesis
Family: label-tinycnn. A tiny CNN (8 3x3 filters, ReLU, 2x2 max-pool, 128→10 dense) exploits 2D spatial structure in 8x8 digits. Weight sharing gives far fewer parameters than label-mlp16 while capturing local patterns; expect >0.97 dev accuracy at ~5k Ir/item (below label-linear's 5k). Failure: if accuracy ≤0.965 or Ir/item ≥6000.
```

```python
"""label-tinycnn: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Architecture: 64×1 → conv 8×3×3 pad=1 → ReLU → 2×2 max-pool → flatten 128 → dense 10.
Exported weights: magic 0x434E4E54, d=64, H=8, C=10; float32 arrays in order:
  conv_w[H,3,3], conv_b[H], dense_w[128,C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
VAL_FRACTION = 0.2  # last 20% for tuning (per card)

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
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64

    # Normalize to [0,1] (pixel counts 0..16)
    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, 8, 8, 1)
    n = X.shape[0]

    # Split: last 20% for validation (tuning), rest for training
    val_size = int(n * VAL_FRACTION)
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)
    H = 8  # conv filters
    # He init for conv
    conv_w = rng.normal(0, math.sqrt(2.0 / 9), (H, 3, 3, 1)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # Dense: 128 -> 10
    dense_w = rng.normal(0, math.sqrt(2.0 / 128), (128, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x, train=True):
        # x: (N,8,8,1)
        N = x.shape[0]
        # Conv + ReLU
        # Pad 1 on H,W
        x_pad = np.pad(x, ((0,0),(1,1),(1,1),(0,0)), mode='constant')
        # im2col: (N,8,8,9) -> (N*64,9)
        patches = np.lib.stride_tricks.sliding_window_view(x_pad, (3,3,1), axis=(1,2,3))
        patches = patches.reshape(N, 8, 8, 9)  # (N,8,8,9)
        # conv_w: (H,9)
        conv_out = patches @ conv_w.reshape(H, 9).T + conv_b  # (N,8,8,H)
        conv_out = np.maximum(conv_out, 0)  # ReLU
        # Max pool 2x2
        pool_out = conv_out.reshape(N, 4, 2, 4, 2, H).max(axis=(2,4))  # (N,4,4,H)
        flat = pool_out.reshape(N, 4*4*H)  # (N,128)
        # Dense
        logits = flat @ dense_w + dense_b
        return logits, flat, conv_out, x_pad

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32)

    def backward(grad_logits, flat, conv_out, x_pad):
        # grad_logits: (N,C)
        N = grad_logits.shape[0]
        # Dense grads
        grad_dense_w = flat.T @ grad_logits
        grad_dense_b = grad_logits.sum(axis=0)
        grad_flat = grad_logits @ dense_w.T  # (N,128)
        # Pool grad
        grad_pool = grad_flat.reshape(N, 4, 4, H)
        # Max pool backward: route gradient to max positions
        # We need the indices of max in conv_out (N,8,8,H) -> (N,4,4,H)
        # Recompute max indices (could cache in forward)
        conv_out_reshaped = conv_out.reshape(N, 4, 2, 4, 2, H)
        max_mask = (conv_out_reshaped == conv_out_reshaped.max(axis=(2,4), keepdims=True))
        # Broadcast grad_pool to (N,4,2,4,2,H)
        grad_pool_expanded = np.repeat(np.repeat(grad_pool[:,:,np.newaxis,:,np.newaxis,:], 2, axis=2), 2, axis=4)
        grad_conv_out = grad_pool_expanded * max_mask
        grad_conv_out = grad_conv_out.reshape(N, 8, 8, H)
        # ReLU backward
        grad_conv_out[conv_out <= 0] = 0
        # Conv backward
        # grad_conv_out: (N,8,8,H) -> (N*64, H)
        grad_conv_out_flat = grad_conv_out.reshape(N*64, H)
        # patches: (N*64, 9)
        patches_flat = patches.reshape(N*64, 9)
        grad_conv_w = patches_flat.T @ grad_conv_out_flat  # (9, H)
        grad_conv_w = grad_conv_w.T.reshape(H, 3, 3, 1)
        grad_conv_b = grad_conv_out.sum(axis=(0,1,2))
        # Input grad (not needed)
        return [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

    # Simple validation accuracy function
    def val_acc():
        logits, _, _, _ = forward(X_val, train=False)
        preds = logits.argmax(axis=1)
        return (preds == y_val).mean()

    best_val = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, flat, conv_out, x_pad = forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, flat, conv_out, x_pad)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation
        acc = val_acc()
        if acc > best_val:
            best_val = acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params (or just use best_params)
    if best_params is not None:
        params = best_params

    # Export weights
    conv_w, conv_b, dense_w, dense_b = params
    magic = 0x434E4E54  # 'TNNC'
    header = struct.pack("<4i", magic, d, H, C)
    # Flatten in order: conv_w (H,3,3,1) -> (H,3,3), conv_b (H), dense_w (128,C), dense_b (C)
    body = (conv_w.reshape(H, 9).astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() +
            dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights format: magic 0x434E4E54, d=64, H=8, C=10; float32 arrays:
 *   conv_w[H,3,3], conv_b[H], dense_w[128,C], dense_b[C]. */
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
    if (nw < 16 || hd[0] != 0x434E4E54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (H * 9 + H + 128 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *conv_w = p; p += H * 9;
    const float *conv_b = p; p += H;
    const float *dense_w = p; p += 128 * C;
    const float *dense_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float conv_out[8][8][8];   // after ReLU
    float pool_out[4][4][8];   // after maxpool
    float flat[128];
    float logits[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [0,1] and pad to 10x10 (pad=1)
        float in_pad[10][10] = {{0}};
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in_pad[r+1][c+1] = xi[r*8 + c] / 16.0f;

        // Conv + ReLU: 8 filters, 3x3, stride 1
        for (int f = 0; f < H; f++) {
            const float *w = conv_w + f * 9;
            float b = conv_b[f];
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = b;
                    for (int dr = 0; dr < 3; dr++)
                        for (int dc = 0; dc < 3; dc++)
                            sum += in_pad[r+dr][c+dc] * w[dr*3 + dc];
                    conv_out[r][c][f] = sum > 0 ? sum : 0;
                }
            }
        }

        // Max pool 2x2
        for (int f = 0; f < H; f++)
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++) {
                    float m = conv_out[2*r][2*c][f];
                    float v = conv_out[2*r+1][2*c][f]; if (v > m) m = v;
                    v = conv_out[2*r][2*c+1][f]; if (v > m) m = v;
                    v = conv_out[2*r+1][2*c+1][f]; if (v > m) m = v;
                    pool_out[r][c][f] = m;
                }

        // Flatten
        for (int f = 0; f < H; f++)
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    flat[(r*4 + c)*H + f] = pool_out[r][c][f];

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int j = 0; j < 128; j++)
                sum += flat[j] * dense_w[j*C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```