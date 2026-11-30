```hypothesis
Family: label-convnet (tiny CNN: 3x3 conv, 8 filters, ReLU, global average pool, linear).
Why: The 8×8 digit images have strong 2D spatial structure that linear models ignore; a small CNN exploits this with only ~170 trainable params (vs 640 for linear) and should reach ~97% accuracy.
Failure signal: If dev accuracy ≤ 0.965 or inference cost > 15k Ir/item, it doesn't justify the extra complexity over label-linear or label-mlp16.
```
```python
"""label-convnet: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-pixel z-score -> Conv2D(8 filters, 3x3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(10).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FILTERS = 8
KERNEL = 3
MAGIC = 0x434E4E31  # 'CNN1'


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
    d = card["input"]["bytes"]
    assert d == 64, "expect 64 bytes for optdigits"

    rng = np.random.default_rng(SEED)

    # Per-pixel z-score
    means = X_bytes.mean(axis=0).astype(np.float32)
    stds = X_bytes.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X = (X_bytes.astype(np.float32) - means) / stds          # (N, 64)
    X_img = X.reshape(-1, 8, 8, 1)                          # (N, 8, 8, 1)

    # He init for ReLU
    fan_in_conv = KERNEL * KERNEL * 1
    conv_W = rng.normal(0, math.sqrt(2.0 / fan_in_conv), size=(N_FILTERS, KERNEL, KERNEL, 1)).astype(np.float32)
    conv_b = np.zeros(N_FILTERS, np.float32)
    fan_in_fc = N_FILTERS
    fc_W = rng.normal(0, math.sqrt(2.0 / fan_in_fc), size=(N_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_img.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_img[idx]            # (B, 8, 8, 1)
            yy = y[idx]
            B = x.shape[0]

            # ---- Forward ----
            # Pad to 10x10 for 3x3 conv with pad=1
            x_pad = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant')
            # im2col via sliding_window_view: (B, 8, 8, 3, 3, 1) -> (B, 64, 9)
            cols = np.lib.stride_tricks.sliding_window_view(x_pad, (KERNEL, KERNEL, 1), axis=(1, 2, 3))
            cols = cols.reshape(B, 64, 9)
            # Conv: (B, 64, 9) @ (9, 8) -> (B, 64, 8)
            conv_out = cols @ conv_W.reshape(9, N_FILTERS) + conv_b
            h = np.maximum(conv_out, 0)                        # ReLU
            gap = h.mean(axis=1)                               # (B, 8)
            logits = gap @ fc_W + fc_b                         # (B, C)

            # ---- Loss gradient (softmax CE) ----
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B                            # (B, C)

            # ---- Backprop ----
            grad_fc_W = gap.T @ grad_logits + L2 * fc_W        # (8, C)
            grad_fc_b = grad_logits.sum(axis=0)                # (C)
            grad_gap = grad_logits @ fc_W.T                    # (B, 8)
            grad_h = grad_gap[:, None, :] / 64.0               # (B, 1, 8) -> broadcast to (B, 64, 8)
            grad_conv_out = grad_h * (conv_out > 0)            # (B, 64, 8)
            # grad_conv_W: sum over batch and positions of cols^T @ grad_conv_out
            grad_conv_W = np.einsum('bpk,bpc->kc', cols, grad_conv_out) + L2 * conv_W.reshape(9, N_FILTERS)
            grad_conv_b = grad_conv_out.sum(axis=(0, 1))       # (8)

            grads = [grad_conv_W.reshape(N_FILTERS, KERNEL, KERNEL, 1), grad_conv_b, grad_fc_W, grad_fc_b]

            # ---- Adam update ----
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # Layout: magic, d, H, C | means[d] | stds[d] | conv_W[H][3][3] | conv_b[H] | fc_W[H][C] | fc_b[C]
    conv_W_flat = conv_W.reshape(-1)  # H*3*3
    expected_floats = d * 2 + N_FILTERS * KERNEL * KERNEL + N_FILTERS + N_FILTERS * C + C
    out = struct.pack("<4i", MAGIC, d, N_FILTERS, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += conv_W_flat.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    # Sanity check size
    assert len(out) == 16 + 4 * expected_floats, f"size mismatch {len(out)} vs {16 + 4 * expected_floats}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-convnet inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8). Output: 1 byte class (0-9).
 * Weights format (little-endian):
 *   int32 magic(0x434E4E31), d(64), H(8), C(10)
 *   float means[64], stds[64]
 *   float conv_W[8][3][3], conv_b[8]
 *   float fc_W[8][10], fc_b[10] */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || H != 8 || C != 10) { fprintf(stderr, "bad dims %d %d %d\n", d, H, C); return 3; }
    long expected_floats = d * 2 + H * 3 * 3 + H + H * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, 16 + 4 * expected_floats); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *stds = means + d;
    const float *conv_W = stds + d;                 // [H][3][3]
    const float *conv_b = conv_W + H * 3 * 3;       // [H]
    const float *fc_W = conv_b + H;                 // [H][C]
    const float *fc_b = fc_W + H * C;               // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float in[8][8];
    float padded[10][10];
    float conv_out[8][8][8];   // [h][w][filter]
    float gap[8];
    float scores[10];
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // z-score and reshape to 8x8
        for (int p = 0; p < 64; p++) {
            int r = p >> 3, c = p & 7;
            in[r][c] = (xi[p] - means[p]) / stds[p];
        }

        // Pad with zeros (10x10)
        memset(padded, 0, sizeof(padded));
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                padded[r + 1][c + 1] = in[r][c];

        // Conv 3x3, pad=1, 8 filters -> 8x8x8
        for (int f = 0; f < H; f++) {
            const float *wf = conv_W + f * 9;
            float bf = conv_b[f];
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float acc = bf;
                    // 3x3 kernel
                    acc += padded[r][c]     * wf[0];
                    acc += padded[r][c + 1] * wf[1];
                    acc += padded[r][c + 2] * wf[2];
                    acc += padded[r + 1][c]     * wf[3];
                    acc += padded[r + 1][c + 1] * wf[4];
                    acc += padded[r + 1][c + 2] * wf[5];
                    acc += padded[r + 2][c]     * wf[6];
                    acc += padded[r + 2][c + 1] * wf[7];
                    acc += padded[r + 2][c + 2] * wf[8];
                    conv_out[r][c][f] = acc > 0.0f ? acc : 0.0f;  // ReLU
                }
            }
        }

        // Global average pool over 8x8 -> 8
        for (int f = 0; f < H; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += conv_out[r][c][f];
            gap[f] = sum / 64.0f;
        }

        // FC: 8 -> 10
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < H; f++)
                acc += gap[f] * fc_W[f * C + c];
            scores[c] = acc;
        }

        // Argmax (first max wins)
        best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best])
                best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```