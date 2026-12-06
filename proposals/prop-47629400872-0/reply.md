```hypothesis
Family: label-local (local linear with shared patch encoder). Exploits 2D spatial structure of 8x8 digits via 9 overlapping 4x4 patches with shared weights, ReLU, and a final linear layer. Should beat label-linear (0.9613) by capturing local stroke patterns; ~2x inference cost. Fails if patches don't align with digit structure or K too small.
```
```python
import json, math, struct, sys
import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    side = int(math.isqrt(d))
    assert side * side == d, "Input bytes must be a perfect square for label-local"
    patch = 4
    stride = 2
    assert (side - patch) % stride == 0
    n_patches_side = (side - patch) // stride + 1
    n_patches = n_patches_side * n_patches_side
    patch_size = patch * patch

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    patch_indices = []
    for pr in range(0, side - patch + 1, stride):
        for pc in range(0, side - patch + 1, stride):
            idx = []
            for dr in range(patch):
                for dc in range(patch):
                    r = pr + dr
                    c = pc + dc
                    idx.append(r * side + c)
            patch_indices.append(idx)
    patch_indices = np.array(patch_indices, dtype=np.int32)
    patches = X_norm[:, patch_indices]

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    W_patch = (rng.uniform(-1, 1, (patch_size, K)) * math.sqrt(6.0 / patch_size)).astype(np.float32)
    b_patch = np.zeros(K, np.float32)
    W_final = (rng.uniform(-1, 1, (n_patches * K, C)) * math.sqrt(6.0 / (n_patches * K))).astype(np.float32)
    b_final = np.zeros(C, np.float32)

    params = [W_patch, b_patch, W_final, b_final]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = patches[idx]
            y_batch = y[idx]
            B = len(idx)

            h_patch = x_batch @ W_patch + b_patch
            h_patch_relu = np.maximum(h_patch, 0)
            h_flat = h_patch_relu.reshape(B, -1)
            logits = h_flat @ W_final + b_final

            g = softmax_grad(logits, y_batch)

            grad_W_final = h_flat.T @ g + L2 * W_final
            grad_b_final = g.sum(axis=0)
            grad_h_flat = g @ W_final.T
            grad_h_patch = grad_h_flat.reshape(B, n_patches, K) * (h_patch > 0)

            grad_W_patch = np.zeros_like(W_patch)
            grad_b_patch = np.zeros_like(b_patch)
            for p in range(n_patches):
                grad_W_patch += x_batch[:, p, :].T @ grad_h_patch[:, p, :]
                grad_b_patch += grad_h_patch[:, p, :].sum(axis=0)
            grad_W_patch += L2 * W_patch

            grads = [grad_W_patch, grad_b_patch, grad_W_final, grad_b_final]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    header = struct.pack("<7i", 0x4C4F434C, d, side, patch, stride, K, C)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_patch.astype("<f4").tobytes()
    out += b_patch.astype("<f4").tobytes()
    out += W_final.astype("<f4").tobytes()
    out += b_final.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 28 || hd[0] != 0x4C4F434C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], side = hd[2], patch = hd[3], stride = hd[4], K = hd[5], C = hd[6];
    if (d != side * side || C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights params\n"); return 3; }
    int n_patches_side = (side - patch) / stride + 1;
    int n_patches = n_patches_side * n_patches_side;
    int patch_size = patch * patch;
    long expected = 28L + 4L * (d + d + patch_size * K + K + (long)n_patches * K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 7);
    const float *std = mean + d;
    const float *W_patch = std + d;
    const float *b_patch = W_patch + (long)patch_size * K;
    const float *W_final = b_patch + K;
    const float *b_final = W_final + (long)n_patches * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    int *patch_indices = malloc(n_patches * patch_size * sizeof(int));
    int idx = 0;
    for (int pr = 0; pr <= side - patch; pr += stride) {
        for (int pc = 0; pc <= side - patch; pc += stride) {
            for (int dr = 0; dr < patch; dr++) {
                for (int dc = 0; dc < patch; dc++) {
                    int r = pr + dr;
                    int c = pc + dc;
                    patch_indices[idx++] = r * side + c;
                }
            }
        }
    }

    float *patch_hidden = malloc((long)n_patches * K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < n_patches; p++) {
            for (int u = 0; u < K; u++) {
                float sum = b_patch[u];
                for (int j = 0; j < patch_size; j++) {
                    int pixel_idx = patch_indices[p * patch_size + j];
                    float x_norm = (xi[pixel_idx] - mean[pixel_idx]) / std[pixel_idx];
                    sum += x_norm * W_patch[(long)j * K + u];
                }
                patch_hidden[(long)p * K + u] = sum > 0.0f ? sum : 0.0f;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = b_final[c];
            for (int m = 0; m < n_patches * K; m++) {
                sum += patch_hidden[m] * W_final[(long)m * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(patch_indices);
    free(patch_hidden);
    free(scores);
    return 0;
}
```