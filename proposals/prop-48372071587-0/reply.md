```hypothesis
Family: label-patch (linear on quantized 2x2 patches). Captures local spatial structure of 8x8 digits via 49 overlapping 2x2 patches, each pixel quantized to 4 levels (256 patterns per patch). A linear classifier on these patch features should outperform pixel-wise linear (label-linear) by modeling stroke correlations, with similar inference cost (49 patches vs 64 pixels). If dev accuracy does not exceed 0.9613 (label-linear), the patch features are insufficient.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    patch_h, patch_w = 2, 2
    img_h, img_w = 8, 8
    num_patches_h = img_h - patch_h + 1
    num_patches_w = img_w - patch_w + 1
    num_patches = num_patches_h * num_patches_w
    levels = 4

    patch_indices = np.zeros((n, num_patches), dtype=np.int32)
    for i in range(n):
        img = X[i].reshape(img_h, img_w)
        idx = 0
        for ph in range(num_patches_h):
            for pw in range(num_patches_w):
                patch = img[ph:ph+patch_h, pw:pw+patch_w]
                q = (patch >> 2).clip(0, 3)
                index = (q[0,0] << 6) | (q[0,1] << 4) | (q[1,0] << 2) | q[1,1]
                patch_indices[i, idx] = index
                idx += 1

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (num_patches, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    m_W = np.zeros_like(W)
    v_W = np.zeros_like(W)
    m_b = np.zeros_like(b)
    v_b = np.zeros_like(b)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_size = len(idx)
            indices = patch_indices[idx]
            yy = y[idx]

            logits = np.broadcast_to(b, (batch_size, C)).copy()
            for p in range(num_patches):
                logits += W[p, indices[:, p], :]

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(batch_size), yy] -= 1.0
            grad_logits = (probs / batch_size).astype(np.float32)

            grad_b = grad_logits.sum(axis=0)
            grad_W = np.zeros_like(W)
            for p in range(num_patches):
                np.add.at(grad_W[p], indices[:, p], grad_logits)

            grad_W += L2 * W

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_hat_W = m_W / (1 - beta1 ** t)
            v_hat_W = v_W / (1 - beta2 ** t)
            W -= LR * m_hat_W / (np.sqrt(v_hat_W) + eps)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_hat_b = m_b / (1 - beta1 ** t)
            v_hat_b = v_b / (1 - beta2 ** t)
            b -= LR * m_hat_b / (np.sqrt(v_hat_b) + eps)

    magic = 0x50415443
    header = struct.pack("<5i", magic, num_patches, 4, levels, C)
    W_flat = W.astype("<f4").tobytes()
    b_flat = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + W_flat + b_flat)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 20 || hd[0] != 0x50415443) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_patches = hd[1];
    int patch_pixels = hd[2];
    int levels = hd[3];
    int C = hd[4];
    if (C < 1 || C > 256 || num_patches != 49 || patch_pixels != 4 || levels != 4) {
        fprintf(stderr, "bad weights config\n"); return 3;
    }
    long expected_floats = (long)num_patches * 256 * C + C;
    if (nw != 20 + 4L * expected_floats) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 5);
    const float *b = W + (long)num_patches * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int c = 0; c < C; c++) acc[c] = b[c];

        int patch_idx = 0;
        for (int ph = 0; ph < 7; ph++) {
            for (int pw = 0; pw < 7; pw++) {
                int q0 = xi[ph*8 + pw] >> 2; if (q0 > 3) q0 = 3;
                int q1 = xi[ph*8 + pw + 1] >> 2; if (q1 > 3) q1 = 3;
                int q2 = xi[(ph+1)*8 + pw] >> 2; if (q2 > 3) q2 = 3;
                int q3 = xi[(ph+1)*8 + pw + 1] >> 2; if (q3 > 3) q3 = 3;
                int index = (q0 << 6) | (q1 << 4) | (q2 << 2) | q3;

                const float *w = W + ((long)patch_idx * 256 + index) * C;
                for (int c = 0; c < C; c++) acc[c] += w[c];
                patch_idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```