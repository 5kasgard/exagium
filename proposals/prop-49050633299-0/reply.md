```hypothesis
The label-patch family divides the 8×8 image into four 4×4 quadrants, learns a local 16→8 linear projection per quadrant (capturing within-patch spatial structure), then classifies from the 32 concatenated features. With ~525 KB weights and ~830 FLOPs/item, it should exceed label-linear's 0.961 accuracy while staying near its inference cost. Failure would be dev accuracy ≤0.961 or Ir/item >8000.
```

```python
import json, math, struct, sys

import numpy as np

PATCH_FEAT = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x50415443  # 'PATC'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def patch_indices():
    """Return list of 4 patches, each a list of 16 pixel indices (row-major 8x8)."""
    patches = []
    for br in (0, 4):
        for bc in (0, 4):
            idx = []
            for dr in range(4):
                for dc in range(4):
                    idx.append((br + dr) * 8 + (bc + dc))
            patches.append(idx)
    return patches

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64
    patches = patch_indices()
    n_patches = len(patches)
    patch_size = len(patches[0])
    F = PATCH_FEAT
    rng = np.random.default_rng(SEED)

    # Parameters
    Wp = (rng.uniform(-1, 1, (n_patches, patch_size, F)) * math.sqrt(6.0 / patch_size)).astype(np.float32)
    bp = np.zeros((n_patches, F), np.float32)
    Wf = (rng.uniform(-1, 1, (n_patches * F, C)) * math.sqrt(6.0 / (n_patches * F))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wp, bp, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            # Forward
            patch_feats = np.zeros((len(idx), n_patches, F), np.float32)
            for p in range(n_patches):
                patch_feats[:, p] = xb[:, patches[p]].astype(np.float32) @ Wp[p] + bp[p]
            h = patch_feats.reshape(len(idx), -1)  # (B, 32)
            logits = h @ Wf + bf
            # Softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = (probs / len(yb)).astype(np.float32)  # (B, C)
            # Backprop
            grad_h = grad_logits @ Wf.T  # (B, 32)
            grad_Wf = h.T @ grad_logits + L2 * Wf
            grad_bf = grad_logits.sum(0)
            grad_Wp = np.zeros_like(Wp)
            grad_bp = np.zeros_like(bp)
            for p in range(n_patches):
                gp = grad_h[:, p*F:(p+1)*F]  # (B, F)
                xp = xb[:, patches[p]].astype(np.float32)  # (B, 16)
                grad_Wp[p] = xp.T @ gp + L2 * Wp[p]
                grad_bp[p] = gp.sum(0)
            grads = [grad_Wp, grad_bp, grad_Wf, grad_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Precompute per-byte lookup tables for each patch: T[p][16][256][F]
    T = np.zeros((n_patches, patch_size, 256, F), np.float32)
    for p in range(n_patches):
        for j in range(patch_size):
            T[p, j] = (np.arange(256, dtype=np.float32)[:, None] * Wp[p, j][None, :]).astype(np.float32)
            # Actually: for each byte value v, contribution is v * Wp[p,j] (since input is 0-16, but we treat as float)
            # Wait, input pixels are 0-16 ordinal. The linear model uses raw pixel values.
            # So T[p,j,v] = v * Wp[p,j]
            T[p, j] = (np.arange(256, dtype=np.float32)[:, None] * Wp[p, j][None, :]).astype(np.float32)

    out = bytearray()
    out += struct.pack("<5I", MAGIC, n_patches, patch_size, F, C)
    out += T.astype("<f4").tobytes()
    out += bp.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x50415443) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_patches = hd[1], patch_size = hd[2], F = hd[3], C = hd[4];
    if (n_patches != 4 || patch_size != 16 || F != 8 || C != 10) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected_floats = (long)n_patches * patch_size * 256 * F + n_patches * F + (long)n_patches * F * C + C;
    if (nw != 20 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *bp = T + (long)n_patches * patch_size * 256 * F;
    const float *Wf = bp + (long)n_patches * F;
    const float *bf = Wf + (long)n_patches * F * C;

    // Patch indices (row-major 8x8): 4 patches of 4x4
    static const int patches[4][16] = {
        {0,1,2,3, 8,9,10,11, 16,17,18,19, 24,25,26,27},
        {4,5,6,7, 12,13,14,15, 20,21,22,23, 28,29,30,31},
        {32,33,34,35, 40,41,42,43, 48,49,50,51, 56,57,58,59},
        {36,37,38,39, 44,45,46,47, 52,53,54,55, 60,61,62,63}
    };

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *patch_feat = malloc(sizeof(float) * n_patches * F);
    float *h = malloc(sizeof(float) * n_patches * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute patch features
        for (int p = 0; p < n_patches; p++) {
            float *feat = patch_feat + p * F;
            for (int f = 0; f < F; f++) feat[f] = bp[p * F + f];
            for (int j = 0; j < patch_size; j++) {
                int pixel_idx = patches[p][j];
                const float *t = T + ((p * patch_size + j) * 256 + xi[pixel_idx]) * F;
                for (int f = 0; f < F; f++) feat[f] += t[f];
            }
        }

        // Final linear layer
        for (int c = 0; c < C; c++) scores[c] = bf[c];
        for (int u = 0; u < n_patches * F; u++) {
            float hu = patch_feat[u];
            for (int c = 0; c < C; c++) scores[c] += hu * Wf[u * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```