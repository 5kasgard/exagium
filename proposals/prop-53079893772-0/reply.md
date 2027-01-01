```hypothesis
Family: label-patchembed (Patch Embedding MLP). Learns 256 hash-bucket embeddings per 3x3 patch position (64 positions) for 8x8 digits, sums them, optional ReLU, then linear to 10 classes. Captures local stroke structure missed by bag-of-pixels models. Hash-based parameter sharing keeps weights ~2MB (H=32) and inference fast (~15k Ir/item). Expect to beat GBT (0.9791) at lower cost; failure if hashing loses too much info or H=32 underfits.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed hash multipliers (generated from seed 12345)
HASH_MULTS = np.array([0x9e3779b9, 0x85ebca6b, 0xc2b2ae35, 0x27d4eb2d, 0x165667b1,
                       0x9e3779b9, 0x85ebca6b, 0xc2b2ae35, 0x27d4eb2d], dtype=np.uint32)

# Hyperparameters (tuned on last 20% of train.in, then fixed)
H = 32
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100
USE_RELU = True

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def hash_patch(patch):
    """patch: (N, 9) uint8 -> (N,) uint8 hash 0-255"""
    return ((patch.astype(np.uint32) * HASH_MULTS).sum(axis=1) & 0xFF).astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64, "Expected 64 bytes (8x8)"

    # Reshape to 8x8 and extract 3x3 patches with zero padding
    X_img = X.reshape(n, 8, 8)
    X_pad = np.pad(X_img, ((0,0), (1,1), (1,1)), mode='constant')
    patches = np.zeros((n, 64, 9), dtype=np.uint8)
    for i in range(8):
        for j in range(8):
            idx = i * 8 + j
            patches[:, idx] = X_pad[:, i:i+3, j:j+3].reshape(n, 9)

    # Compute hashes for all patches: (n, 64)
    hashes = np.zeros((n, 64), dtype=np.uint8)
    for idx in range(64):
        hashes[:, idx] = hash_patch(patches[:, idx])

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    emb = (rng.uniform(-1, 1, (64, 256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_fc = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [emb, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            hsh = hashes[idx]
            yy = y[idx]

            # Forward: accumulate embeddings
            acc = np.zeros((len(yy), H), dtype=np.float32)
            for pos in range(64):
                acc += emb[pos, hsh[:, pos]]

            if USE_RELU:
                acc = np.maximum(acc, 0)

            logits = acc @ W_fc + b_fc

            # Softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)

            # Gradients
            grad_W_fc = acc.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            grad_acc = grad_logits @ W_fc.T
            if USE_RELU:
                grad_acc = grad_acc * (acc > 0)

            grad_emb = np.zeros_like(emb)
            for pos in range(64):
                np.add.at(grad_emb[pos], hsh[:, pos], grad_acc)
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_fc, grad_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, H, C; emb[64,256,H]; W_fc[H,C]; b_fc[C]; USE_RELU
    out = struct.pack("<4i", 0x50415443, 64, H, C)
    out += emb.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    out += struct.pack("<?", USE_RELU)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdbool.h>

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

static const uint32_t HASH_MULTS[9] = {
    0x9e3779b9, 0x85ebca6b, 0xc2b2ae35, 0x27d4eb2d, 0x165667b1,
    0x9e3779b9, 0x85ebca6b, 0xc2b2ae35, 0x27d4eb2d
};

static uint8_t hash_patch(const uint8_t patch[9]) {
    uint32_t h = 0;
    for (int i = 0; i < 9; i++) h += (uint32_t)patch[i] * HASH_MULTS[i];
    return h & 0xFF;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x50415443) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 64 || C != 10 || H < 1 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    unsigned char *wbytes = (unsigned char *)hd;
    bool use_relu = wbytes[nw - 1];

    long expected = 16 + 64L * 256 * H * 4 + (long)H * C * 4 + C * 4 + 1;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_fc = emb + 64L * 256 * H;
    const float *b_fc = W_fc + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    uint8_t patch[9];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int h = 0; h < H; h++) acc[h] = 0.0f;

        for (int py = 0; py < 8; py++) {
            for (int px = 0; px < 8; px++) {
                int pos_idx = py * 8 + px;
                int p = 0;
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        int y = py + dy, x = px + dx;
                        patch[p++] = (y >= 0 && y < 8 && x >= 0 && x < 8) ? xi[y * 8 + x] : 0;
                    }
                }
                uint8_t hsh = hash_patch(patch);
                const float *e = emb + ((long)pos_idx * 256 + hsh) * H;
                for (int h = 0; h < H; h++) acc[h] += e[h];
            }
        }

        if (use_relu) for (int h = 0; h < H; h++) if (acc[h] < 0) acc[h] = 0.0f;

        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int h = 0; h < H; h++) sum += acc[h] * W_fc[(long)h * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```