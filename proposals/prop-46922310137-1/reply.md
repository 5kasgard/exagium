```hypothesis
Family: label-resmlp (residual MLP with shared byte/position embeddings).
Why: Character-level LM benefits from position-aware embeddings and deeper non-linear processing; residual blocks allow effective gradient flow for a 16-byte context. Shared embeddings reduce parameters vs. per-position tables, improving generalization on 24k training items.
Failure: If dev accuracy ≤ 0.5157 (Kneser-Ney) or inference cost exceeds label-linear by >2×, the family does not meet the goal.
```

```python
"""label-resmlp: residual MLP with shared byte/position embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: byte_emb[256,D] + pos_emb[16,D] summed over 16 positions -> two residual blocks (D->H->D, ReLU) -> output linear D->C.
Exported binary: magic 0x5245534D, int32 D,H,C,num_blocks(2); float32 arrays in order:
byte_emb[256,D], pos_emb[16,D], (W1[D,H], b1[H], W2[H,D], b2[D])*2, W_out[D,C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
D = 128          # embedding / residual dimension
H = 256          # hidden dimension in residual blocks
NUM_BLOCKS = 2
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings
    byte_emb = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / (256 + D))).astype(np.float32)
    pos_emb  = (rng.uniform(-1, 1, (d, D))   * math.sqrt(6.0 / (d + D))).astype(np.float32)
    # Residual blocks
    blocks = []
    for _ in range(NUM_BLOCKS):
        W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / (D + H))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, D)) * math.sqrt(6.0 / (H + D))).astype(np.float32)
        b2 = np.zeros(D, np.float32)
        blocks.append([W1, b1, W2, b2])
    # Output layer
    W_out = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / (D + C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    # Collect all parameters for Adam
    params = [byte_emb, pos_emb]
    for blk in blocks:
        params.extend(blk)
    params.extend([W_out, b_out])
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute combined embedding for each position and byte? Not needed; we'll index per batch.
    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding sum: (B, D)
            emb_sum = np.zeros((B, D), np.float32)
            for p in range(d):
                emb_sum += byte_emb[xb[:, p]] + pos_emb[p]

            # Residual blocks
            h = emb_sum
            block_inputs = []  # store input to each block for backward
            block_pre_relu = []  # store pre-relu activations
            for blk in blocks:
                W1, b1, W2, b2 = blk
                block_inputs.append(h.copy())
                pre = h @ W1 + b1                 # (B, H)
                block_pre_relu.append(pre.copy())
                relu = np.maximum(pre, 0)
                h = h + relu @ W2 + b2            # (B, D)

            # Output
            logits = h @ W_out + b_out            # (B, C)
            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
            # Gradient on logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            grads = [np.zeros_like(p) for p in params]
            param_idx = 0

            # Output layer grads
            grads[-2] = h.T @ grad_logits + L2 * W_out   # W_out
            grads[-1] = grad_logits.sum(axis=0)          # b_out
            grad_h = grad_logits @ W_out.T                # (B, D)

            # Residual blocks backward (reverse order)
            for blk_idx in range(NUM_BLOCKS - 1, -1, -1):
                W1, b1, W2, b2 = blocks[blk_idx]
                h_in = block_inputs[blk_idx]
                pre = block_pre_relu[blk_idx]
                relu = np.maximum(pre, 0)
                # Gradient through h = h_in + relu @ W2 + b2
                grad_relu = grad_h @ W2.T                  # (B, H)
                grads[param_idx + 2] = relu.T @ grad_h + L2 * W2   # W2
                grads[param_idx + 3] = grad_h.sum(axis=0)         # b2
                # Gradient through relu
                grad_pre = grad_relu * (pre > 0)
                grads[param_idx] = h_in.T @ grad_pre + L2 * W1      # W1
                grads[param_idx + 1] = grad_pre.sum(axis=0)         # b1
                # Gradient to h_in
                grad_h = grad_h + grad_pre @ W1.T
                param_idx += 4

            # Embedding grads
            grad_byte_emb = np.zeros_like(byte_emb)
            grad_pos_emb = np.zeros_like(pos_emb)
            # grad_h is gradient wrt emb_sum (B, D)
            for p in range(d):
                # byte_emb gradient: for each batch, add grad_h[b] to byte_emb[xb[b,p]]
                np.add.at(grad_byte_emb, xb[:, p], grad_h)
                grad_pos_emb[p] += grad_h.sum(axis=0)
            grads[0] = grad_byte_emb + L2 * byte_emb
            grads[1] = grad_pos_emb + L2 * pos_emb

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights for export
    # Magic, D, H, C, num_blocks
    header = struct.pack("<5i", 0x5245534D, D, H, C, NUM_BLOCKS)
    out = bytearray(header)
    # Helper to append float32 array in little-endian
    def append_arr(arr):
        out.extend(arr.astype("<f4").tobytes())
    append_arr(byte_emb)
    append_arr(pos_emb)
    for blk in blocks:
        append_arr(blk[0]); append_arr(blk[1]); append_arr(blk[2]); append_arr(blk[3])
    append_arr(W_out)
    append_arr(b_out)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-resmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x5245534D, int32 D,H,C,num_blocks(2),
 *   float32 byte_emb[256][D], pos_emb[16][D],
 *   for each block: W1[D][H], b1[H], W2[H][D], b2[D],
 *   W_out[D][C], b_out[C]. All row-major. */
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
    if (nw < 20 || hd[0] != 0x5245534D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3], num_blocks = hd[4];
    if (num_blocks != 2) { fprintf(stderr, "expected 2 residual blocks\n"); return 3; }
    if (D <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size in floats
    long expected_floats = (long)256 * D + (long)16 * D
                         + 2 * ((long)D * H + H + (long)H * D + D)
                         + (long)D * C + C;
    long expected_bytes = 20 + expected_floats * 4;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *byte_emb = p; p += 256 * D;
    const float *pos_emb  = p; p += 16 * D;
    const float *W1[2], *b1[2], *W2[2], *b2[2];
    for (int i = 0; i < 2; i++) {
        W1[i] = p; p += D * H;
        b1[i] = p; p += H;
        W2[i] = p; p += H * D;
        b2[i] = p; p += D;
    }
    const float *W_out = p; p += D * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * D);
    float *tmp = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Embedding sum
        for (int d = 0; d < D; d++) h[d] = 0.0f;
        for (int p = 0; p < 16; p++) {
            unsigned char b = xi[p];
            const float *be = byte_emb + (long)b * D;
            const float *pe = pos_emb  + (long)p * D;
            for (int d = 0; d < D; d++) h[d] += be[d] + pe[d];
        }

        // Two residual blocks
        for (int blk = 0; blk < 2; blk++) {
            // tmp = relu(h @ W1 + b1)
            for (int j = 0; j < H; j++) {
                float sum = b1[blk][j];
                for (int d = 0; d < D; d++) sum += h[d] * W1[blk][(long)d * H + j];
                tmp[j] = sum > 0.0f ? sum : 0.0f;
            }
            // h = h + tmp @ W2 + b2
            for (int d = 0; d < D; d++) {
                float sum = b2[blk][d];
                for (int j = 0; j < H; j++) sum += tmp[j] * W2[blk][(long)j * D + d];
                h[d] += sum;
            }
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += h[d] * W_out[(long)d * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(h); free(tmp); free(logits);
    return 0;
}
```