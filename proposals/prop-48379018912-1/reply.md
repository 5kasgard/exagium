```hypothesis
Family: label-hne (Hashed N-gram Embedding). A single hidden-layer MLP on top of summed n-gram embeddings (orders 1–4) mapped via a fixed 32-bit FNV-1a hash into a shared table. The hash table and MLP are trained end-to-end with Adam. This should capture sub-word structure better than fixed n-gram interpolation (label-kn) while staying lightweight. Failure: dev accuracy ≤ 0.5157 or inference > 2× label-kn cost.
```
```python
"""label-hne: Hashed N-gram Embedding MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: context 16 bytes -> all n-grams (1..4) -> FNV-1a hash -> shared embedding table (size 65536, dim 16) -> sum -> MLP (16->128->65) ReLU -> softmax.
Exported weights: magic 0x484E454D, d, C, hash_size, D, H, min_n, max_n, embed[hash_size*D], W1[D*H], b1[H], W2[H*C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys, time

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
HASH_SIZE = 65536
D = 16          # embedding dimension
H = 128         # hidden size
MIN_N, MAX_N = 1, 4
LR = 1e-3
BATCH = 256
EPOCHS = 12
L2 = 1e-5
CLIP = 1.0

# FNV-1a 32-bit
FNV_OFFSET = 0x811c9dc5
FNV_PRIME = 0x01000193

def fnv1a_32(buf: bytes) -> int:
    h = FNV_OFFSET
    for b in buf:
        h ^= b
        h = (h * FNV_PRIME) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def ngram_hashes(ctx: bytes, min_n: int, max_n: int, hash_size: int):
    """Return list of hash indices for all n-grams in ctx."""
    L = len(ctx)
    out = []
    for n in range(min_n, max_n + 1):
        for i in range(L - n + 1):
            h = fnv1a_32(ctx[i:i+n]) % hash_size
            out.append(h)
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    train_ctx = records(sys.argv[2])
    train_tgt = records(sys.argv[3])
    n = len(train_ctx)
    assert len(train_tgt) == n and all(len(c) == d for c in train_ctx) and all(len(t) == 1 for t in train_tgt)

    # Precompute hash indices for all training examples
    print("precomputing n-gram hashes...", file=sys.stderr)
    all_hashes = [ngram_hashes(ctx, MIN_N, MAX_N, HASH_SIZE) for ctx in train_ctx]
    max_ngrams = max(len(h) for h in all_hashes)
    # Pad with -1 (will be masked)
    hash_arr = np.full((n, max_ngrams), -1, dtype=np.int32)
    for i, h in enumerate(all_hashes):
        hash_arr[i, :len(h)] = h

    y = np.array([t[0] for t in train_tgt], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Embedding table
    embed = (rng.normal(0, 0.01, (HASH_SIZE, D))).astype(np.float32)
    # MLP
    W1 = (rng.normal(0, math.sqrt(2.0 / D), (D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(hashes_batch):
        # hashes_batch: (B, max_ngrams) int32, -1 for pad
        B = hashes_batch.shape[0]
        # Embedding lookup with masking
        mask = (hashes_batch >= 0)
        idx = np.where(mask, hashes_batch, 0)
        emb = embed[idx]  # (B, max_ngrams, D)
        emb = emb * mask[..., None]
        x = emb.sum(axis=1)  # (B, D)
        # MLP
        h = x @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return logits, h, x

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        loss = -np.log(np.clip(probs[np.arange(B), y_batch] + 1e-12, 1e-12, 1.0)).mean()
        return loss, probs

    start = time.time()
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            if len(idx) == 0:
                continue
            h_batch = hash_arr[idx]
            y_batch = y[idx]
            logits, h, x = forward(h_batch)
            loss, probs = loss_grad(logits, y_batch)
            epoch_loss += loss
            batches += 1

            # Backprop
            B = len(idx)
            # grad logits -> probs already
            g_logits = probs.astype(np.float32)  # (B, C)
            # W2, b2
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(axis=0)
            # hidden
            g_h = g_logits @ W2.T
            g_h = g_h * (h > 0)
            # W1, b1
            g_W1 = x.T @ g_h + L2 * W1
            g_b1 = g_h.sum(axis=0)
            # embeddings
            g_x = g_h @ W1.T  # (B, D)
            # scatter to embed
            g_embed = np.zeros_like(embed)
            for b in range(B):
                mask_b = h_batch[b] >= 0
                idx_b = h_batch[b][mask_b]
                if len(idx_b):
                    np.add.at(g_embed, idx_b, g_x[b])
            g_embed += L2 * embed

            grads = [g_embed, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                # clip
                np.clip(gr, -CLIP, CLIP, out=gr)
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        print(f"epoch {epoch+1}/{EPOCHS} loss={epoch_loss/batches:.4f} time={time.time()-start:.1f}s", file=sys.stderr)
        if time.time() - start > 1100:  # leave margin for writing
            break

    # Write weights
    magic = 0x484E454D  # 'HNEM'
    header = struct.pack("<8i", magic, d, C, HASH_SIZE, D, H, MIN_N, MAX_N)
    out = header
    out += embed.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"weights written: {len(out)} bytes", file=sys.stderr)

if __name__ == "__main__":
    main()
```
```c
/* label-hne inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes context. Output record: 1 byte class index (argmax).
 * Weights format: see train.py. All arrays little-endian float32. */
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

/* FNV-1a 32-bit */
static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 32 || hd[0] != 0x484E454D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], hash_size = hd[3], D = hd[4], H = hd[5], min_n = hd[6], max_n = hd[7];
    if (d != 16 || C != 65 || hash_size != 65536 || D != 16 || H != 128 || min_n != 1 || max_n != 4) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }
    size_t off = 32;
    const float *embed = (const float *)(wb + off); off += (size_t)hash_size * D * 4;
    const float *W1 = (const float *)(wb + off); off += (size_t)D * H * 4;
    const float *b1 = (const float *)(wb + off); off += (size_t)H * 4;
    const float *W2 = (const float *)(wb + off); off += (size_t)H * C * 4;
    const float *b2 = (const float *)(wb + off); off += (size_t)C * 4;
    if (off != (size_t)nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *emb_sum = malloc(sizeof(float) * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ctx = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // zero emb_sum
        for (int j = 0; j < D; j++) emb_sum[j] = 0.0f;

        // all n-grams
        for (int n = min_n; n <= max_n; n++) {
            for (int p = 0; p <= d - n; p++) {
                uint32_t idx = fnv1a_32(ctx + p, n) % (uint32_t)hash_size;
                const float *e = embed + (size_t)idx * D;
                for (int j = 0; j < D; j++) emb_sum[j] += e[j];
            }
        }

        // MLP: h = ReLU(emb_sum @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < D; j++) sum += emb_sum[j] * W1[(size_t)j * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```