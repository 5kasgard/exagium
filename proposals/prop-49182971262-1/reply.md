```hypothesis
Family: label-nnlm (Neural N-gram LM). Uses hashed embeddings of context suffixes (1-5 grams) summed into a small ReLU MLP. Beats KN by learning distributed representations of variable-length contexts with discriminative training, sharing strength across similar n-grams via hash collisions. Fails if 24k examples are insufficient to overcome hash collision noise or if KN's count-based smoothing is irreplacably sample-efficient here.
```

```python
"""label-nnlm: Neural N-gram Language Model with hashed embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: 5 suffix n-grams (len 1..5) -> hashed embeddings (V=8192, D=32) -> sum -> ReLU(64) -> 65-class softmax.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

V, D, H, C = 8192, 32, 64, 65
NGRAM_MAX = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4E4E4C4D  # 'NNLM'
HASH_MUL = 131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def hash_ngram(arr, start, length, V):
    h = length
    for i in range(length):
        h = (h * HASH_MUL + arr[start + i]) & 0xFFFFFFFF
    return h & (V - 1)


def main():
    card = json.load(open(sys.argv[1]))
    class_chars = card["class_chars"]
    byte_to_class = np.full(256, 65, dtype=np.uint8)  # 65 = unknown
    for idx, ch in enumerate(class_chars):
        byte_to_class[ord(ch)] = idx

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Map context bytes to class indices
    X = byte_to_class[X_raw].astype(np.int32)  # (n, 16)

    rng = np.random.default_rng(SEED)

    # Init params
    scale_emb = math.sqrt(6.0 / (V + D))
    emb = (rng.uniform(-1, 1, (V, D)) * scale_emb).astype(np.float32)

    scale1 = math.sqrt(6.0 / (D + H))
    W1 = (rng.uniform(-1, 1, (D, H)) * scale1).astype(np.float32)
    b1 = np.zeros(H, np.float32)

    scale2 = math.sqrt(6.0 / (H + C))
    W2 = (rng.uniform(-1, 1, (H, C)) * scale2).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]      # (b, 16)
            yb = y[idx]      # (b,)
            bsz = len(yb)

            # Forward
            emb_sum = np.zeros((bsz, D), np.float32)
            hashes = np.zeros((bsz, NGRAM_MAX), np.int32)
            for li, L in enumerate(range(1, NGRAM_MAX + 1)):
                start = 16 - L
                for i in range(bsz):
                    h = L
                    for j in range(L):
                        h = (h * HASH_MUL + xb[i, start + j]) & 0xFFFFFFFF
                    h &= (V - 1)
                    hashes[i, li] = h
                    emb_sum[i] += emb[h]

            hidden_pre = emb_sum @ W1 + b1
            hidden = np.maximum(hidden_pre, 0, dtype=np.float32)
            logits = hidden @ W2 + b2

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            dlogits = probs / bsz

            # Backprop
            dW2 = hidden.T @ dlogits
            db2 = dlogits.sum(axis=0)
            dhidden = dlogits @ W2.T
            dhidden[hidden_pre <= 0] = 0.0

            dW1 = emb_sum.T @ dhidden
            db1 = dhidden.sum(axis=0)
            demb_sum = dhidden @ W1.T

            # Distribute demb_sum to embeddings
            demb = np.zeros_like(emb)
            for li in range(NGRAM_MAX):
                h_vals = hashes[:, li]
                np.add.at(demb, h_vals, demb_sum)

            grads = [demb, dW1, db1, dW2, db2]

            # L2 regularization
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    header = struct.pack("<6I", MAGIC, 16, V, D, H, C, NGRAM_MAX)
    mapping_bytes = byte_to_class.tobytes()
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()

    out = header + mapping_bytes + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nnlm inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64). */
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

static inline uint32_t hash_ngram(const uint8_t *ctx, int start, int length, uint32_t V) {
    uint32_t h = length;
    for (int i = 0; i < length; i++) {
        h = h * 131 + ctx[start + i];
    }
    return h & (V - 1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint8_t *wdata = slurp(argv[1], &nw);
    uint32_t *hdr = (uint32_t *)wdata;
    if (nw < 24 || hdr[0] != 0x4E4E4C4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdr[1], V = hdr[2], D = hdr[3], H = hdr[4], C = hdr[5], NGRAM_MAX = hdr[6];
    if (d != 16 || C != 65 || V != 8192 || D != 32 || H != 64 || NGRAM_MAX != 5) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    size_t expected = 24 + 256 + (size_t)V*D*4 + (size_t)D*H*4 + H*4 + (size_t)H*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    uint8_t *p = wdata + 24;
    uint8_t *byte_to_class = p; p += 256;
    float *emb = (float *)p; p += (size_t)V*D*4;
    float *W1 = (float *)p; p += (size_t)D*H*4;
    float *b1 = (float *)p; p += H*4;
    float *W2 = (float *)p; p += (size_t)H*C*4;
    float *b2 = (float *)p;

    uint8_t *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const uint8_t *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        // Map 16 bytes to class indices
        uint8_t ctx[16];
        for (int j = 0; j < 16; j++) ctx[j] = byte_to_class[xi[j]];

        // Sum embeddings for 5 n-grams (suffixes len 1..5)
        memset(emb_sum, 0, D * sizeof(float));
        for (int L = 1; L <= 5; L++) {
            int start = 16 - L;
            uint32_t h = hash_ngram(ctx, start, L, V);
            const float *e = emb + (size_t)h * D;
            for (int d = 0; d < D; d++) emb_sum[d] += e[d];
        }

        // Hidden layer: ReLU(emb_sum @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d = 0; d < D; d++) sum += emb_sum[d] * W1[(size_t)d * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output layer: hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        uint8_t best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```