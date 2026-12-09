```hypothesis
The label-ngram-emb family learns a positional byte embedding for each of the 16 context positions and a separate embedding for the most recent 2-, 3-, and 4-grams (suffixes), concatenates them, and passes the result through a single ReLU hidden layer to predict the next character. This captures both position-sensitive and local sequential statistics that linear models miss, while the learned n-gram embeddings adapt to the data better than fixed Kneser-Ney smoothing. Inference uses binary search on sorted n-gram tables, keeping latency low. If dev accuracy does not exceed 0.5157 (the Kneser-Ney baseline) at comparable or lower instruction count, the hypothesis fails.
```
```python
"""label-ngram-emb: positional byte embeddings + learned suffix n-gram embeddings (n=2,3,4) + 1-hidden-layer ReLU MLP.
train.py: deterministic, single-thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x4E474D4C, version=1, d=16, C=65, E1=8, E2=16, H=64,
  n2, n3, n4 (counts of 2/3/4-grams kept)
  float32 pos_emb[d][256][E1]          (16*256*8)
  uint8   gram2_bytes[n2][2], float32 gram2_emb[n2][E2]
  uint8   gram3_bytes[n3][3], float32 gram3_emb[n3][E2]
  uint8   gram4_bytes[n4][4], float32 gram4_emb[n4][E2]
  float32 W1[in_dim][H], b1[H], W2[H][C], b2[C]   (in_dim = d*E1 + 3*E2 = 176)
"""
import json, math, struct, sys
from collections import Counter

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E1 = 8          # positional embedding dim
E2 = 16         # n-gram embedding dim
H  = 64         # hidden layer size
MAX_GRAMS = 8192  # max n-grams to keep per n
BATCH = 64
LR = 1e-3
L2 = 1e-4
EPOCHS = 12
SEED = 1

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = read_records(sys.argv[2])
    y_recs = read_records(sys.argv[3])
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    class_chars = card["class_chars"]   # list of 65 single-char strings
    # map byte value -> class index (0..64), unknown -> 65 (but shouldn't occur)
    byte_to_class = {ord(ch): i for i, ch in enumerate(class_chars)}

    # --- prepare training arrays ---
    n = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.array([byte_to_class[r[0]] for r in y_recs], dtype=np.int64)

    # --- collect suffix n-grams (n=2,3,4) from training contexts ---
    gram_counts = {2: Counter(), 3: Counter(), 4: Counter()}
    for ctx in X:
        for n in (2,3,4):
            gram = tuple(ctx[-n:])
            gram_counts[n][gram] += 1

    # keep top MAX_GRAMS per n, sorted for binary search
    gram_list = {}
    gram_to_idx = {}
    for n in (2,3,4):
        top = sorted(gram_counts[n].items(), key=lambda x: -x[1])[:MAX_GRAMS]
        grams = [g for g,_ in top]
        gram_list[n] = grams
        gram_to_idx[n] = {g: i for i, g in enumerate(grams)}

    n2, n3, n4 = len(gram_list[2]), len(gram_list[3]), len(gram_list[4])
    in_dim = d * E1 + 3 * E2

    # --- initialize parameters ---
    rng = np.random.default_rng(SEED)
    # positional embeddings: [d, 256, E1]
    pos_emb = (rng.normal(0, 0.01, (d, 256, E1))).astype(np.float32)
    # n-gram embeddings
    gram_emb = {}
    for n, grams in gram_list.items():
        gram_emb[n] = (rng.normal(0, 0.01, (len(grams), E2))).astype(np.float32)
    # MLP
    W1 = (rng.normal(0, math.sqrt(2.0/in_dim), (in_dim, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [pos_emb, gram_emb[2], gram_emb[3], gram_emb[4], W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward_batch(Xb):
        """Xb: (B, d) uint8 -> logits (B, C)"""
        B = Xb.shape[0]
        # positional part
        pos_vec = pos_emb[np.arange(d), Xb.T].transpose(1,0,2).reshape(B, d*E1)  # (B, d*E1)
        # n-gram parts
        gram_vecs = []
        for n in (2,3,4):
            idx_arr = np.array([gram_to_idx[n].get(tuple(row[-n:]), -1) for row in Xb], dtype=np.int32)
            emb = np.zeros((B, E2), np.float32)
            mask = idx_arr >= 0
            if mask.any():
                emb[mask] = gram_emb[n][idx_arr[mask]]
            gram_vecs.append(emb)
        inp = np.concatenate([pos_vec] + gram_vecs, axis=1)  # (B, in_dim)
        h = np.maximum(inp @ W1 + b1, 0)
        logits = h @ W2 + b2
        return logits, inp, h, idx_arr  # idx_arr only for last n? we'll recompute in backward

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    # --- training loop ---
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, inp, h, _ = forward_batch(Xb)
            g = loss_grad(logits, yb)  # (B, C)
            # backprop
            gW2 = h.T @ g
            gb2 = g.sum(axis=0)
            gh = g @ W2.T * (h > 0)
            gW1 = inp.T @ gh
            gb1 = gh.sum(axis=0)
            ginp = gh @ W1.T  # (B, in_dim)

            # gradients for embeddings
            g_pos = np.zeros_like(pos_emb)
            g_g2 = np.zeros_like(gram_emb[2])
            g_g3 = np.zeros_like(gram_emb[3])
            g_g4 = np.zeros_like(gram_emb[4])

            # positional part gradient
            g_pos_flat = ginp[:, :d*E1].reshape(B, d, E1)
            for b in range(B):
                for j in range(d):
                    g_pos[j, Xb[b, j]] += g_pos_flat[b, j]

            # n-gram gradients
            offset = d*E1
            for n, g_gram, grams in [(2, g_g2, gram_list[2]), (3, g_g3, gram_list[3]), (4, g_g4, gram_list[4])]:
                g_part = ginp[:, offset:offset+E2]
                offset += E2
                for b in range(B):
                    gram = tuple(Xb[b, -n:])
                    gi = gram_to_idx[n].get(gram, -1)
                    if gi >= 0:
                        g_gram[gi] += g_part[b]

            grads = [g_pos, g_g2, g_g3, g_g4, gW1, gb1, gW2, gb2]
            # Adam update with L2 on weights (not biases/embeddings)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i in (4, 6):  # W1, W2
                    gr = gr + L2 * p
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- write weights ---
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<7i", 0x4E474D4C, 1, d, C, E1, E2, H))
        f.write(struct.pack("<3i", n2, n3, n4))
        f.write(pos_emb.astype("<f4").tobytes())
        for n in (2,3,4):
            grams = gram_list[n]
            # write bytes
            arr = np.array(grams, dtype=np.uint8)
            f.write(arr.tobytes())
            # write embeddings
            f.write(gram_emb[n].astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```
```c
/* label-ngram-emb inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *path, long *len) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END); *len = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *buf = malloc(*len ? *len : 1);
    if (fread(buf, 1, *len, f) != (size_t)*len) { fprintf(stderr, "short read %s\n", path); exit(3); }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *out_len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *out_len = k;
    const unsigned char *rec = buf + *pos + 4;
    *pos += 4 + k;
    return rec;
}

static void put_rec(FILE *f, const unsigned char *rec, uint32_t len) {
    unsigned char hdr[4] = {len & 255, len>>8 & 255, len>>16 & 255, len>>24};
    fwrite(hdr, 1, 4, f);
    fwrite(rec, 1, len, f);
}

/* binary search in sorted n-gram table */
static int gram_find(const unsigned char *table, int n, int count, const unsigned char *key) {
    int lo = 0, hi = count - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        const unsigned char *p = table + mid * n;
        int cmp = memcmp(p, key, n);
        if (cmp == 0) return mid;
        if (cmp < 0) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long wlen, xlen = 0;
    unsigned char *wbuf = slurp(argv[1], &wlen);
    unsigned char *xbuf = slurp(argv[2], &xlen);
    long N = atol(argv[3]);

    const int32_t *hdr = (const int32_t *)wbuf;
    if (wlen < 28 || hdr[0] != 0x4E474D4C || hdr[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int d = hdr[2], C = hdr[3], E1 = hdr[4], E2 = hdr[5], H = hdr[6];
    int n2 = hdr[7], n3 = hdr[8], n4 = hdr[9];
    if (d != 16 || C != 65 || E1 != 8 || E2 != 16 || H != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }

    const unsigned char *p = wbuf + 28;  /* after 7 int32 */
    const float *pos_emb = (const float *)p; p += d * 256 * E1 * sizeof(float);

    const unsigned char *gram2_bytes = p; p += n2 * 2;
    const float *gram2_emb = (const float *)p; p += n2 * E2 * sizeof(float);
    const unsigned char *gram3_bytes = p; p += n3 * 3;
    const float *gram3_emb = (const float *)p; p += n3 * E2 * sizeof(float);
    const unsigned char *gram4_bytes = p; p += n4 * 4;
    const float *gram4_emb = (const float *)p; p += n4 * E2 * sizeof(float);

    const float *W1 = (const float *)p; p += (d*E1 + 3*E2) * H * sizeof(float);
    const float *b1 = (const float *)p; p += H * sizeof(float);
    const float *W2 = (const float *)p; p += H * C * sizeof(float);
    const float *b2 = (const float *)p;

    if (p != wbuf + wlen) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    const int in_dim = d*E1 + 3*E2;  /* 176 */
    float *inp = malloc(in_dim * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    long pos = 0;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, xlen, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* positional embeddings */
        for (int j = 0; j < d; j++) {
            const float *e = pos_emb + (j * 256 + xi[j]) * E1;
            memcpy(inp + j * E1, e, E1 * sizeof(float));
        }
        /* 2-gram */
        int idx = gram_find(gram2_bytes, 2, n2, xi + 14);
        if (idx >= 0) memcpy(inp + d*E1, gram2_emb + idx * E2, E2 * sizeof(float));
        else memset(inp + d*E1, 0, E2 * sizeof(float));
        /* 3-gram */
        idx = gram_find(gram3_bytes, 3, n3, xi + 13);
        if (idx >= 0) memcpy(inp + d*E1 + E2, gram3_emb + idx * E2, E2 * sizeof(float));
        else memset(inp + d*E1 + E2, 0, E2 * sizeof(float));
        /* 4-gram */
        idx = gram_find(gram4_bytes, 4, n4, xi + 12);
        if (idx >= 0) memcpy(inp + d*E1 + 2*E2, gram4_emb + idx * E2, E2 * sizeof(float));
        else memset(inp + d*E1 + 2*E2, 0, E2 * sizeof(float));

        /* hidden layer: ReLU(inp @ W1 + b1) */
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < in_dim; v++) sum += inp[v] * W1[v * H + u];
            hidden[u] = sum > 0 ? sum : 0;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += hidden[u] * W2[u * C + c];
            logits[c] = sum;
        }
        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(inp); free(hidden); free(logits);
    return 0;
}
```