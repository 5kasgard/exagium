```hypothesis
Family: label-embedmlp – a feedforward network with per-position byte embeddings (16×256×E) and one ReLU hidden layer (H).  
Why it should win: Character-level LM benefits from distributed representations that generalize across similar byte contexts; embeddings compress the 16×256 one-hot inputs, allowing a larger hidden layer (H=256) within a small parameter budget (~1M). The fixed 16-byte context lets a feedforward net capture n-gram statistics and longer-range interactions, while learned interpolation smooths sparse counts better than Kneser-Ney backoff.  
Failure signal: Dev accuracy ≤ 0.50 (below label-kn’s 0.5157) or training loss not decreasing after 10 epochs.
```

```python
"""label-embedmlp: per-position byte embeddings + one ReLU hidden layer.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x4E454D42, d=16, E, H, C=65; float32 contrib[d][256][H], h_bias[H], W2[H][C], b2[C]."""
import json, math, struct, sys
import numpy as np

SEED = 1
E = 128          # embedding size per position
H = 256          # hidden layer size
LR = 1e-3
L2 = 1e-4
BATCH = 256
EPOCHS = 50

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 1/math.sqrt(E), (d, 256, E))).astype(np.float32)
    W1  = (rng.normal(0, 1/math.sqrt(d*E), (d*E, H))).astype(np.float32)
    b1  = np.zeros(H, np.float32)
    W2  = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    b2  = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # precompute byte indices for each position
    idx = [X[:, j] for j in range(d)]   # list of (n,) uint8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            batch_idx = order[s:s+BATCH]
            B = len(batch_idx)
            # gather embeddings
            Z = np.empty((B, d*E), np.float32)
            for j in range(d):
                Z[:, j*E:(j+1)*E] = emb[j, idx[j][batch_idx]]
            # forward
            A = Z @ W1 + b1
            H_act = np.maximum(A, 0, dtype=np.float32)
            S = H_act @ W2 + b2
            # softmax + cross entropy
            S -= S.max(axis=1, keepdims=True)
            expS = np.exp(S, dtype=np.float32)
            P = expS / expS.sum(axis=1, keepdims=True)
            yy = y[batch_idx]
            batch_loss = -np.log(P[np.arange(B), yy] + 1e-12).mean()
            # L2 reg
            reg = 0.5 * L2 * (np.sum(emb*emb) + np.sum(W1*W1) + np.sum(W2*W2))
            loss = batch_loss + reg
            epoch_loss += loss * B
            # gradients
            dS = P
            dS[np.arange(B), yy] -= 1.0
            dS /= B
            # W2, b2
            gW2 = H_act.T @ dS + L2 * W2
            gb2 = dS.sum(axis=0)
            # H_act
            dH = dS @ W2.T
            # ReLU
            dA = dH * (A > 0)
            # W1, b1
            gW1 = Z.T @ dA + L2 * W1
            gb1 = dA.sum(axis=0)
            # embeddings
            gemb = np.zeros_like(emb)
            dZ = dA @ W1.T
            for j in range(d):
                block = dZ[:, j*E:(j+1)*E]
                bytes_j = idx[j][batch_idx]
                np.add.at(gemb[j], bytes_j, block)
            gemb += L2 * emb
            grads = [gemb, gW1, gb1, gW2, gb2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # print(f"epoch {epoch+1} loss {epoch_loss/n:.4f}")

    # build contrib table: contrib[pos][byte] = emb[pos][byte] @ W1[pos*E:(pos+1)*E]
    contrib = np.empty((d, 256, H), np.float32)
    for j in range(d):
        contrib[j] = emb[j] @ W1[j*E:(j+1)*E]

    # write weights.bin
    magic = 0x4E454D42  # "BEMN"
    hdr = struct.pack("<5i", magic, d, E, H, C)
    out = hdr
    out += contrib.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embedmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x4E454D42, int32 d,E,H,C; float32 contrib[d][256][H], h_bias[H], W2[H][C], b2[C]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E454D42) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 +
        (size_t)d * 256 * H * 4 +
        (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *contrib = (const float *)(hd + 5);
    const float *h_bias  = contrib + (size_t)d * 256 * H;
    const float *W2      = h_bias + H;
    const float *b2      = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(hidden, h_bias, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *c = contrib + ((size_t)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) hidden[h] += c[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;
        memcpy(logits, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (size_t)h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```