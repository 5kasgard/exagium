```hypothesis
A deep MLP with learned positional embeddings (label-mlp3l) should capture sequential patterns in the 16-byte context better than n-grams or shallow tables. Fixed hidden sizes (512,512) and token+position embeddings (64-d) give ~1.2M params, trained with Adam. If dev accuracy ≤0.50 the architecture lacks capacity for this sequence task.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS, WD = 3e-4, 0.9, 0.999, 1e-8, 1e-4
BATCH, MAX_EPOCHS = 64, 30
E, H1, H2 = 64, 512, 512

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
    class_chars = [c.encode() for c in card["class_chars"]]
    byte_to_idx = np.full(256, -1, dtype=np.int32)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ch[0]] = idx

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    X = byte_to_idx[X_raw].astype(np.int32)
    y = y_raw.astype(np.int64)

    n = X.shape[0]
    tune_start = int(n * 0.8)
    # use tuning split only for potential early-stop; here we train on all data
    rng = np.random.default_rng(SEED)

    # parameters
    tok_emb = (rng.normal(0, 0.02, (C, E))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.02, (d, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d*E)), (d*E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [tok_emb, pos_emb, W1, b1, W2, b2, W3, b3]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        emb = tok_emb[Xb] + pos_emb            # (B, d, E)
        flat = emb.reshape(Xb.shape[0], -1)    # (B, d*E)
        h1 = np.maximum(flat @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, (emb, flat, h1, h2)

    def loss_and_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()
        grad_logits = probs
        grad_logits[np.arange(B), yb] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, cache = forward(Xb)
            loss, glogits = loss_and_grad(logits, yb)

            # backward
            emb, flat, h1, h2 = cache
            gW3 = h2.T @ glogits + WD * W3
            gb3 = glogits.sum(0)
            gh2 = glogits @ W3.T
            gh2[h2 <= 0] = 0
            gW2 = h1.T @ gh2 + WD * W2
            gb2 = gh2.sum(0)
            gh1 = gh2 @ W2.T
            gh1[h1 <= 0] = 0
            gW1 = flat.T @ gh1 + WD * W1
            gb1 = gh1.sum(0)
            gflat = gh1 @ W1.T
            gemb = gflat.reshape(Xb.shape[0], d, E)
            gtok = np.zeros_like(tok_emb)
            gpos = np.zeros_like(pos_emb)
            np.add.at(gtok, Xb, gemb)
            gpos += gemb.sum(0)
            gtok += WD * tok_emb
            gpos += WD * pos_emb

            grads = [gtok, gpos, gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * gr * gr
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # pack weights
    magic = 0x4D4C5033  # 'MLP3'
    header = struct.pack("<5i", magic, d, C, E, H1)  # H2 == H1
    mapping = byte_to_idx.astype(np.int8).tobytes()
    body = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + mapping + body)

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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x4D4C5033) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], H1 = hd[4];
    int H2 = H1;
    int flat = d * E;
    long expected = 20 + 256 + (long)C*E + (long)d*E + (long)flat*H1 + H1 + (long)H1*H2 + H2 + (long)H2*C + C;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected*4); return 3; }

    unsigned char *map = wbuf + 20;
    const float *tok = (const float *)(wbuf + 20 + 256);
    const float *pos = tok + (long)C * E;
    const float *W1 = pos + (long)d * E;
    const float *b1 = W1 + (long)flat * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * flat);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            int idx = map[xi[j]];
            if (idx < 0) idx = 0;
            const float *te = tok + (long)idx * E;
            const float *pe = pos + (long)j * E;
            float *out = emb + (long)j * E;
            for (int e = 0; e < E; e++) out[e] = te[e] + pe[e];
        }
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < flat; v++) sum += emb[v] * W1[(long)v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += h2[u] * W3[(long)u * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```