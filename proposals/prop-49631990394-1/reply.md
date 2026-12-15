```hypothesis
Family: label-shared-mlp. Uses a shared token embedding (256×E) across all 16 positions plus learned positional embeddings (16×E), concatenated and fed through one ReLU hidden layer (H units) to a 65-class output. Sharing token embeddings across positions forces the model to learn position-invariant character representations, which should generalize better than per-position one-hot tables on small data. The hidden layer captures non-linear interactions. If dev accuracy ≤ 0.5157, the shared embedding hypothesis is too restrictive for this task.
```

```python
import json, math, struct, sys
import numpy as np

E = 32          # token embedding dim
H = 256         # hidden layer size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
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
    # token embedding (shared across positions)
    E_tok = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # positional embedding
    E_pos = (rng.normal(0, 0.01, (d, E))).astype(np.float32)
    # hidden layer
    W1 = (rng.normal(0, math.sqrt(2.0/(d*E)), (d*E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # output layer
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E_tok, E_pos, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            tok_emb = E_tok[xb]                     # (B, d, E)
            pos_emb = E_pos[None, :, :]             # (1, d, E)
            emb = tok_emb + pos_emb                 # (B, d, E)
            flat = emb.reshape(B, d*E)              # (B, d*E)
            h_pre = flat @ W1 + b1                  # (B, H)
            h = np.maximum(h_pre, 0)                # ReLU
            logits = h @ W2 + b2                    # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                               # (B, C)  dL/dlogits

            # gradients
            gW2 = h.T @ probs + L2 * W2             # (H, C)
            gb2 = probs.sum(axis=0)                 # (C,)
            gh = probs @ W2.T                       # (B, H)
            gh[h_pre <= 0] = 0                      # ReLU backprop
            gW1 = flat.T @ gh + L2 * W1             # (d*E, H)
            gb1 = gh.sum(axis=0)                    # (H,)
            gflat = gh @ W1.T                       # (B, d*E)
            gemb = gflat.reshape(B, d, E)           # (B, d, E)

            # token embedding gradients (accumulate per token)
            gE_tok = np.zeros_like(E_tok)
            np.add.at(gE_tok, xb.ravel(), gemb.reshape(-1, E))
            gE_tok += L2 * E_tok

            # positional embedding gradients (sum over batch)
            gE_pos = gemb.sum(axis=0) + L2 * E_pos  # (d, E)

            grads = [gE_tok, gE_pos, gW1, gb1, gW2, gb2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # magic 0x53484D4C ('SHML'), d, E, H, C
    header = struct.pack("<5i", 0x53484D4C, d, E, H, C)
    out = header
    out += E_tok.astype("<f4").tobytes()
    out += E_pos.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x53484D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    long expected = 20L + 4L*(256L*E + d*E + d*E*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E_tok = p; p += 256*E;
    const float *E_pos = p; p += d*E;
    const float *W1 = p; p += (long)d*E*H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H*C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: emb[j] = E_tok[xi[j]] + E_pos[j]
        for (int j = 0; j < d; j++) {
            const float *tok = E_tok + (long)xi[j] * E;
            const float *pos = E_pos + (long)j * E;
            float *dst = emb + (long)j * E;
            for (int e = 0; e < E; e++) dst[e] = tok[e] + pos[e];
        }

        // hidden = ReLU(emb * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d*E; k++) sum += emb[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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