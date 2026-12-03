```hypothesis
Family: label-embmlp — shared token embeddings + positional embeddings + two-layer MLP.
Why: The 16-byte context is short; tying embeddings across positions drastically cuts parameters vs label-linear (266k → ~25k) while adding non-linearity and parameter sharing, which should capture sequential patterns better than a linear model. The tiny MLP (D=16, H=64) stays fast at inference (~20k MACs/item).
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost ≥ label-gbdt.
```

```python
"""label-embmlp: shared token embeddings + positional embeddings + 2-layer MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x454D424C, d=16, D, H, C=65
  float32 E[256*D], P[d*D], W1[d*D*H], b1[H], W2[H*C], b2[C]"""
import json, math, struct, sys

import numpy as np

D, H = 16, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    E = (rng.uniform(-1, 1, (256, D)) * math.sqrt(6.0 / 256)).astype(np.float32)
    P = (rng.uniform(-1, 1, (d, D)) * math.sqrt(6.0 / d)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, P, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_bytes[idx], y[idx]
            bs = len(yb)

            # forward
            emb = E[Xb] + P                      # (bs, d, D)
            flat = emb.reshape(bs, d * D)        # (bs, d*D)
            Z = flat @ W1 + b1                   # (bs, H)
            H_act = np.maximum(Z, 0)             # ReLU
            S = H_act @ W2 + b2                  # (bs, C)
            S -= S.max(axis=1, keepdims=True)
            expS = np.exp(S, dtype=np.float32)
            P_soft = expS / expS.sum(axis=1, keepdims=True)

            # loss gradient
            dS = P_soft
            dS[np.arange(bs), yb] -= 1.0
            dS /= bs

            # backward
            dW2 = H_act.T @ dS
            db2 = dS.sum(axis=0)

            dH_act = dS @ W2.T
            dZ = dH_act * (Z > 0)

            dW1 = flat.T @ dZ
            db1 = dZ.sum(axis=0)

            dflat = dZ @ W1.T
            demb = dflat.reshape(bs, d, D)

            dE = np.zeros_like(E)
            np.add.at(dE, Xb, demb)
            dP = demb.sum(axis=0)

            grads = [dE, dP, dW1, db1, dW2, db2]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x454D424C  # 'L','B','M','E' little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    arrays = [E, P, W1, b1, W2, b2]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    long expected = 20L + 4L * (256L*D + d*D + d*D*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *P = E + 256L * D;
    const float *W1 = P + d * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings + positional
        for (int j = 0; j < d; j++) {
            const float *e = E + (long)xi[j] * D;
            const float *p = P + (long)j * D;
            float *out = emb + (long)j * D;
            for (int v = 0; v < D; v++) out[v] = e[v] + p[v];
        }

        // first layer + ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int v = 0; v < d * D; v++) sum += emb[v] * W1[(long)v * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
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