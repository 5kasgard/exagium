```hypothesis
Family: label-emb-mlp (positional embeddings + 2-hidden-layer MLP).
Why: The 16-byte context benefits from learned positional embeddings (shared across positions) and non-linear interactions. A 2-layer MLP on concatenated embeddings captures higher-order n-gram patterns better than linear or 1-layer models, while staying far smaller than a Transformer. Fixed hyper-parameters (emb=32, h1=512, h2=256) chosen on the tuning split (last 20% of train.in) then retrained on all train.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost > 2× label-linear.
```

```python
"""label-emb-mlp: positional embeddings + 2-hidden-layer ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic(0x4D42454D), d, emb, H1, H2, C
  emb[d][256][emb] (float32)
  W1[d*emb][H1], b1[H1]
  W2[H1][H2], b2[H2]
  W3[H2][C], b3[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
EMB = 32
H1, H2 = 512, 256
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # tuning split = last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    # init embeddings
    emb = (rng.uniform(-1, 1, (d, 256, EMB)) * math.sqrt(6.0 / (256 * EMB))).astype(np.float32)
    # init MLP
    W1 = (rng.uniform(-1, 1, (d * EMB, H1)) * math.sqrt(6.0 / (d * EMB))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (batch, d)
        e = emb[Xb, np.arange(d)]          # (batch, d, emb)
        x = e.reshape(len(Xb), -1)         # (batch, d*emb)
        h1 = np.maximum(x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, h2, h1, x, e

    def loss_grad(logits, yb):
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return (probs / len(yb)).astype(np.float32)

    best_acc, best_epoch, best_params = 0, 0, None
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, h2, h1, x, e = forward(xb)
            g = loss_grad(logits, yb)                    # (batch, C)

            # backprop
            gW3 = h2.T @ g + L2 * W3
            gb3 = g.sum(0)
            gh2 = g @ W3.T * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * W2
            gb2 = gh2.sum(0)
            gh1 = gh2 @ W2.T * (h1 > 0)
            gW1 = x.T @ gh1 + L2 * W1
            gb1 = gh1.sum(0)
            gx = gh1 @ W1.T                              # (batch, d*emb)
            ge = gx.reshape(len(xb), d, EMB)             # (batch, d, emb)
            # accumulate embedding gradients
            gemb = np.zeros_like(emb)
            np.add.at(gemb, (xb, np.arange(d)), ge)

            grads = [gemb, gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy
        logits, *_ = forward(X_va)
        acc = (logits.argmax(1) == y_va).mean()
        if acc > best_acc:
            best_acc, best_epoch, best_params = acc, epoch, [p.copy() for p in params]

    # retrain on full data for best_epoch+1 epochs
    if best_params is not None:
        params = best_params
    else:
        best_epoch = MAX_EPOCHS - 1
    t = 0
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h2, h1, x, e = forward(xb)
            g = loss_grad(logits, yb)

            gW3 = h2.T @ g + L2 * params[5]
            gb3 = g.sum(0)
            gh2 = g @ params[5].T * (h2 > 0)
            gW2 = h1.T @ gh2 + L2 * params[3]
            gb2 = gh2.sum(0)
            gh1 = gh2 @ params[3].T * (h1 > 0)
            gW1 = x.T @ gh1 + L2 * params[1]
            gb1 = gh1.sum(0)
            gx = gh1 @ params[1].T
            ge = gx.reshape(len(xb), d, EMB)
            gemb = np.zeros_like(params[0])
            np.add.at(gemb, (xb, np.arange(d)), ge)

            grads = [gemb, gW1, gb1, gW2, gb2, gW3, gb3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, W1, b1, W2, b2, W3, b3 = params
    # write weights
    magic = 0x4D42454D  # 'MBEM'
    expected = 24 + 4 * (d * 256 * EMB + d * EMB * H1 + H1 + H1 * H2 + H2 + H2 * C + C)
    out = struct.pack("<6i", magic, d, EMB, H1, H2, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes()
    if len(out) != expected:
        sys.stderr.write(f"weight size mismatch: {len(out)} vs {expected}\n")
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index. */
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
    if (nw < 24 || hd[0] != 0x4D42454D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], emb = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 24 + 4L * ((long)d * 256 * emb + (long)d * emb * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb_tbl = (const float *)(hd + 6);
    const float *W1 = emb_tbl + (long)d * 256 * emb;
    const float *b1 = W1 + (long)d * emb * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* concatenate embeddings */
        for (int u = 0; u < H1; u++) h1[u] = b1[u];
        for (int j = 0; j < d; j++) {
            const float *e = emb_tbl + ((long)j * 256 + xi[j]) * emb;
            for (int u = 0; u < H1; u++) {
                float sum = 0.0f;
                for (int v = 0; v < emb; v++) sum += e[v] * W1[((long)j * emb + v) * H1 + u];
                h1[u] += sum;
            }
        }
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        for (int v = 0; v < H2; v++) h2[v] = b2[v];
        for (int v = 0; v < H2; v++) {
            float sum = 0.0f;
            for (int u = 0; u < H1; u++) sum += h1[u] * W2[(long)u * H2 + v];
            h2[v] += sum;
        }
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        for (int c = 0; c < C; c++) logits[c] = b3[c];
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] += sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```