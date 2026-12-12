```hypothesis
Family: char-gru (character-level GRU language model).
Why: GRUs capture sequential dependencies in the 16‑byte context better than fixed‑order n‑grams, and the gating mitigates vanishing gradients. On character‑level Shakespeare, syntactic patterns span variable lengths; a small GRU (embed 32, hidden 64) can generalize across contexts that Kneser‑Neysparsifies.
Failure sign: dev accuracy ≤ 0.5157 (label‑kn) or inference > 50k Ir/item.
```

```python
"""Character-level GRU for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic 0x47525530, vocab, embed, hidden, ctx_len (4 int32)
  uint8 map[256] (byte->class idx, 255=unk)
  float32 emb[vocab*embed]
  float32 Wzx[hidden*embed], Wzh[hidden*hidden], bz[hidden]
  float32 Wrx[hidden*embed], Wrh[hidden*hidden], br[hidden]
  float32 Whx[hidden*embed], Whh[hidden*hidden], bh[hidden]
  float32 Wout[vocab*hidden], bout[vocab]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
EMBED = 32
HIDDEN = 64
LR = 1e-3
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 50
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def dsigmoid(y):
    return y * (1.0 - y)

def dtanh(y):
    return 1.0 - y * y

def xavier(fan_in, fan_out, rng):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-limit, limit, (fan_out, fan_in)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    ctx_len = card["input"]["bytes"]
    classes = card["classes"]
    class_chars = card["class_chars"]
    # mapping byte value -> class index
    byte2cls = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte2cls[ord(ch)] = idx

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, ctx_len)
    y_bytes = np.array([r[0] for r in records(sys.argv[3])], dtype=np.uint8)
    X = byte2cls[X_bytes]
    y = byte2cls[y_bytes]
    # sanity
    assert np.all(X < classes) and np.all(y < classes)

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = xavier(classes, EMBED, rng)
    Wzx = xavier(EMBED, HIDDEN, rng); Wzh = xavier(HIDDEN, HIDDEN, rng); bz = np.zeros(HIDDEN, np.float32)
    Wrx = xavier(EMBED, HIDDEN, rng); Wrh = xavier(HIDDEN, HIDDEN, rng); br = np.zeros(HIDDEN, np.float32)
    Whx = xavier(EMBED, HIDDEN, rng); Whh = xavier(HIDDEN, HIDDEN, rng); bh = np.zeros(HIDDEN, np.float32)
    Wout = xavier(HIDDEN, classes, rng); bout = np.zeros(classes, np.float32)

    params = [emb, Wzx, Wzh, bz, Wrx, Wrh, br, Whx, Whh, bh, Wout, bout]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (B, ctx_len)
            target = y[idx]     # (B,)
            B = x.shape[0]

            # forward
            h = np.zeros((B, HIDDEN), np.float32)
            # store for backprop
            xs = np.zeros((B, ctx_len, EMBED), np.float32)
            hs = np.zeros((B, ctx_len + 1, HIDDEN), np.float32)
            hs[:, 0] = h
            zs, rs, h_tildes = [], [], []
            for step in range(ctx_len):
                x_emb = emb[x[:, step]]          # (B, EMBED)
                xs[:, step] = x_emb
                z = sigmoid(x_emb @ Wzx.T + h @ Wzh.T + bz)
                r = sigmoid(x_emb @ Wrx.T + h @ Wrh.T + br)
                h_tilde = np.tanh(x_emb @ Whx.T + (r * h) @ Whh.T + bh)
                h = (1 - z) * h + z * h_tilde
                hs[:, step + 1] = h
                zs.append(z); rs.append(r); h_tildes.append(h_tilde)
            zs = np.stack(zs, axis=1)      # (B, ctx_len, HIDDEN)
            rs = np.stack(rs, axis=1)
            h_tildes = np.stack(h_tildes, axis=1)

            # output
            logits = h @ Wout.T + bout      # (B, classes)
            # softmax + cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), target] + 1e-12).mean()
            # L2
            l2_loss = L2 * sum((p * p).sum() for p in params)
            loss += l2_loss

            # backward
            dlogits = probs.copy()
            dlogits[np.arange(B), target] -= 1.0
            dlogits /= B

            dWout = dlogits.T @ h + 2 * L2 * Wout
            dbout = dlogits.sum(axis=0) + 2 * L2 * bout
            dh = dlogits @ Wout

            # backprop through time
            dWzx = np.zeros_like(Wzx); dWzh = np.zeros_like(Wzh); dbz = np.zeros_like(bz)
            dWrx = np.zeros_like(Wrx); dWrh = np.zeros_like(Wrh); dbr = np.zeros_like(br)
            dWhx = np.zeros_like(Whx); dWhh = np.zeros_like(Whh); dbh = np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for step in reversed(range(ctx_len)):
                h_prev = hs[:, step]
                h_cur = hs[:, step + 1]
                z = zs[:, step]; r = rs[:, step]; h_tilde = h_tildes[:, step]
                x_emb = xs[:, step]
                x_idx = x[:, step]

                # dh from next step
                # h = (1-z)*h_prev + z*h_tilde
                dh_tilde = dh * z
                dz = dh * (h_tilde - h_prev)
                dh_prev = dh * (1 - z)

                # gates gradients
                dz_pre = dz * dsigmoid(z)
                dr_pre = (dh_tilde * (h_prev * (1 - r * r)? )) # wait, need correct derivative
                # Actually: h_tilde = tanh(Whx x + Whh (r * h_prev) + bh)
                # Let a_h = Whx x + Whh (r * h_prev) + bh
                # dh_tilde = (1 - h_tilde^2) * da_h
                # da_h/dr = Whh * h_prev
                # So dr_pre = dh_tilde * (1 - h_tilde^2) * (Whh @ h_prev) ? But Whh is matrix.
                # We'll compute stepwise.

                # Recompute pre-activations for clarity
                a_z = x_emb @ Wzx.T + h_prev @ Wzh.T + bz
                a_r = x_emb @ Wrx.T + h_prev @ Wrh.T + br
                a_h = x_emb @ Whx.T + (r * h_prev) @ Whh.T + bh

                dz_pre = dz * dsigmoid(z)
                dr_pre = (dh_tilde * dtanh(h_tilde)) @ Whh * h_prev  # (B, HIDDEN) @ (HIDDEN, HIDDEN) -> (B, HIDDEN) then * h_prev? Wait shapes.
                # Let's do proper matrix calculus.
                # dh_tilde = dh * z
                # da_h = dh_tilde * (1 - h_tilde^2)
                # dr = da_h @ Whh * h_prev   (element-wise multiply with h_prev)
                # Actually: a_h = x_emb Whx^T + (r * h_prev) Whh^T + bh
                # d(r * h_prev) = da_h @ Whh   (B, HIDDEN)
                # dr = d(r * h_prev) * h_prev
                # dh_prev_from_h = d(r * h_prev) * r
                da_h = dh_tilde * dtanh(h_tilde)          # (B, HIDDEN)
                d_rh_prev = da_h @ Whh                    # (B, HIDDEN)
                dr = d_rh_prev * h_prev
                dh_prev += d_rh_prev * r

                dr_pre = dr * dsigmoid(r)

                # accumulate parameter gradients
                dWzx += dz_pre.T @ x_emb
                dWzh += dz_pre.T @ h_prev
                dbz += dz_pre.sum(axis=0)

                dWrx += dr_pre.T @ x_emb
                dWrh += dr_pre.T @ h_prev
                dbr += dr_pre.sum(axis=0)

                dWhx += da_h.T @ x_emb
                dWhh += da_h.T @ (r * h_prev)
                dbh += da_h.sum(axis=0)

                # embedding gradient
                demb[x_idx] += dz_pre @ Wzx + dr_pre @ Wrx + da_h @ Whx

                # propagate to previous h
                dh = dh_prev

            # L2 on recurrent weights already added in param gradients? We added L2 only on Wout,bout above.
            # Add L2 to all params now:
            grads = [demb, dWzx, dWzh, dbz, dWrx, dWrh, dbr, dWhx, dWhh, dbh, dWout, dbout]
            for i, p in enumerate(params):
                grads[i] += 2 * L2 * p

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x47525530
    header = struct.pack("<5i", magic, classes, EMBED, HIDDEN, ctx_len)
    mapping_bytes = byte2cls.tobytes()
    # flatten all float32 arrays in order
    arrays = [emb, Wzx, Wzh, bz, Wrx, Wrh, br, Whx, Whh, bh, Wout, bout]
    flat = np.concatenate([a.ravel().astype("<f4") for a in arrays])
    out = header + mapping_bytes + flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* char-gru inference: ./infer weights.bin in.rec N
 * Each input record = 16 bytes; output = 1 byte (class index). */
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

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float tanhf_approx(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x47525530) { fprintf(stderr, "bad weights\n"); return 3; }
    int vocab = hd[1], embed = hd[2], hidden = hd[3], ctx_len = hd[4];
    if (vocab != 65 || embed != 32 || hidden != 64 || ctx_len != 16) {
        fprintf(stderr, "unexpected dims\n"); return 3;
    }
    const unsigned char *map = wbuf + 20;
    const float *p = (const float *)(map + 256);
    long expected = 20 + 256 +
        (long)vocab * embed +
        3L * ((long)hidden * embed + (long)hidden * hidden + hidden) +
        (long)vocab * hidden + vocab;
    if (nw != expected * 4) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected * 4); return 3; }

    const float *emb = p; p += vocab * embed;
    const float *Wzx = p; p += hidden * embed;
    const float *Wzh = p; p += hidden * hidden;
    const float *bz = p; p += hidden;
    const float *Wrx = p; p += hidden * embed;
    const float *Wrh = p; p += hidden * hidden;
    const float *br = p; p += hidden;
    const float *Whx = p; p += hidden * embed;
    const float *Whh = p; p += hidden * hidden;
    const float *bh = p; p += hidden;
    const float *Wout = p; p += vocab * hidden;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(hidden, sizeof(float));
    float *x_emb = malloc(embed * sizeof(float));
    float *z = malloc(hidden * sizeof(float));
    float *r = malloc(hidden * sizeof(float));
    float *h_tilde = malloc(hidden * sizeof(float));
    float *logits = malloc(vocab * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx_len) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx_len); return 3; }
        memset(h, 0, hidden * sizeof(float));
        for (int step = 0; step < ctx_len; step++) {
            int cls = map[xi[step]];
            if (cls >= vocab) cls = 0; // fallback
            const float *e = emb + cls * embed;
            memcpy(x_emb, e, embed * sizeof(float));
            // z = sigmoid(Wzx x + Wzh h + bz)
            for (int j = 0; j < hidden; j++) {
                float sum = bz[j];
                for (int k = 0; k < embed; k++) sum += x_emb[k] * Wzx[j * embed + k];
                for (int k = 0; k < hidden; k++) sum += h[k] * Wzh[j * hidden + k];
                z[j] = sigmoidf(sum);
            }
            // r = sigmoid(Wrx x + Wrh h + br)
            for (int j = 0; j < hidden; j++) {
                float sum = br[j];
                for (int k = 0; k < embed; k++) sum += x_emb[k] * Wrx[j * embed + k];
                for (int k = 0; k < hidden; k++) sum += h[k] * Wrh[j * hidden + k];
                r[j] = sigmoidf(sum);
            }
            // h_tilde = tanh(Whx x + Whh (r * h) + bh)
            for (int j = 0; j < hidden; j++) {
                float sum = bh[j];
                for (int k = 0; k < embed; k++) sum += x_emb[k] * Whx[j * embed + k];
                for (int k = 0; k < hidden; k++) sum += (r[k] * h[k]) * Whh[j * hidden + k];
                h_tilde[j] = tanhf_approx(sum);
            }
            // h = (1 - z) * h + z * h_tilde
            for (int j = 0; j < hidden; j++) {
                h[j] = (1.0f - z[j]) * h[j] + z[j] * h_tilde[j];
            }
        }
        // logits = h Wout^T + bout
        for (int c = 0; c < vocab; c++) {
            float sum = bout[c];
            for (int j = 0; j < hidden; j++) sum += h[j] * Wout[c * hidden + j];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < vocab; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```