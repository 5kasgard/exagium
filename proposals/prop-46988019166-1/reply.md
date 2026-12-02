```hypothesis
Family: label-gru (GRU with learned embeddings, hidden size 64, embedding size 32).
Why: Character-level language modeling benefits from sequential processing; a small GRU captures variable-order dependencies better than fixed-window feedforward or n-gram models while staying tiny. With 24k training sequences the model can learn strong transition patterns without overfitting.
Failure signal: dev accuracy ≤ 0.5157 (Kneser-Ney) or inference > 5000 ns/item.
```

```python
"""label-gru: GRU with embeddings for next-char prediction (16-byte context).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic 0x47525531 ('GRU1'), int32: emb=32, hid=64, cls=65, ctx=16
  float32 emb[65*32]
  float32 Wz[32*64], Uz[64*64], bz[64]
  float32 Wr[32*64], Ur[64*64], br[64]
  float32 Wh[32*64], Uh[64*64], bh[64]
  float32 Wo[64*65], bo[65]
  uint8 map[256]  # byte value -> class index (0-64) or 255
"""
import json, math, struct, sys

import numpy as np

EMB, HID, SEED = 32, 64, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-5, 64, 600000, 50
CLIP = 1.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    ctx = card["input"]["bytes"]          # 16
    cls = card["classes"]                 # 65
    class_chars = card["class_chars"]     # list of 65 single-char strings
    # Build byte->index map (0-64) for the 65 chars; others -> 255
    b2i = np.full(256, 255, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        b2i[ord(ch)] = idx

    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    n = len(X_recs)
    X = np.zeros((n, ctx), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, rec in enumerate(X_recs):
        X[i] = np.frombuffer(rec, dtype=np.uint8)
    for i, rec in enumerate(y_recs):
        y[i] = b2i[rec[0]]

    # Map input bytes to indices 0-64 (same vocabulary)
    X_idx = b2i[X]  # (n, 16) uint8, values 0-64

    rng = np.random.default_rng(SEED)
    # Parameters
    emb = (rng.uniform(-0.1, 0.1, (cls, EMB)) * math.sqrt(3.0)).astype(np.float32)
    def init_w(fan_in, fan_out):
        return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / (fan_in + fan_out))).astype(np.float32)
    def init_b(size):
        return np.zeros(size, np.float32)

    Wz, Uz, bz = init_w(EMB, HID), init_w(HID, HID), init_b(HID)
    Wr, Ur, br = init_w(EMB, HID), init_w(HID, HID), init_b(HID)
    Wh, Uh, bh = init_w(EMB, HID), init_w(HID, HID), init_b(HID)
    Wo, bo = init_w(HID, cls), init_b(cls)

    params = [emb, Wz, Uz, bz, Wr, Ur, br, Wh, Uh, bh, Wo, bo]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sigmoid(x): return 1.0 / (1.0 + np.exp(-x))
    def softmax(x):
        x = x - x.max(axis=1, keepdims=True)
        e = np.exp(x); return e / e.sum(axis=1, keepdims=True)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_idx[idx]          # (B, 16)
            yb = y[idx]              # (B,)
            B = len(idx)

            # Forward
            h = np.zeros((B, HID), np.float32)
            # Store intermediates for BPTT
            hs = [h.copy()]
            zs, rs, hs_pre = [], [], []
            for t in range(ctx):
                e = emb[xb[:, t]]                    # (B, EMB)
                z = sigmoid(e @ Wz + h @ Uz + bz)
                r = sigmoid(e @ Wr + h @ Ur + br)
                h_cand = np.tanh(e @ Wh + (r * h) @ Uh + bh)
                h = (1 - z) * h + z * h_cand
                hs.append(h.copy())
                zs.append(z); rs.append(r); hs_pre.append(h_cand)

            logits = h @ Wo + bo                      # (B, cls)
            probs = softmax(logits)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dWo = hs[-1].T @ dlogits + L2 * Wo
            dbo = dlogits.sum(0)
            dh = dlogits @ Wo.T

            # Gradients for GRU params
            dWz = dUz = dbz = np.zeros_like(Wz), np.zeros_like(Uz), np.zeros_like(bz)
            dWr = dUr = dbr = np.zeros_like(Wr), np.zeros_like(Ur), np.zeros_like(br)
            dWh = dUh = dbh = np.zeros_like(Wh), np.zeros_like(Uh), np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for t in reversed(range(ctx)):
                h_prev = hs[t]
                h_cand = hs_pre[t]
                z = zs[t]; r = rs[t]
                e = emb[xb[:, t]]

                # dh from next step + output
                # h = (1-z)*h_prev + z*h_cand
                dh_cand = dh * z
                dz = dh * (h_cand - h_prev)
                dh_prev = dh * (1 - z)

                # h_cand = tanh(e @ Wh + (r*h_prev) @ Uh + bh)
                dtanh = dh_cand * (1 - h_cand * h_cand)
                dWh += e.T @ dtanh + L2 * Wh
                dUh += (r * h_prev).T @ dtanh + L2 * Uh
                dbh += dtanh.sum(0)
                de = dtanh @ Wh.T
                d_rh = dtanh @ Uh.T

                # r = sigmoid(e @ Wr + h_prev @ Ur + br)
                dr = d_rh * h_prev * r * (1 - r)
                dWr += e.T @ dr + L2 * Wr
                dUr += h_prev.T @ dr + L2 * Ur
                dbr += dr.sum(0)
                de += dr @ Wr.T
                dh_prev += dr @ Ur.T

                # z = sigmoid(e @ Wz + h_prev @ Uz + bz)
                dz_sig = dz * z * (1 - z)
                dWz += e.T @ dz_sig + L2 * Wz
                dUz += h_prev.T @ dz_sig + L2 * Uz
                dbz += dz_sig.sum(0)
                de += dz_sig @ Wz.T
                dh_prev += dz_sig @ Uz.T

                demb[xb[:, t]] += de
                dh = dh_prev

            grads = [demb, dWz, dUz, dbz, dWr, dUr, dbr, dWh, dUh, dbh, dWo, dbo]

            # Adam update
            t_step = epoch * (n // BATCH + 1) + s // BATCH + 1
            for p, g, (m, v) in zip(params, grads, state):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t_step)
                v_hat = v / (1 - 0.999 ** t_step)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x47525531  # 'GRU1'
    out = struct.pack("<5i", magic, EMB, HID, cls, ctx)
    out += emb.astype("<f4").tobytes()
    out += Wz.astype("<f4").tobytes() + Uz.astype("<f4").tobytes() + bz.astype("<f4").tobytes()
    out += Wr.astype("<f4").tobytes() + Ur.astype("<f4").tobytes() + br.astype("<f4").tobytes()
    out += Wh.astype("<f4").tobytes() + Uh.astype("<f4").tobytes() + bh.astype("<f4").tobytes()
    out += Wo.astype("<f4").tobytes() + bo.astype("<f4").tobytes()
    out += b2i.astype("<B").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-gru inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0-64). */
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

static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float tanh_f(float x) { return tanhf(x); }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x47525531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int EMB = hd[1], HID = hd[2], CLS = hd[3], CTX = hd[4];
    if (EMB!=32 || HID!=64 || CLS!=65 || CTX!=16) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t offset = 20;
    float *emb = (float *)(wb + offset); offset += 65*EMB*4;
    float *Wz = (float *)(wb + offset); offset += EMB*HID*4;
    float *Uz = (float *)(wb + offset); offset += HID*HID*4;
    float *bz = (float *)(wb + offset); offset += HID*4;
    float *Wr = (float *)(wb + offset); offset += EMB*HID*4;
    float *Ur = (float *)(wb + offset); offset += HID*HID*4;
    float *br = (float *)(wb + offset); offset += HID*4;
    float *Wh = (float *)(wb + offset); offset += EMB*HID*4;
    float *Uh = (float *)(wb + offset); offset += HID*HID*4;
    float *bh = (float *)(wb + offset); offset += HID*4;
    float *Wo = (float *)(wb + offset); offset += HID*CLS*4;
    float *bo = (float *)(wb + offset); offset += CLS*4;
    unsigned char *b2i = wb + offset; offset += 256;

    if ((long)offset != nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(HID, sizeof(float));
    float *h_new = malloc(HID * sizeof(float));
    float *e = malloc(EMB * sizeof(float));
    float *z = malloc(HID * sizeof(float));
    float *r = malloc(HID * sizeof(float));
    float *h_cand = malloc(HID * sizeof(float));
    float *logits = malloc(CLS * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(h, 0, HID * sizeof(float));
        for (int t = 0; t < 16; t++) {
            int idx = b2i[xi[t]];
            if (idx == 255) idx = 0; // fallback, should not happen
            const float *emb_row = emb + idx * EMB;
            memcpy(e, emb_row, EMB * sizeof(float));

            // z = sigmoid(e*Wz + h*Uz + bz)
            for (int j = 0; j < HID; j++) {
                float sum = bz[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += e[k2] * Wz[k2*HID + j];
                for (int k2 = 0; k2 < HID; k2++) sum += h[k2] * Uz[k2*HID + j];
                z[j] = sigmoid(sum);
            }
            // r = sigmoid(e*Wr + h*Ur + br)
            for (int j = 0; j < HID; j++) {
                float sum = br[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += e[k2] * Wr[k2*HID + j];
                for (int k2 = 0; k2 < HID; k2++) sum += h[k2] * Ur[k2*HID + j];
                r[j] = sigmoid(sum);
            }
            // h_cand = tanh(e*Wh + (r*h)*Uh + bh)
            for (int j = 0; j < HID; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < EMB; k2++) sum += e[k2] * Wh[k2*HID + j];
                for (int k2 = 0; k2 < HID; k2++) sum += r[k2] * h[k2] * Uh[k2*HID + j];
                h_cand[j] = tanh_f(sum);
            }
            // h = (1-z)*h + z*h_cand
            for (int j = 0; j < HID; j++) h[j] = (1.0f - z[j]) * h[j] + z[j] * h_cand[j];
        }

        // logits = h*Wo + bo
        for (int c = 0; c < CLS; c++) {
            float sum = bo[c];
            for (int j = 0; j < HID; j++) sum += h[j] * Wo[j*CLS + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < CLS; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```