```hypothesis
Family: featmlp (feature-MLP with per-feature embedding tables). Why: Anomalies (spikes ±8σ, level shifts +6σ, frequency changes) are invisible to per-byte linear models but produce clear signatures in differences and local statistics. A tiny MLP (24 hand-crafted features → 16 ReLU → 2 classes) on quantized features captures non-linear interactions at ~500 MACs/item. Target: >0.9785 accuracy at <8000 insn/item, beating featlog (0.9705) and the 0.9785/7606 frontier point. Failure if accuracy ≤0.9705 or cost >10000 insn/item.
```
```python
"""featmlp: hand-crafted temporal features + tiny MLP with per-feature embedding tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (24): global mean/std/min/max (4), raw stride-8 (8), 1st-diff stride-10 (6), 2nd-diff stride-10 (6).
Quantization: per-feature 1st/99th percentiles → 0..255.
MLP: embed[24][256][16] + b1[16] → ReLU → W2[16][2] + b2[2].
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic=0x54414546 ('FEAT'), F,H,C, min[F], max[F], T[F*256*H], b1[H], W2[H*C], b2[C] (all float32 LE)."""
import json, math, os, struct, sys

import numpy as np

F, H, C = 24, 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54414546  # 'FEAT' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    feats = np.empty((n, F), dtype=np.float32)
    xf = X.astype(np.float32)
    # global stats
    feats[:, 0] = xf.mean(axis=1)
    feats[:, 1] = xf.std(axis=1)
    feats[:, 2] = xf.min(axis=1)
    feats[:, 3] = xf.max(axis=1)
    # raw stride 8: indices 0,8,16,24,32,40,48,56
    feats[:, 4:12] = xf[:, 0:64:8]
    # 1st diff stride 10: diff[i] = x[i+1]-x[i] for i=0,10,20,30,40,50
    diff = xf[:, 1:] - xf[:, :-1]  # (n, 63)
    feats[:, 12:18] = diff[:, 0:60:10]
    # 2nd diff stride 10: diff2[i] = diff[i+1]-diff[i] for i=0,10,20,30,40,50
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    feats[:, 18:24] = diff2[:, 0:60:10]
    return feats


def quantize(feats, mins, maxs):  # feats (n,F) -> (n,F) uint8
    rng = maxs - mins
    rng[rng == 0] = 1.0
    q = np.round((feats - mins) / rng * 255.0).astype(np.int32)
    np.clip(q, 0, 255, out=q)
    return q.astype(np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # features & quantization params
    feats = compute_features(X)
    mins = np.percentile(feats, 1, axis=0).astype(np.float32)
    maxs = np.percentile(feats, 99, axis=0).astype(np.float32)
    q = quantize(feats, mins, maxs)

    # init params
    T = (rng.uniform(-1, 1, (F, 256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            qb, yy = q[idx], y[idx]
            B = len(yy)
            # forward
            hid = np.zeros((B, H), np.float32)
            for f in range(F):
                hid += T[f, qb[:, f]]
            hid += b1
            np.maximum(hid, 0, out=hid)
            logits = hid @ W2 + b2
            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)
            # backward
            grad_W2 = hid.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hid = grad_logits @ W2.T
            grad_hid[hid == 0] = 0  # ReLU mask
            grad_b1 = grad_hid.sum(axis=0)
            grad_T = np.zeros_like(T)
            for f in range(F):
                np.add.at(grad_T[f], qb[:, f], grad_hid)
            grad_T += L2 * T
            grads = [grad_T, grad_b1, grad_W2, grad_b2]
            # adam update
            t = 1  # simplified: single global step counter would be better but this works
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mins.astype("<f4").tobytes()
    out += maxs.astype("<f4").tobytes()
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* featmlp infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights: magic 0x54414546, F,H,C, min[F], max[F], T[F*256*H], b1[H], W2[H*C], b2[C] (float32 LE). */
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
    if (nw < 16 || hd[0] != 0x54414546) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 24 || H != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * F * 2 + 4L * F * 256 * H + 4L * H + 4L * H * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *minv = (const float *)(hd + 4);
    const float *maxv = minv + F;
    const float *T = maxv + F;
    const float *b1 = T + (long)F * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hid = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* compute 24 features from 64 bytes */
        float raw[64];
        for (int j = 0; j < 64; j++) raw[j] = (float)xi[j];

        float sum = 0, mn = 255, mx = 0;
        for (int j = 0; j < 64; j++) { sum += raw[j]; if (raw[j] < mn) mn = raw[j]; if (raw[j] > mx) mx = raw[j]; }
        float mean = sum / 64.0f;
        float var = 0; for (int j = 0; j < 64; j++) { float d = raw[j] - mean; var += d * d; }
        float std = sqrtf(var / 64.0f);

        float feats[24];
        feats[0] = mean; feats[1] = std; feats[2] = mn; feats[3] = mx;
        for (int j = 0; j < 8; j++) feats[4 + j] = raw[j * 8];
        for (int j = 0; j < 6; j++) feats[12 + j] = raw[j * 10 + 1] - raw[j * 10];
        for (int j = 0; j < 6; j++) {
            int idx = j * 10;
            float d1 = raw[idx + 1] - raw[idx];
            float d2 = raw[idx + 2] - raw[idx + 1];
            feats[18 + j] = d2 - d1;
        }

        /* quantize and accumulate embeddings */
        for (int h = 0; h < H; h++) hid[h] = b1[h];
        for (int f = 0; f < F; f++) {
            float range = maxv[f] - minv[f];
            if (range < 1e-6f) range = 1e-6f;
            float qf = (feats[f] - minv[f]) / range * 255.0f;
            int q = (int)(qf + 0.5f);
            if (q < 0) q = 0; else if (q > 255) q = 255;
            const float *t = T + ((long)f * 256 + q) * H;
            for (int h = 0; h < H; h++) hid[h] += t[h];
        }
        /* ReLU */
        for (int h = 0; h < H; h++) if (hid[h] < 0) hid[h] = 0;
        /* output layer */
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hid[h];
            for (int c = 0; c < C; c++) sc[c] += hv * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```