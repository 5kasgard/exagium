```hypothesis
Family: feat-anom (feature-based anomaly detector). The three anomaly types (spike ±8σ, level shift +6σ, frequency change) manifest as distinct patterns in temporal derivatives and spectral properties of the 64-sample sinusoid. Handcrafted features (difference statistics, zero-crossing rates, autocorrelations) capture these patterns in 16 dimensions, enabling a tiny 16-unit ReLU MLP to classify accurately. This avoids the high cost of raw-byte MLPs (label-linear: 0.9695) and approaches feat-mlp (0.9860) at ~5k instructions/item. Failure mode: if features miss subtle frequency-change signatures, accuracy stays ≤0.97.
```
```python
"""feat-anom: feature-based anomaly detector for 64-sample sinusoids.
Extracts 16 temporal/spectral features, standardizes, trains 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic(0x46414554), nfeat=16, nhid=16, nclass=2; float32 feat_mu[16], feat_sd[16], W1[16][16], b1[16], W2[16][2], b2[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NFEAT, NHID, NCLASS = 16, 16, 2
MAGIC = 0x46414554  # "FEAT"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, 16) float32
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # invert quantization: (x+4)/8*255 -> x
    feats = np.zeros((n, NFEAT), np.float32)
    # 0: global mean
    feats[:, 0] = x.mean(axis=1)
    # 1: global std
    feats[:, 1] = x.std(axis=1)
    # first differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 2: max d1
    feats[:, 2] = d1.max(axis=1)
    # 3: min d1
    feats[:, 3] = d1.min(axis=1)
    # 4: max |d1|
    feats[:, 4] = np.abs(d1).max(axis=1)
    # 5: mean |d1|
    feats[:, 5] = np.abs(d1).mean(axis=1)
    # 6: std d1
    feats[:, 6] = d1.std(axis=1)
    # second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    # 7: max d2
    feats[:, 7] = d2.max(axis=1)
    # 8: min d2
    feats[:, 8] = d2.min(axis=1)
    # 9: max |d2|
    feats[:, 9] = np.abs(d2).max(axis=1)
    # 10: mean |d2|
    feats[:, 10] = np.abs(d2).mean(axis=1)
    # 11: zero crossings of signal (frequency proxy)
    zc = ((x[:, 1:] * x[:, :-1]) < 0).sum(axis=1)
    feats[:, 11] = zc.astype(np.float32)
    # 12: zero crossings of d1
    zc1 = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    feats[:, 12] = zc1.astype(np.float32)
    # 13: autocorr lag 1
    xm = x - x.mean(axis=1, keepdims=True)
    num = (xm[:, 1:] * xm[:, :-1]).sum(axis=1)
    den = (xm * xm).sum(axis=1) + 1e-6
    feats[:, 13] = num / den
    # 14: autocorr lag 2
    num2 = (xm[:, 2:] * xm[:, :-2]).sum(axis=1)
    feats[:, 14] = num2 / den
    # 15: high-freq energy ratio (simple: energy in d1 vs signal)
    sig_e = (x * x).sum(axis=1) + 1e-6
    d1_e = (d1 * d1).sum(axis=1)
    feats[:, 15] = d1_e / sig_e
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)

    F = extract_features(X)  # (n, 16)
    n = F.shape[0]
    # standardize features on training data
    fmu = F.mean(axis=0).astype(np.float32)
    fsd = F.std(axis=0).astype(np.float32)
    fsd[fsd == 0] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float32)

    # init MLP: 16 -> 16 (ReLU) -> 2
    W1 = (rng.uniform(-1, 1, (NFEAT, NHID)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b1 = np.zeros(NHID, np.float32)
    W2 = (rng.uniform(-1, 1, (NHID, NCLASS)) * math.sqrt(6.0 / NHID)).astype(np.float32)
    b2 = np.zeros(NCLASS, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, NFEAT, NHID, NCLASS)
    out += fmu.astype("<f4").tobytes()
    out += fsd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* feat-anom infer: ./infer weights.bin in.rec N
 * Computes 16 features from 64-byte window, standardizes, runs 16->16->2 MLP.
 * Output: one byte per record (class 0/1). */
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
    uint32_t k = buf[*pos] | (buf[*pos+1]<<8) | (buf[*pos+2]<<16) | ((uint32_t)buf[*pos+3]<<24);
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t*)wb;
    if (hd[0] != 0x46414554) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = hd[1], nhid = hd[2], nclass = hd[3];
    if (nfeat != 16 || nhid != 16 || nclass != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4*(nfeat + nfeat + nfeat*nhid + nhid + nhid*nclass + nclass);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *fmu = (const float*)(hd + 4);
    const float *fsd = fmu + nfeat;
    const float *W1 = fsd + nfeat;
    const float *b1 = W1 + nfeat*nhid;
    const float *W2 = b1 + nhid;
    const float *b2 = W2 + nhid*nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], z[16], h[16], logits[2];
    unsigned char *rec = malloc(64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // dequantize: (byte+4)/8*255 -> float in [-4,4]
        for (int j = 0; j < 64; j++) rec[j] = xi[j];
        float xs[64];
        for (int j = 0; j < 64; j++) xs[j] = (rec[j] / 255.0f) * 8.0f - 4.0f;

        // feature extraction (match train.py exactly)
        // 0: mean
        float sum = 0.0f; for (int j=0;j<64;j++) sum += xs[j]; feat[0] = sum / 64.0f;
        // 1: std
        float var = 0.0f; for (int j=0;j<64;j++) { float d = xs[j]-feat[0]; var += d*d; } feat[1] = sqrtf(var/64.0f);
        // first differences d1[63]
        float d1[63]; for (int j=0;j<63;j++) d1[j] = xs[j+1] - xs[j];
        // 2: max d1
        feat[2] = d1[0]; for (int j=1;j<63;j++) if (d1[j] > feat[2]) feat[2] = d1[j];
        // 3: min d1
        feat[3] = d1[0]; for (int j=1;j<63;j++) if (d1[j] < feat[3]) feat[3] = d1[j];
        // 4: max |d1|
        feat[4] = fabsf(d1[0]); for (int j=1;j<63;j++) { float a = fabsf(d1[j]); if (a > feat[4]) feat[4] = a; }
        // 5: mean |d1|
        sum = 0.0f; for (int j=0;j<63;j++) sum += fabsf(d1[j]); feat[5] = sum / 63.0f;
        // 6: std d1
        float m1 = 0.0f; for (int j=0;j<63;j++) m1 += d1[j]; m1 /= 63.0f;
        var = 0.0f; for (int j=0;j<63;j++) { float d = d1[j]-m1; var += d*d; } feat[6] = sqrtf(var/63.0f);
        // second differences d2[62]
        float d2[62]; for (int j=0;j<62;j++) d2[j] = d1[j+1] - d1[j];
        // 7: max d2
        feat[7] = d2[0]; for (int j=1;j<62;j++) if (d2[j] > feat[7]) feat[7] = d2[j];
        // 8: min d2
        feat[8] = d2[0]; for (int j=1;j<62;j++) if (d2[j] < feat[8]) feat[8] = d2[j];
        // 9: max |d2|
        feat[9] = fabsf(d2[0]); for (int j=1;j<62;j++) { float a = fabsf(d2[j]); if (a > feat[9]) feat[9] = a; }
        // 10: mean |d2|
        sum = 0.0f; for (int j=0;j<62;j++) sum += fabsf(d2[j]); feat[10] = sum / 62.0f;
        // 11: zero crossings of signal
        int zc = 0; for (int j=0;j<63;j++) if (xs[j]*xs[j+1] < 0) zc++; feat[11] = (float)zc;
        // 12: zero crossings of d1
        int zc1 = 0; for (int j=0;j<62;j++) if (d1[j]*d1[j+1] < 0) zc1++; feat[12] = (float)zc1;
        // 13: autocorr lag 1
        float xm[64]; for (int j=0;j<64;j++) xm[j] = xs[j] - feat[0];
        float num = 0.0f, den = 0.0f; for (int j=0;j<64;j++) den += xm[j]*xm[j];
        for (int j=0;j<63;j++) num += xm[j]*xm[j+1]; feat[13] = den>0 ? num/den : 0.0f;
        // 14: autocorr lag 2
        float num2 = 0.0f; for (int j=0;j<62;j++) num2 += xm[j]*xm[j+2]; feat[14] = den>0 ? num2/den : 0.0f;
        // 15: high-freq energy ratio (d1 energy / signal energy)
        float sig_e = 0.0f, d1_e = 0.0f; for (int j=0;j<64;j++) sig_e += xs[j]*xs[j]; for (int j=0;j<63;j++) d1_e += d1[j]*d1[j]; feat[15] = sig_e>0 ? d1_e/sig_e : 0.0f;

        // standardize
        for (int j=0;j<16;j++) z[j] = (feat[j] - fmu[j]) / fsd[j];

        // MLP forward: 16 -> 16 ReLU -> 2
        for (int u=0; u<nhid; u++) {
            float acc = b1[u];
            for (int j=0; j<nfeat; j++) acc += z[j] * W1[j*nhid + u];
            h[u] = acc > 0 ? acc : 0;
        }
        for (int c=0; c<nclass; c++) {
            float acc = b2[c];
            for (int u=0; u<nhid; u++) acc += h[u] * W2[u*nclass + c];
            logits[c] = acc;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```