```hypothesis
Anomaly types (spike ±8σ, level shift +6σ, frequency change) create strong signatures in temporal features: spikes → large diffs, level shifts → half-window mean/std gaps, frequency changes → zero-crossing/autocorrelation shifts. A logistic regression on 15 handcrafted time-series features (diffs, half-window stats, ZCR, autocorr) captures these more efficiently than per-byte linear models. Expect >0.988 dev accuracy at <10k insn/item. Failure: <0.98 accuracy indicates features miss key signatures.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 200
N_FEAT = 15
MAGIC = 0x414E4F44  # "DONA"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (n, 64) uint8
    n = x.shape[0]
    f = np.zeros((n, N_FEAT), np.float32)
    xf = x.astype(np.float32)
    mean = xf.mean(axis=1, keepdims=True)
    centered = xf - mean
    # 0: mean
    f[:, 0] = mean[:, 0]
    # 1: std
    f[:, 1] = np.sqrt((centered**2).mean(axis=1) + 1e-8)
    # first diff
    d1 = xf[:, 1:] - xf[:, :-1]  # (n, 63)
    ad1 = np.abs(d1)
    # 2: max abs diff1
    f[:, 2] = ad1.max(axis=1)
    # 3: mean abs diff1
    f[:, 3] = ad1.mean(axis=1)
    # second diff
    d2 = xf[:, 2:] - 2*xf[:, 1:-1] + xf[:, :-2]  # (n, 62)
    ad2 = np.abs(d2)
    # 4: max abs diff2
    f[:, 4] = ad2.max(axis=1)
    # 5: mean abs diff2
    f[:, 5] = ad2.mean(axis=1)
    # half-window stats
    h1, h2 = xf[:, :32], xf[:, 32:]
    m1, m2 = h1.mean(axis=1), h2.mean(axis=1)
    s1 = np.sqrt(((h1 - m1[:, None])**2).mean(axis=1) + 1e-8)
    s2 = np.sqrt(((h2 - m2[:, None])**2).mean(axis=1) + 1e-8)
    # 6: half mean diff
    f[:, 6] = m1 - m2
    # 7: half std diff
    f[:, 7] = s1 - s2
    # zero crossing rate around mean
    zc = ((centered[:, :-1] * centered[:, 1:]) < 0).sum(axis=1).astype(np.float32)
    # 8: full ZCR
    f[:, 8] = zc / 63.0
    # 9: first half ZCR
    zc1 = ((centered[:, :31] * centered[:, 1:32]) < 0).sum(axis=1).astype(np.float32)
    f[:, 9] = zc1 / 31.0
    # 10: second half ZCR
    zc2 = ((centered[:, 32:63] * centered[:, 33:]) < 0).sum(axis=1).astype(np.float32)
    f[:, 10] = zc2 / 31.0
    # 11: ZCR diff
    f[:, 11] = f[:, 9] - f[:, 10]
    # autocorrelations
    var = (centered**2).sum(axis=1) + 1e-8
    # 12: lag 1
    f[:, 12] = (centered[:, :-1] * centered[:, 1:]).sum(axis=1) / var
    # 13: lag 2
    f[:, 13] = (centered[:, :-2] * centered[:, 2:]).sum(axis=1) / var
    # 14: lag 4
    f[:, 14] = (centered[:, :-4] * centered[:, 4:]).sum(axis=1) / var
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = n - n // 5
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]
    F_tr = compute_features(X_tr)
    F_va = compute_features(X_va)
    # standardize on train
    mu = F_tr.mean(axis=0)
    sd = F_tr.std(axis=0) + 1e-8
    F_tr = (F_tr - mu) / sd
    F_va = (F_va - mu) / sd
    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, N_FEAT).astype(np.float32)
    b = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    best_w, best_b, best_acc = w.copy(), b, 0.0
    t = 0
    for epoch in range(EPOCHS):
        idx = rng.permutation(len(y_tr))
        for s in range(0, len(y_tr), BATCH):
            batch = idx[s:s+BATCH]
            z = F_tr[batch] @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            grad = p - y_tr[batch]
            gw = (F_tr[batch].T @ grad) / len(batch) + L2 * w
            gb = grad.mean()
            t += 1
            m_w = 0.9*m_w + 0.1*gw; v_w = 0.999*v_w + 0.001*gw*gw
            m_b = 0.9*m_b + 0.1*gb; v_b = 0.999*v_b + 0.001*gb*gb
            w -= LR * (m_w / (1 - 0.9**t)) / (np.sqrt(v_w / (1 - 0.999**t)) + 1e-8)
            b -= LR * (m_b / (1 - 0.9**t)) / (np.sqrt(v_b / (1 - 0.999**t)) + 1e-8)
        # validate
        zv = F_va @ w + b
        pv = 1.0 / (1.0 + np.exp(-zv))
        acc = ((pv > 0.5) == y_va).mean()
        if acc > best_acc:
            best_acc, best_w, best_b = acc, w.copy(), b
    # retrain on all data for same number of effective epochs
    F_all = compute_features(X)
    F_all = (F_all - mu) / sd
    w, b = best_w.copy(), best_b
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    for epoch in range(EPOCHS):
        idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch = idx[s:s+BATCH]
            z = F_all[batch] @ w + b
            p = 1.0 / (1.0 + np.exp(-z))
            grad = p - y[batch]
            gw = (F_all[batch].T @ grad) / len(batch) + L2 * w
            gb = grad.mean()
            t += 1
            m_w = 0.9*m_w + 0.1*gw; v_w = 0.999*v_w + 0.001*gw*gw
            m_b = 0.9*m_b + 0.1*gb; v_b = 0.999*v_b + 0.001*gb*gb
            w -= LR * (m_w / (1 - 0.9**t)) / (np.sqrt(v_w / (1 - 0.999**t)) + 1e-8)
            b -= LR * (m_b / (1 - 0.9**t)) / (np.sqrt(v_b / (1 - 0.999**t)) + 1e-8)
    # save: magic, n_feat, mu[15], sd[15], w[15], b
    out = struct.pack("<2i", MAGIC, N_FEAT)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 4 + 4 + 15*4 + 15*4 + 15*4 + 4) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }
    uint32_t *hd = (uint32_t*)wb;
    if (hd[0] != 0x414E4F44 || hd[1] != 15) { fprintf(stderr, "bad weights magic/count\n"); return 3; }
    float *mu = (float*)(hd + 2);
    float *sd = mu + 15;
    float *w  = sd + 15;
    float  b  = *(float*)(w + 15);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];
        // mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        // centered
        float c[64];
        for (int j = 0; j < 64; j++) c[j] = xf[j] - mean;
        // std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) var += c[j]*c[j];
        float std = sqrtf(var / 64.0f + 1e-8f);
        // diffs
        float d1[63], d2[62];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        for (int j = 0; j < 62; j++) d2[j] = xf[j+2] - 2.0f*xf[j+1] + xf[j];
        // feat[0]: mean
        feat[0] = mean;
        // feat[1]: std
        feat[1] = std;
        // feat[2]: max abs d1
        float m2 = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(d1[j]); if (a > m2) m2 = a; }
        feat[2] = m2;
        // feat[3]: mean abs d1
        float s3 = 0.0f;
        for (int j = 0; j < 63; j++) s3 += fabsf(d1[j]);
        feat[3] = s3 / 63.0f;
        // feat[4]: max abs d2
        float m4 = 0.0f;
        for (int j = 0; j < 62; j++) { float a = fabsf(d2[j]); if (a > m4) m4 = a; }
        feat[4] = m4;
        // feat[5]: mean abs d2
        float s5 = 0.0f;
        for (int j = 0; j < 62; j++) s5 += fabsf(d2[j]);
        feat[5] = s5 / 62.0f;
        // half stats
        float m1h = 0.0f, m2h = 0.0f;
        for (int j = 0; j < 32; j++) m1h += xf[j];
        for (int j = 32; j < 64; j++) m2h += xf[j];
        m1h /= 32.0f; m2h /= 32.0f;
        float v1h = 0.0f, v2h = 0.0f;
        for (int j = 0; j < 32; j++) { float d = xf[j] - m1h; v1h += d*d; }
        for (int j = 32; j < 64; j++) { float d = xf[j] - m2h; v2h += d*d; }
        float s1h = sqrtf(v1h / 32.0f + 1e-8f);
        float s2h = sqrtf(v2h / 32.0f + 1e-8f);
        // feat[6]: half mean diff
        feat[6] = m1h - m2h;
        // feat[7]: half std diff
        feat[7] = s1h - s2h;
        // ZCR full
        int zc = 0;
        for (int j = 0; j < 63; j++) if (c[j] * c[j+1] < 0.0f) zc++;
        feat[8] = (float)zc / 63.0f;
        // ZCR first half
        int zc1 = 0;
        for (int j = 0; j < 31; j++) if (c[j] * c[j+1] < 0.0f) zc1++;
        feat[9] = (float)zc1 / 31.0f;
        // ZCR second half
        int zc2 = 0;
        for (int j = 32; j < 63; j++) if (c[j] * c[j+1] < 0.0f) zc2++;
        feat[10] = (float)zc2 / 31.0f;
        // feat[11]: ZCR diff
        feat[11] = feat[9] - feat[10];
        // autocorrelations
        float ac1 = 0.0f, ac2 = 0.0f, ac4 = 0.0f;
        for (int j = 0; j < 63; j++) ac1 += c[j] * c[j+1];
        for (int j = 0; j < 62; j++) ac2 += c[j] * c[j+2];
        for (int j = 0; j < 60; j++) ac4 += c[j] * c[j+4];
        feat[12] = ac1 / (var + 1e-8f);
        feat[13] = ac2 / (var + 1e-8f);
        feat[14] = ac4 / (var + 1e-8f);
        // standardize and score
        float score = b;
        for (int j = 0; j < 15; j++) {
            float z = (feat[j] - mu[j]) / sd[j];
            score += z * w[j];
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```