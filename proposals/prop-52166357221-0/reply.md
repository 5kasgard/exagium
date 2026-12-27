```hypothesis
Family: label-resid — a per-position residual model with a small feature MLP. train.py fits mean/sd of each of the 64
positions on the normal (label 0) training windows, converts each window to residual r_t = (x_t - mu_t)/sd_t, and
builds a 139-dim feature vector: the residuals, their successive differences, the window DFT power at harmonics 1-3
of the residual (picks up frequency-change anomalies), and summary stats (mean, mean|r|, max, min, std). A 24-unit
ReLU MLP (Adam, class-weighted) is trained on standardized features; after training the class-1 bias is shifted by a
threshold searched on train to maximize accuracy under the 10% anomaly rate. infer.c recomputes the same features in
C and runs the MLP (~6k instructions/item, far below feat-mlp's 494k and near the cheap end of the front).
Why it should work: anomalies are large deviations (±8sd spike, +6sd shift), so normalized residuals separate them
almost linearly; the residual spectrum catches the frequency-change case that plain per-position stats miss. This
targets the 0.96-0.98 band at a fraction of the cost of feat-mlp. Failure signal: if dev accuracy stays at or below
the majority floor (0.905) or below linear (0.9595) the residual features are not capturing the injected patterns.
```

```python
"""label-resid: per-position residual features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x52494431, d, F, H, C; float32 mu[d], sd[d], costab[nf][d], sintab[nf][d],
fmean[F], fstd[F], W1[F*H], b1[H], W2[H*C], b2[C]; nf = (F - 2*d - 5) / 2."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json, math, struct, sys
import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POSW = 1, 24, 3e-3, 1e-4, 64, 600000, 100, 4.0
NF = 3  # residual-spectrum harmonics
MAGIC = 0x52494431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V, mu, sd):
    n, d = V.shape
    r = (V - mu) / sd
    df = np.zeros_like(r)
    df[:, 1:] = r[:, 1:] - r[:, :-1]
    t = np.arange(d, dtype=np.float64)
    cols = [r, df]
    for f in range(1, NF + 1):
        ang = 2.0 * math.pi * f * t / d
        cols.append(r @ np.cos(ang))
        cols.append(r @ np.sin(ang))
    cols.append(r.mean(1))
    cols.append(np.abs(r).mean(1))
    cols.append(r.max(1))
    cols.append(r.min(1))
    cols.append(np.sqrt(np.maximum(r.var(1), 0.0)))
    return np.column_stack(cols)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    norm = V[y == 0] if (y == 0).any() else V
    mu, sd = norm.mean(0), norm.std(0)
    sd[sd == 0] = 1.0
    F = features(V, mu, sd)
    fmean, fstd = F.mean(0), F.std(0)
    fstd[fstd == 0] = 1.0
    Z = ((F - fmean) / fstd).astype(np.float32)
    n, K = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    sw = np.where(y == 1, POSW, 1.0).astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            L = h @ W2 + b2
            L = L - L.max(axis=1, keepdims=True)
            P = np.exp(L)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= w
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # threshold search on train: margin m = logit1 - logit0, pick tau maximizing accuracy
    L = np.maximum(Z @ W1 + b1, 0) @ W2 + b2
    m = (L[:, 1] - L[:, 0]).astype(np.float64)
    order = np.argsort(m, kind="stable")
    ss, yy = m[order], y[order]
    P = int(y.sum())
    suf = np.concatenate([np.cumsum(yy[::-1])[::-1], [0]]).astype(np.int64)  # suf[k] = positives at sorted >= k
    ks = np.arange(n + 1)
    tp = suf[ks]
    fp = (n - ks) - tp
    tn = (n - P) - fp
    fn = P - tp
    acc = (tp + tn) / n
    k = int(ks[acc >= acc.max()][-1])  # largest k among ties
    tau = float(ss[k - 1]) + 1.0 if k == 0 else (float(ss[k - 1]) + float(ss[k])) / 2 if k < n else float(ss[n - 1]) + 1.0
    b2 = b2.copy()
    b2[1] -= np.float32(tau)
    ct, st = [], []
    tt = np.arange(d, dtype=np.float64)
    for f in range(1, NF + 1):
        ang = 2.0 * math.pi * f * tt / d
        ct.append(np.cos(ang)); st.append(np.sin(ang))
    out = struct.pack("<5i", MAGIC, d, K, H, C)
    for a in (mu, sd, np.concatenate(ct), np.concatenate(st), fmean, fstd,
              W1.reshape(-1), b1, W2.reshape(-1), b2):
        out += a.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — residual features + one ReLU layer, argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x52494431) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (d < 1 || H < 1 || C < 2 || C > 256 || F < 2 * d + 5 || (F - 2 * d - 5) % 2 != 0) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int nf = (F - 2 * d - 5) / 2;
    long nfl = 2L * d + 12L * d + 2L * F + (long)F * H + H + (long)H * C + C;
    if (nw != 20 + 4 * nfl) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20), *sd = mu + d;
    const float *ct = sd + d, *st = ct + (long)nf * d;
    const float *fm = st + (long)nf * d, *fs = fm + F;
    const float *W1 = fs + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F), *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    double *r = malloc(sizeof(double) * d), *df = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum = 0, sumabs = 0, sumsq = 0, mx = -1e30, mn = 1e30;
        for (int t = 0; t < d; t++) {
            double v = (double)xi[t] / 255.0 * 8.0 - 4.0;
            r[t] = (v - (double)mu[t]) / (double)sd[t];
            sum += r[t]; sumabs += fabs(r[t]); sumsq += r[t] * r[t];
            if (r[t] > mx) mx = r[t];
            if (r[t] < mn) mn = r[t];
        }
        double meanr = sum / d;
        double varr = sumsq / d - meanr * meanr;
        if (varr < 0) varr = 0;
        df[0] = 0.0;
        for (int t = 1; t < d; t++) df[t] = r[t] - r[t - 1];
        int o = 0;
        for (int t = 0; t < d; t++) feat[o++] = (float)r[t];
        for (int t = 0; t < d; t++) feat[o++] = (float)df[t];
        for (int f = 0; f < nf; f++) {
            double a = 0, b = 0;
            const float *cr = ct + (long)f * d, *sr = st + (long)f * d;
            for (int t = 0; t < d; t++) { a += r[t] * (double)cr[t]; b += r[t] * (double)sr[t]; }
            feat[o++] = (float)a; feat[o++] = (float)b;
        }
        feat[o++] = (float)meanr;
        feat[o++] = (float)(sumabs / d);
        feat[o++] = (float)mx;
        feat[o++] = (float)mn;
        feat[o++] = (float)sqrt(varr);
        for (int j = 0; j < F; j++) feat[j] = (float)(((double)feat[j] - (double)fm[j]) / (double)fs[j]);
        for (int u = 0; u < H; u++) {
            double s = (double)b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < F; j++) s += (double)feat[j] * (double)w[(long)j * H];
            hid[u] = s > 0.0 ? (float)s : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            const float *w = W2 + c;
            for (int u = 0; u < H; u++) s += (double)hid[u] * (double)w[(long)u * C];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```