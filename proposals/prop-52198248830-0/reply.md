```hypothesis
Family: label-resstat — handcrafted residual-statistics features plus a small ReLU MLP.
The anomalies are defined on the signal shape, not raw bytes: a spike is an outlier in the
second difference, a level shift changes the half-window means, a frequency change changes
zero-crossing counts and first-difference statistics. So I compute ~16 cheap, scale-invariant
window statistics (sd, |d1| and |d2| stats, half/quarter mean shifts, lag-1 autocorrelation,
per-half zero crossings, max single-point residual after linear interpolation, skew, sd ratio),
z-score them on train, and train a 16->12->2 ReLU MLP with Adam. This should beat raw-byte
linear tables (0.9595) because features align with the injection mechanisms, and cost far less
than feat-mlp on raw bytes since infer does O(d) arithmetic plus ~220 multiplies. If the
dev accuracy stays at or below label-linear's, the injections are not separable by these
statistics and the family fails.
```

```python
"""label-resstat: residual-statistics features + small ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (per window, scale-invariant): sd, |first-diff| mean/max, |second-diff| max/mean/sd,
half- and quarter-window mean shift, range, lag-1 autocorrelation, per-half zero crossings,
max point residual vs neighbour average, skewness, half-sd gap, max |v - mean|.
Z-scored by train stats, then MLP F->H->C (H=12, 0 = logistic). Adam lr 3e-3, L2 1e-4,
minibatch 64, epochs min(100, ceil(600000 / n)).
weights.bin: int32 magic 0x52535431, F, H, C; float32 mu[F], inv[F], W1[F][W], b1[W];
if H: float32 W2[H][C], b2[C] (W = H, or C for linear)."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x52535431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    h = d // 2
    q = h // 2
    m = V.mean(axis=1)
    sd = V.std(axis=1) + 1e-9
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, n=2, axis=1)

    def zc(A):
        mm = A.mean(axis=1, keepdims=True)
        return ((A[:, 1:] - mm) * (A[:, :-1] - mm) < 0).sum(axis=1).astype(np.float64)

    resid = V[:, 1:-1] - (V[:, :-2] + V[:, 2:]) * 0.5
    sk = ((V - m[:, None]) ** 3).mean(axis=1) / (sd ** 3)
    cols = [
        sd,
        np.abs(d1).mean(axis=1),
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        np.abs(d2).mean(axis=1),
        d2.std(axis=1) + 1e-9,
        np.abs(V[:, h:].mean(axis=1) - V[:, :h].mean(axis=1)),
        np.abs(V[:, -q:].mean(axis=1) - V[:, :q].mean(axis=1)),
        V.max(axis=1) - V.min(axis=1),
        ((V[:, :-1] - m[:, None]) * (V[:, 1:] - m[:, None])).mean(axis=1) / (sd ** 2),
        zc(V[:, :h]),
        zc(V[:, h:]),
        np.abs(resid).max(axis=1),
        sk,
        np.abs(V[:, :h].std(axis=1) - V[:, h:].std(axis=1)),
        np.abs(V - m[:, None]).max(axis=1),
    ]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    rng = np.random.default_rng(SEED)

    V = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    Fraw = features(V)
    Fdim = Fraw.shape[1]
    mu = Fraw.mean(axis=0)
    s = Fraw.std(axis=0)
    inv = np.where(s > 1e-12, 1.0 / np.where(s > 1e-12, s, 1.0), 0.0)
    Z = ((Fraw - mu) * inv).astype(np.float32)
    n = Z.shape[0]

    if H:
        W1 = (rng.uniform(-1, 1, (Fdim, H)) * math.sqrt(6.0 / Fdim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((Fdim, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            if H:
                a = z @ W1 + b1
                hact = np.maximum(a, 0)
                g = sg(hact @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mst, vst = state[i]
                mst *= 0.9
                mst += 0.1 * gr
                vst *= 0.999
                vst += 0.001 * gr * gr
                p -= LR * (mst / (1 - 0.9 ** t)) / (np.sqrt(vst / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, Fdim, H, C)
    out += mu.astype("<f4").tobytes()
    out += inv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resstat infer: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the same residual-statistics features as
 * train.py, normalizes with stored mu/inv, runs F->H->C MLP, writes one byte (argmax
 * class, first max wins) per record. Weights format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x52535431) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (F < 1 || F > 4096 || C < 1 || C > 256 || H < 0 || H > 4096 ||
        nw != 16 + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *inv = mu + F;
    const float *W1 = inv + F;
    const float *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * 4096);
    double *d1 = malloc(sizeof(double) * 4096);
    double *d2 = malloc(sizeof(double) * 4096);
    double *feat = malloc(sizeof(double) * 4096);
    float *acc = malloc(sizeof(float) * (W > C ? W : C));
    float *s = malloc(sizeof(float) * C);
    if (!v || !d1 || !d2 || !feat || !acc || !s) { fprintf(stderr, "oom\n"); return 3; }

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 8 || d > 4096 || d % 4 != 0) { fprintf(stderr, "item %ld has %u bytes\n", i, k); return 3; }
        int h = d / 2, q = h / 2;
        for (int j = 0; j < d; j++) v[j] = ((double)xi[j] - 127.5) * (8.0 / 255.0);
        double m = 0;
        for (int j = 0; j < d; j++) m += v[j];
        m /= d;
        double sd = 0;
        for (int j = 0; j < d; j++) sd += (v[j] - m) * (v[j] - m);
        sd = sqrt(sd / d) + 1e-9;
        int nd1 = d - 1, nd2 = d - 2;
        double a1 = 0, x1 = 0, a2 = 0, x2 = 0, s2 = 0;
        for (int j = 0; j < nd1; j++) {
            d1[j] = v[j + 1] - v[j];
            double aa = fabs(d1[j]);
            a1 += aa; if (aa > x1) x1 = aa;
        }
        a1 /= nd1;
        for (int j = 0; j < nd2; j++) {
            d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
            double aa = fabs(d2[j]);
            a2 += aa; if (aa > x2) x2 = aa;
            s2 += d2[j] * d2[j];
        }
        double m2 = 0;
        for (int j = 0; j < nd2; j++) m2 += d2[j];
        m2 /= nd2;
        s2 = sqrt(s2 / nd2 - m2 * m2) + 1e-9;
        double mh1 = 0, mh2 = 0, sq1 = 0, sq2 = 0;
        for (int j = 0; j < h; j++) mh1 += v[j];
        for (int j = h; j < d; j++) mh2 += v[j];
        mh1 /= h; mh2 /= h;
        for (int j = 0; j < q; j++) sq1 += v[j];
        for (int j = d - q; j < d; j++) sq2 += v[j];
        sq1 /= q; sq2 /= q;
        double lo = v[0], hi = v[0], ac = 0, sk = 0, sd1h = 0, sd2h = 0, mx = 0, rsp = 0;
        for (int j = 0; j < d; j++) {
            if (v[j] < lo) lo = v[j];
            if (v[j] > hi) hi = v[j];
            double dv = v[j] - m;
            if (fabs(dv) > mx) mx = fabs(dv);
            sk += dv * dv * dv;
        }
        for (int j = 0; j < d - 1; j++) ac += (v[j] - m) * (v[j + 1] - m);
        ac /= (d - 1) * sd * sd;
        sk /= d * sd * sd * sd;
        for (int j = 0; j < h; j++) { double t1 = v[j] - mh1; sd1h += t1 * t1; }
        for (int j = h; j < d; j++) { double t2 = v[j] - mh2; sd2h += t2 * t2; }
        sd1h = sqrt(sd1h / h); sd2h = sqrt(sd2h / h);
        for (int j = 1; j < d - 1; j++) {
            double rr = fabs(v[j] - 0.5 * (v[j - 1] + v[j + 1]));
            if (rr > rsp) rsp = rr;
        }
        int zc1 = 0, zc2 = 0;
        for (int j = 1; j < h; j++) if ((v[j] - mh1) * (v[j - 1] - mh1) < 0) zc1++;
        for (int j = h + 1; j < d; j++) if ((v[j] - mh2) * (v[j - 1] - mh2) < 0) zc2++;
        double fr[16] = {
            sd, a1, x1, x2, a2, s2, fabs(mh2 - mh1), fabs(sq2 - sq1),
            hi - lo, ac, (double)zc1, (double)zc2, rsp, sk, fabs(sd1h - sd2h), mx
        };
        int Fd = F < 16 ? F : 16;
        for (int f = 0; f < F; f++) feat[f] = (fr[f] - (double)mu[f]) * (double)inv[f];

        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int f = 0; f < F; f++) {
            float fv = (float)feat[f];
            const float *wr = W1 + (long)f * W;
            for (int w = 0; w < W; w++) acc[w] += fv * wr[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float hh = acc[u] > 0.0f ? acc[u] : 0.0f;
                if (hh == 0.0f) continue;
                const float *wr = W2 + (long)u * C;
                for (int c = 0; c < C; c++) s[c] += hh * wr[c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```