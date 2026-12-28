```hypothesis
Family "featdet": a 12-feature hand-crafted anomaly detector (mean, spread, first/second-difference statistics, half-window mean shift, max deviation, spike counts, derivative zero-crossing rate and first-half vs second-half zero-crossing difference for frequency shifts) feeding a 16-unit ReLU MLP. The three injected anomaly types (spike, level shift, frequency change) each map directly onto a couple of these features, so a small head on engineered features should beat linear on raw bytes (0.9595 @ 2394 instr) at far lower cost (one 64-sample pass, no byte tables). Failure signal: if dev accuracy stays below ~0.97, the features miss the anomaly generators and the family should be dropped.
```
```python
"""featdet: hand-crafted anomaly features + small ReLU MLP for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed identically in infer.c, all in double):
 0 mean(x)/128                        6 max|x-mean|/64
 1 std(x)/64                          7 count(|diff|>16)/63
 2 mean|diff|/32                      8 sign-change rate of diff
 3 max|diff|/64                       9 |zcr first half - zcr second half|/30
 4 std(diff)/32                      10 max|x[i+2]-x[i]|/128
 5 (mean 2nd half - mean 1st half)/64 11 (max-min)/128
Features are standardized with training stats, then 12->16 ReLU->2 softmax trained with Adam.
Weights: int32 magic 0x46454131, D, H, C; float32 W1[D][H], b1[H], W2[H][C], b2[C]
(standardization is baked into W1/b1 so infer.c sees raw features)."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 400000, 200
D, MAGIC = 12, 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)                      # (n, 63)
    d2 = x[:, 2:] - x[:, :-2]                    # (n, 62)
    m = x.mean(axis=1)
    s = x.std(axis=1)
    half = 32
    sign = np.sign(d1)
    sc0 = (sign[:, 1:half] != sign[:, :half - 1]).sum(axis=1).astype(np.float64)
    sc1 = (sign[:, half + 1:] != sign[:, half:-1]).sum(axis=1).astype(np.float64)
    F = np.empty((len(x), D), dtype=np.float64)
    F[:, 0] = m / 128.0
    F[:, 1] = s / 64.0
    F[:, 2] = np.abs(d1).mean(axis=1) / 32.0
    F[:, 3] = np.abs(d1).max(axis=1) / 64.0
    F[:, 4] = d1.std(axis=1) / 32.0
    F[:, 5] = (x[:, half:].mean(axis=1) - x[:, :half].mean(axis=1)) / 64.0
    F[:, 6] = np.abs(x - m[:, None]).max(axis=1) / 64.0
    F[:, 7] = (np.abs(d1) > 16.0).sum(axis=1) / 63.0
    F[:, 8] = (sign[:, 1:] != sign[:, :-1]).sum(axis=1) / 62.0
    F[:, 9] = np.abs(sc0 - sc1) / 30.0
    F[:, 10] = np.abs(d2).max(axis=1) / 128.0
    F[:, 11] = (x.max(axis=1) - x.min(axis=1)) / 128.0
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hmask = S > 0
            h = np.where(hmask, S, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * hmask
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0), h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    # bake standardization: h = relu(F @ (W1/sd) + (b1 - (mu/sd) @ W1))
    W1b = (W1 / sd[:, None]).astype(np.float32)
    b1b = (b1 - (mu / sd) @ W1).astype(np.float32)
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += W1b.astype("<f4").tobytes() + b1b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* featdet: 12 hand-crafted anomaly features + 16-unit ReLU MLP.
 * ./infer weights.bin in.rec N  -> N one-byte class records.
 * Weights: int32 magic 0x46454131, D, H, C; float32 W1[D][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 12
#define MAGI 0x46454131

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

/* features, identical to train.py feats() */
static void features(const unsigned char *xb, double *F) {
    double x[64], d1[63], d2[62];
    int n = 64, nd = 63;
    double sum = 0.0;
    for (int i = 0; i < n; i++) { x[i] = (double)xb[i]; sum += x[i]; }
    double mean = sum / n;
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (x[i] - mean) * (x[i] - mean);
    double std = ss / n;
    for (int i = 0; i < nd; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < n - 2; i++) d2[i] = x[i + 2] - x[i];
    double ad = 0.0, maxad = 0.0, sd1 = 0.0, cnt = 0.0, sc = 0.0;
    for (int i = 0; i < nd; i++) {
        double a = d1[i] < 0 ? -d1[i] : d1[i];
        ad += a; if (a > maxad) maxad = a; sd1 += a * a;
        if (a > 16.0) cnt += 1.0;
    }
    ad /= nd; sd1 = sd1 / nd - ad * ad; if (sd1 < 0) sd1 = 0; sd1 = sqrt(sd1);
    double sgn[63];
    for (int i = 0; i < nd; i++) sgn[i] = (d1[i] > 0) - (d1[i] < 0);
    for (int i = 0; i + 1 < nd; i++) if (sgn[i] != sgn[i + 1]) sc += 1.0;
    double sh = 0.0, ssq = 0.0, m0 = 0.0, m1 = 0.0;
    for (int i = 0; i < 32; i++) { sh += x[i]; ssq += x[i + 32]; }
    m0 = sh / 32.0; m1 = ssq / 32.0;
    double maxdev = 0.0, xmin = x[0], xmax = x[0], maxd2 = 0.0;
    for (int i = 0; i < n; i++) {
        double a = x[i] - mean; if (a < 0) a = -a; if (a > maxdev) maxdev = a;
        if (x[i] < xmin) xmin = x[i]; if (x[i] > xmax) xmax = x[i];
    }
    for (int i = 0; i < n - 2; i++) { double a = d2[i] < 0 ? -d2[i] : d2[i]; if (a > maxd2) maxd2 = a; }
    /* zcr halves over d1: signs 0..30 vs signs 31..61, 30 comparisons each */
    double sc0 = 0.0, sc1 = 0.0;
    for (int i = 1; i < 32; i++) if (sgn[i] != sgn[i - 1]) sc0 += 1.0;      /* diffs 0..30 */
    for (int i = 32; i < 62; i++) if (sgn[i] != sgn[i - 1]) sc1 += 1.0;     /* diffs 31..61 */
    F[0] = mean / 128.0;
    F[1] = std / 64.0;
    F[2] = ad / 32.0;
    F[3] = maxad / 64.0;
    F[4] = sd1 / 32.0;
    F[5] = (m1 - m0) / 64.0;
    F[6] = maxdev / 64.0;
    F[7] = cnt / 63.0;
    F[8] = sc / 62.0;
    F[9] = (sc0 - sc1) / 30.0; if (F[9] < 0) F[9] = -F[9];
    F[10] = maxd2 / 128.0;
    F[11] = (xmax - xmin) / 128.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGI) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != D || C < 1 || C > 256 || H < 1 ||
        nw != 16 + 4L * ((long)d * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W1 = (const float *)(hd + 4), *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[D], acc[64];
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, F);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < D; j++) a += F[j] * W1[(long)j * H + u];
            acc[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++)
            for (int c = 0; c < C; c++) s[c] += (float)acc[u] * W2[(long)u * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```