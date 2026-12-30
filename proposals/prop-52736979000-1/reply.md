```hypothesis
Family: feat-mlp-tiny. Extract 35 signal-processing features from the 64-sample window (statistics, differences, autocorrelation, FFT magnitudes, zero-crossings), standardize, then train a 1-hidden-layer MLP (16 ReLU units) with Adam. Anomalies (spike, level shift, frequency change) create strong signatures in these features. Expect >0.985 dev accuracy at ~5k instructions/item. Failure: accuracy ≤0.975 or inference >20k instructions/item.
```
```python
import json, math, struct, sys

import numpy as np

# ─── hyper-parameters ───
SEED = 1
LR, L2 = 3e-3, 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16                    # hidden units
N_FEAT = 35               # fixed by _features()

# ─── I/O ───
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# ─── feature extraction (matches infer.c) ───
def _features(x: np.ndarray) -> np.ndarray:
    """x: (64,) float32, dequantized to approx [-4, 4]. Returns (35,) float32."""
    f = np.empty(N_FEAT, np.float32)
    # basic stats
    f[0] = x.mean()
    f[1] = x.std()
    # first differences
    d1 = x[1:] - x[:-1]
    f[2] = d1.mean()
    f[3] = d1.std()
    f[4] = np.abs(d1).max()
    f[5] = d1.min()
    f[6] = d1.max()
    # second differences
    d2 = d1[1:] - d1[:-1]
    f[7] = d2.mean()
    f[8] = d2.std()
    f[9] = np.abs(d2).max()
    # autocorrelation lags 1..16
    xc = x - x.mean()
    var = xc.var() + 1e-8
    for lag in range(1, 17):
        f[9 + lag] = (xc[:-lag] * xc[lag:]).mean() / var
    # FFT magnitudes at bins 1..8 (real input, 64 pts -> 33 unique bins)
    X = np.fft.rfft(x)
    mag = np.abs(X[1:9])       # skip DC
    f[26:34] = mag
    # zero-crossing rate
    f[34] = ((x[:-1] * x[1:]) < 0).mean()
    return f

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    # load & dequantize
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    C = card["classes"]
    assert C == 2

    # dequantize: byte -> (byte/255)*8 - 4
    X = (X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0)

    # extract features
    n = X.shape[0]
    F = np.empty((n, N_FEAT), np.float32)
    for i in range(n):
        F[i] = _features(X[i])

    # standardize on train
    mu = F.mean(axis=0)
    sd = F.std(axis=0) + 1e-6
    Z = ((F - mu) / sd).astype(np.float32)

    # init MLP
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (N_FEAT, H)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # softmax gradient
    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = sg(logits, yy)
            # backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ─── export weights.bin ───
    # layout:
    #   int32  magic=0x464D4C31 ("FML1")
    #   int32  n_feat, H, C
    #   float32 feat_mu[N_FEAT], feat_sd[N_FEAT]
    #   float32 W1[N_FEAT][H], b1[H], W2[H][C], b2[C]
    magic = 0x464D4C31
    header = struct.pack("<4i", magic, N_FEAT, H, C)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N_FEAT 35
#define H 16
#define C 2
#define D 64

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
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

/* compute the 35 features in-place into feat[35] */
static void compute_features(const unsigned char *x, float *feat) {
    float xf[D];
    for (int i=0;i<D;i++) xf[i] = x[i] * (8.0f/255.0f) - 4.0f;

    float sum=0, sum2=0;
    for (int i=0;i<D;i++) { sum+=xf[i]; sum2+=xf[i]*xf[i]; }
    float mean = sum/D;
    float var = sum2/D - mean*mean;
    float sd = sqrtf(var + 1e-8f);
    feat[0]=mean; feat[1]=sd;

    float d1[D-1];
    for (int i=0;i<D-1;i++) d1[i]=xf[i+1]-xf[i];
    float d1_sum=0, d1_sum2=0, d1_max=fabsf(d1[0]), d1_min=d1[0], d1_maxv=d1[0];
    for (int i=0;i<D-1;i++) {
        d1_sum+=d1[i]; d1_sum2+=d1[i]*d1[i];
        if (fabsf(d1[i])>d1_max) d1_max=fabsf(d1[i]);
        if (d1[i]<d1_min) d1_min=d1[i];
        if (d1[i]>d1_maxv) d1_maxv=d1[i];
    }
    feat[2]=d1_sum/(D-1);
    feat[3]=sqrtf(d1_sum2/(D-1) - feat[2]*feat[2] + 1e-8f);
    feat[4]=d1_max; feat[5]=d1_min; feat[6]=d1_maxv;

    float d2[D-2];
    for (int i=0;i<D-2;i++) d2[i]=d1[i+1]-d1[i];
    float d2_sum=0, d2_sum2=0, d2_max=fabsf(d2[0]);
    for (int i=0;i<D-2;i++) {
        d2_sum+=d2[i]; d2_sum2+=d2[i]*d2[i];
        if (fabsf(d2[i])>d2_max) d2_max=fabsf(d2[i]);
    }
    feat[7]=d2_sum/(D-2);
    feat[8]=sqrtf(d2_sum2/(D-2) - feat[7]*feat[7] + 1e-8f);
    feat[9]=d2_max;

    // autocorr lags 1..16
    for (int lag=1; lag<=16; lag++) {
        float num=0;
        for (int i=0;i<D-lag;i++) num += (xf[i]-mean)*(xf[i+lag]-mean);
        feat[9+lag] = num / ((D-lag)*var + 1e-8f);
    }

    // FFT magnitude bins 1..8 (64-point real FFT)
    // Manual DFT for bins 1..8: X[k] = sum_n x[n] * exp(-2j*pi*k*n/64)
    for (int k=1; k<=8; k++) {
        float re=0, im=0;
        for (int n=0; n<D; n++) {
            float ang = -2*M_PI*k*n/64.0f;
            re += xf[n]*cosf(ang);
            im -= xf[n]*sinf(ang); // -j
        }
        feat[25+k] = sqrtf(re*re + im*im);
    }

    // zero-crossing rate
    int zc=0;
    for (int i=0;i<D-1;i++) if (xf[i]*xf[i+1] < 0) zc++;
    feat[34] = zc / (float)(D-1);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx=0, N = atol(argv[3]), pos=0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t*)wb;
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], h = hd[2], c = hd[3];
    if (n_feat!=N_FEAT || h!=H || c!=C) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expect = 16L + 4L*(2*N_FEAT + (long)N_FEAT*H + H + (long)H*C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expect); return 3; }

    const float *mu = (const float*)(hd + 4);
    const float *sd = mu + N_FEAT;
    const float *W1 = sd + N_FEAT;
    const float *b1 = W1 + (long)N_FEAT * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT], z[N_FEAT], hidden[H], scores[C];

    for (long i=0; i<N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        compute_features(xi, feat);
        for (int j=0;j<N_FEAT;j++) z[j] = (feat[j] - mu[j]) / sd[j];

        // hidden layer
        for (int u=0; u<H; u++) {
            float acc = b1[u];
            for (int j=0; j<N_FEAT; j++) acc += z[j] * W1[(long)j*H + u];
            hidden[u] = acc > 0 ? acc : 0;
        }
        // output layer
        for (int cl=0; cl<C; cl++) {
            float acc = b2[cl];
            for (int u=0; u<H; u++) acc += hidden[u] * W2[(long)u*C + cl];
            scores[cl] = acc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```