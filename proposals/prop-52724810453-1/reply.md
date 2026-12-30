```hypothesis
Family "anomlp": compute 8 handcrafted features (mean, std, max|dev|, max|diff|, zero-crossings, lag-1 autocorr, 2nd-diff energy, max|amp|) from the 64-sample window, then classify with a 1-hidden-layer MLP (16 ReLU units). Features directly target the three anomaly types (spike, level shift, frequency change) so a tiny net should beat raw-byte linear models at far lower cost than CNNs. If dev accuracy < 0.98 the features are insufficient.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"
F = 8  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: (N, 64) uint8 -> (N, 64) float32, x = (byte/255)*8 - 4
    return (arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def extract_features(x):
    # x: (N, 64) float32
    N = x.shape[0]
    feats = np.zeros((N, F), dtype=np.float32)
    mean = x.mean(axis=1)
    feats[:, 0] = mean
    centered = x - mean[:, None]
    std = centered.std(axis=1)
    feats[:, 1] = std
    feats[:, 2] = np.abs(centered).max(axis=1)
    diff = np.diff(x, axis=1)
    feats[:, 3] = np.abs(diff).max(axis=1)
    # zero crossings of centered signal
    signs = np.sign(centered)
    zc = ((signs[:, :-1] * signs[:, 1:]) < 0).sum(axis=1)
    feats[:, 4] = zc.astype(np.float32)
    # lag-1 autocorrelation
    num = (centered[:, :-1] * centered[:, 1:]).sum(axis=1)
    den = (centered * centered).sum(axis=1) + 1e-8
    feats[:, 5] = num / den
    # second difference energy
    d2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    feats[:, 6] = (d2 * d2).sum(axis=1)
    feats[:, 7] = np.abs(x).max(axis=1)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    X = bytes_to_float(X_bytes)
    Z = extract_features(X)  # (N, F)
    n, k = Z.shape
    assert k == F

    rng = np.random.default_rng(SEED)
    # init MLP weights
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # header: magic, d, F, H, C (5 int32)
    header = struct.pack("<5i", MAGIC, d, F, H, C)
    # weights: W1 (F*H), b1 (H), W2 (H*C), b2 (C) as float32 little-endian
    body = b""
    for p in params:
        body += p.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || F != 8 || C != 2 || H != 16) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (F * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 5);
    const float *b1 = W1 + F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert bytes to float: x = (byte/255)*8 - 4
        float buf[64];
        for (int j = 0; j < d; j++) buf[j] = xi[j] / 255.0f * 8.0f - 4.0f;

        // feature extraction
        float mean = 0.0f;
        for (int j = 0; j < d; j++) mean += buf[j];
        mean /= d;
        feat[0] = mean;

        float var = 0.0f, max_dev = 0.0f, max_abs = 0.0f;
        for (int j = 0; j < d; j++) {
            float c = buf[j] - mean;
            var += c * c;
            float ad = fabsf(c);
            if (ad > max_dev) max_dev = ad;
            float aa = fabsf(buf[j]);
            if (aa > max_abs) max_abs = aa;
        }
        float std = sqrtf(var / d);
        feat[1] = std;
        feat[2] = max_dev;
        feat[7] = max_abs;

        float max_diff = 0.0f;
        for (int j = 1; j < d; j++) {
            float diff = fabsf(buf[j] - buf[j-1]);
            if (diff > max_diff) max_diff = diff;
        }
        feat[3] = max_diff;

        int zc = 0;
        float prev_sign = (buf[0] - mean >= 0) ? 1.0f : -1.0f;
        for (int j = 1; j < d; j++) {
            float cur_sign = (buf[j] - mean >= 0) ? 1.0f : -1.0f;
            if (prev_sign * cur_sign < 0) zc++;
            prev_sign = cur_sign;
        }
        feat[4] = (float)zc;

        float num = 0.0f, den = var + 1e-8f;
        for (int j = 0; j < d-1; j++) num += (buf[j] - mean) * (buf[j+1] - mean);
        feat[5] = num / den;

        float d2_energy = 0.0f;
        for (int j = 2; j < d; j++) {
            float d2 = buf[j] - 2*buf[j-1] + buf[j-2];
            d2_energy += d2 * d2;
        }
        feat[6] = d2_energy;

        // hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[f * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```