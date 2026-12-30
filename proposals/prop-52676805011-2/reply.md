```hypothesis
Family: label-sinusoid. The anomaly task consists of 64-sample quantized noisy sinusoids; 10% of windows contain a spike, level shift, or frequency change. A linear model on raw bytes ignores the strong periodic structure. This family estimates the dominant frequency from normal windows, projects each window onto the fundamental and its harmonic (plus DC and total energy), and trains a tiny logistic regression on these 6 features. It should capture the anomalies with far fewer parameters and lower CPU cost than label-linear. If dev accuracy does not exceed label-linear, the approach fails for this task.
```
```python
"""label-sinusoid: frequency-domain features + logistic regression for periodic anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
VAL_FRAC = 0.2  # last 20% for tuning

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64

    # Split off validation set (last 20%)
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    X = X_bytes.astype(np.float32)  # 0..255
    # Estimate fundamental frequency from normal (class 0) training windows
    normal_mask = (y[train_idx] == 0)
    X_normal = X[train_idx][normal_mask]
    if len(X_normal) == 0:
        X_normal = X[train_idx]  # fallback
    # Compute average FFT magnitude across normal windows
    ffts = np.fft.rfft(X_normal - X_normal.mean(axis=1, keepdims=True), axis=1)
    avg_mag = np.abs(ffts).mean(axis=0)
    # Ignore DC (bin 0), find peak bin
    peak_bin = np.argmax(avg_mag[1:]) + 1
    f = peak_bin / d  # cycles per sample

    # Precompute sine/cosine tables for fundamental and 2nd harmonic
    i_arr = np.arange(d, dtype=np.float32)
    cos1 = np.cos(2 * np.pi * f * i_arr).astype(np.float32)
    sin1 = np.sin(2 * np.pi * f * i_arr).astype(np.float32)
    cos2 = np.cos(4 * np.pi * f * i_arr).astype(np.float32)
    sin2 = np.sin(4 * np.pi * f * i_arr).astype(np.float32)

    def extract_features(X_batch):
        """X_batch: (m, d) float32 in 0..255. Returns (m, 6) features."""
        mean = X_batch.mean(axis=1, keepdims=True)
        xc = X_batch - mean
        real1 = xc @ cos1
        imag1 = xc @ sin1
        real2 = xc @ cos2
        imag2 = xc @ sin2
        energy = np.sum(xc * xc, axis=1, keepdims=True)
        return np.hstack([mean, real1[:,None], imag1[:,None], real2[:,None], imag2[:,None], energy])

    # Extract features for all data
    feats = extract_features(X)
    n_feat = feats.shape[1]  # 6
    C = card["classes"]  # 2

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (n_feat, C)) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    t = 0
    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = train_idx[order[s:s+BATCH]]
            z, yy = feats[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        # Validation accuracy
        val_logits = feats[val_idx] @ W + b
        val_pred = np.argmax(val_logits, axis=1)
        val_acc = (val_pred == y[val_idx]).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [W.copy(), b.copy()]

    # Retrain on all data with the same number of epochs? We'll just use the best params.
    W, b = best_params

    # Pack weights: magic, f, cos1, sin1, cos2, sin2, W (6x2), b (2)
    magic = 0x53494E41  # "SINA"
    out = struct.pack("<If", magic, f)
    out += cos1.astype("<f4").tobytes()
    out += sin1.astype("<f4").tobytes()
    out += cos2.astype("<f4").tobytes()
    out += sin2.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-sinusoid inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x53494E41) { fprintf(stderr, "bad magic\n"); return 3; }
    float f = *(float*)(wb + 4);
    const float *cos1 = (const float*)(wb + 8);
    const float *sin1 = cos1 + 64;
    const float *cos2 = sin1 + 64;
    const float *sin2 = cos2 + 64;
    const float *W = sin2 + 64;           // 6 * 2 = 12 floats
    const float *b = W + 12;              // 2 floats
    long expected = 8 + 64*4*4 + 12*4 + 2*4;  // 8 + 1024 + 48 + 8 = 1088
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float and compute mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += (float)xi[j];
        float mean = sum / 64.0f;

        // Zero-mean and compute features
        float real1 = 0.0f, imag1 = 0.0f, real2 = 0.0f, imag2 = 0.0f, energy = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = (float)xi[j] - mean;
            real1 += xc * cos1[j];
            imag1 += xc * sin1[j];
            real2 += xc * cos2[j];
            imag2 += xc * sin2[j];
            energy += xc * xc;
        }

        // Features: mean, real1, imag1, real2, imag2, energy
        float feat[6] = {mean, real1, imag1, real2, imag2, energy};

        // Logistic regression: 2 classes
        float score0 = b[0], score1 = b[1];
        for (int c = 0; c < 2; c++) {
            float *w = (float*)(W + c); // W is 6x2 column-major? In train we did W.shape (6,2) row-major? Actually W is (n_feat, C) = (6,2). In C we stored row-major: W[0], W[1], ... W[11] where W[i*2 + c] is weight for feature i, class c.
            // So for class c, weight for feature i is W[i*2 + c].
        }
        // Compute scores manually:
        score0 += feat[0]*W[0] + feat[1]*W[2] + feat[2]*W[4] + feat[3]*W[6] + feat[4]*W[8] + feat[5]*W[10];
        score1 += feat[0]*W[1] + feat[1]*W[3] + feat[2]*W[5] + feat[3]*W[7] + feat[4]*W[9] + feat[5]*W[11];

        out_byte = (score1 > score0) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```