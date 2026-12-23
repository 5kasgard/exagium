```hypothesis
Family: label-dct-stat-linear. Uses 16 hand-crafted features (mean, std, max, min, first 12 orthonormal DCT-II coefficients) from the 64-byte window, followed by a linear classifier trained with Adam. DCT captures frequency anomalies; statistics capture spikes/shifts. Inference is ~200 FLOPs/item (vs ~16k for label-linear). Should beat label-linear on dev accuracy because features are tailored to sinusoidal anomalies. If dev accuracy <= label-linear, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

N_DCT = 12  # number of DCT coefficients (excluding DC)
N_STAT = 4  # mean, std, max, min
N_FEAT = N_STAT + N_DCT

MAGIC = 0x44435446  # "DCTF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_dct_matrix(n, k_max):
    # orthonormal DCT-II matrix of shape (k_max, n)
    mat = np.zeros((k_max, n), dtype=np.float32)
    for k in range(1, k_max + 1):
        for i in range(n):
            mat[k-1, i] = math.cos(math.pi * k * (i + 0.5) / n)
    mat *= math.sqrt(2.0 / n)
    return mat

def extract_features(X, dct_mat):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    feats[:, 0] = Xf.mean(axis=1)
    feats[:, 1] = Xf.std(axis=1)
    feats[:, 2] = Xf.max(axis=1)
    feats[:, 3] = Xf.min(axis=1)
    dct_feats = Xf @ dct_mat.T
    feats[:, N_STAT:] = dct_feats
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    dct_mat = compute_dct_matrix(d, N_DCT)  # (N_DCT, 64)

    feats = extract_features(X_bytes, dct_mat)

    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (N_FEAT, C)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = feats_norm[idx]
            yy = y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    header = struct.pack("<6i", MAGIC, N_FEAT, C, N_DCT, N_STAT, 0)
    feat_mean_bytes = feat_mean.astype("<f4").tobytes()
    feat_std_bytes = feat_std.astype("<f4").tobytes()
    dct_bytes = dct_mat.astype("<f4").tobytes()
    W_bytes = W.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    out = header + feat_mean_bytes + feat_std_bytes + dct_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dct-stat-linear inference: ./infer weights.bin in.rec N */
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
    if (nw < 24) { fprintf(stderr, "bad weights (too small)\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435446) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_features = hd[1];
    int n_classes = hd[2];
    int n_dct = hd[3];
    int n_stat = hd[4];
    if (n_features != 16 || n_classes != 2 || n_dct != 12 || n_stat != 4) {
        fprintf(stderr, "bad weights dimensions\n"); return 3;
    }
    /* Expected size: header(24) + means(4*n_features) + stds(4*n_features) + dct(4*n_dct*64) + weights(4*n_features*n_classes) + biases(4*n_classes) */
    long expected = 24L + 4L * n_features * 2 + 4L * n_dct * 64 + 4L * n_features * n_classes + 4L * n_classes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(wb + 24);
    const float *feat_std = feat_mean + n_features;
    const float *dct_mat = feat_std + n_features;
    const float *weights = dct_mat + (long)n_dct * 64;
    const float *biases = weights + (long)n_features * n_classes;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * n_features);
    float *scores = malloc(sizeof(float) * n_classes);
    float *sample_f = malloc(sizeof(float) * 64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* Convert to float */
        for (int j = 0; j < 64; j++) sample_f[j] = (float)xi[j];

        /* Statistical features */
        float mean = 0.0f, sq_mean = 0.0f;
        float maxv = sample_f[0], minv = sample_f[0];
        for (int j = 0; j < 64; j++) {
            float v = sample_f[j];
            mean += v;
            sq_mean += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        mean /= 64.0f;
        sq_mean /= 64.0f;
        float variance = sq_mean - mean * mean;
        float std = variance > 0.0f ? sqrtf(variance) : 0.0f;

        features[0] = mean;
        features[1] = std;
        features[2] = maxv;
        features[3] = minv;

        /* DCT features: dct_mat is row-major [n_dct][64] */
        for (int d = 0; d < n_dct; d++) {
            float sum = 0.0f;
            const float *row = dct_mat + (long)d * 64;
            for (int j = 0; j < 64; j++) sum += sample_f[j] * row[j];
            features[n_stat + d] = sum;
        }

        /* Normalize */
        for (int f = 0; f < n_features; f++) {
            features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        }

        /* Linear classifier */
        for (int c = 0; c < n_classes; c++) {
            float sum = biases[c];
            for (int f = 0; f < n_features; f++) {
                sum += features[f] * weights[(long)f * n_classes + c];
            }
            scores[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < n_classes; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(sample_f);
    free(scores);
    free(features);
    if (x) free(x);
    free(wb);
    return 0;
}
```