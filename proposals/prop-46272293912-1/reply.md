```hypothesis
Family: label-gnb (Gaussian Naive Bayes with diagonal covariance). Uses the same per-byte ordinal z-scored encoding as label-linear. Trains by computing class-conditional means and variances; no hyperparameters, fully deterministic. Inference computes log-likelihood per class and picks max. Expected to match or beat label-linear (0.961) because generative modeling can capture per-class variance structure. If dev accuracy is below 0.95, the family is not competitive here.
```

```python
"""label-gnb: Gaussian Naive Bayes with diagonal covariance for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: per-byte ordinal z-scored (mean/std from train), categorical one-hot over training values.
Exported weights: magic 0x474E4231, d, C, k; int32 dims[d]; float32 enc[d][256][dim_j]; float32 prior[C]; float32 mean[C][k]; float32 var[C][k] (var >= 1e-9)."""
import json, struct, sys
import numpy as np

SEED = 1
EPS = 1e-9

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd).astype(np.float32)[:, None]  # (256,1)
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            dims.append(len(vals))
        enc.append(E)
    k = sum(dims)

    # Build encoded matrix Z (n, k)
    Z_parts = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    n = Z.shape[0]

    # Compute class statistics
    prior = np.zeros(C, np.float32)
    mean = np.zeros((C, k), np.float32)
    var = np.zeros((C, k), np.float32)
    for c in range(C):
        mask = (y == c)
        Zc = Z[mask]
        cnt = Zc.shape[0]
        prior[c] = cnt / n
        mean[c] = Zc.mean(axis=0)
        var[c] = Zc.var(axis=0) + EPS

    # Write weights.bin
    dims_arr = np.array(dims, dtype=np.int32)
    # Flatten encoding tables: for each j, 256 * dims[j] floats
    enc_flat = np.concatenate([E.ravel() for E in enc]).astype(np.float32)
    prior_f = prior.astype(np.float32)
    mean_f = mean.astype(np.float32).ravel()
    var_f = var.astype(np.float32).ravel()

    magic = 0x474E4231  # 'GNB1'
    hdr = struct.pack("<4i", magic, d, C, k)
    dims_bytes = dims_arr.tobytes()
    out = hdr + dims_bytes + enc_flat.tobytes() + prior_f.tobytes() + mean_f.tobytes() + var_f.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gnb: Gaussian Naive Bayes inference.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax log-likelihood). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x474E4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (d < 1 || C < 1 || C > 256 || k < 1) { fprintf(stderr, "bad header dims\n"); return 3; }

    int32_t *dims = hd + 4;
    long dims_bytes = 4L * d;
    const float *enc = (const float *)(wb + 16 + dims_bytes);
    long enc_floats = 0;
    for (int j = 0; j < d; j++) enc_floats += 256L * dims[j];
    long enc_bytes = 4L * enc_floats;
    const float *prior = enc + enc_floats;
    const float *mean = prior + C;
    const float *var = mean + (long)C * k;

    long expected = 16 + dims_bytes + enc_bytes + 4L * (C + 2L * C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * k);
    double *logprob = malloc(sizeof(double) * C);
    const double LOG2PI = log(2.0 * M_PI);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        // Encode input into z
        int zidx = 0;
        for (int j = 0; j < d; j++) {
            int dim = dims[j];
            const float *table = enc + (long)j * 256 * dim;
            const float *row = table + (long)xi[j] * dim;
            for (int f = 0; f < dim; f++) z[zidx++] = row[f];
        }

        // Compute log-likelihood per class
        for (int c = 0; c < C; c++) {
            double lp = log(prior[c]);
            const float *mc = mean + (long)c * k;
            const float *vc = var + (long)c * k;
            for (int f = 0; f < k; f++) {
                double diff = z[f] - mc[f];
                lp += -0.5 * (LOG2PI + log(vc[f]) + diff * diff / vc[f]);
            }
            logprob[c] = lp;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logprob[c] > logprob[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```