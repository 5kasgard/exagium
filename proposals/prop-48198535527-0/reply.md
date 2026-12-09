```hypothesis
Family: label-gnb (Gaussian Naive Bayes). The 64 ordinal pixel counts (0–16) are modeled as independent Gaussians per class. GNB is generative, extremely fast at inference (O(d·C) per item), and has no learned hyperparameters beyond a fixed variance floor. It should match or exceed label-linear’s 0.9613 accuracy on optdigits while using fewer instructions per item. If dev accuracy falls below 0.96, the independence assumption is too naive for this dataset.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xf = X.astype(np.float32)           # raw pixel counts 0..16
    # per-class statistics
    log_prior = np.zeros(C, np.float32)
    mean = np.zeros((C, d), np.float32)
    var = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        log_prior[c] = np.log(cnt / n)
        xc = Xf[mask]
        mean[c] = xc.mean(axis=0)
        var[c] = xc.var(axis=0) + 1e-9  # floor to avoid division by zero
    # write weights.bin
    magic = 0x474E4231  # "GNB1"
    out = struct.pack("<3i", magic, d, C)
    out += log_prior.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += var.astype("<f4").tobytes()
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
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x474E4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = wb[4] | wb[5]<<8 | wb[6]<<16 | wb[7]<<24;
    int32_t C = wb[8] | wb[9]<<8 | wb[10]<<16 | wb[11]<<24;
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)C * 4 + (size_t)C * d * 4 * 2;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *log_prior = (const float *)(wb + 12);
    const float *mean = log_prior + C;
    const float *var = mean + (size_t)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    const float log2pi = logf(2.0f * 3.14159265358979323846f);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float s = log_prior[c];
            const float *mc = mean + (size_t)c * d;
            const float *vc = var + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                s += -0.5f * (log2pi + logf(vc[j]) + diff * diff / vc[j]);
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```