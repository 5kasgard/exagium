```hypothesis
Family: label-gnb (Gaussian Naive Bayes). Each class models each pixel as independent Gaussian; priors from class frequencies. 
Training is deterministic (just moments), inference is O(C*d) with ~640 logf calls per item, far cheaper than MLP. 
If dev accuracy does not exceed label-linear (0.9613), the independence assumption is too strong for these pixels.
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    counts = np.bincount(y, minlength=C).astype(np.float64)
    priors = counts / counts.sum()
    means = np.zeros((C, d), dtype=np.float64)
    vars = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) > 0:
            means[c] = Xc.mean(axis=0)
            vars[c] = Xc.var(axis=0)
        else:
            means[c] = 0.0
            vars[c] = 1.0
    eps = 1e-9
    vars += eps
    MAGIC = 0x474E424C
    out = struct.pack("<3i", MAGIC, d, C)
    out += priors.astype(np.float32).tobytes()
    out += means.astype(np.float32).tobytes()
    out += vars.astype(np.float32).tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x474E424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * C * (1 + 2L * d);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *priors = (const float *)(hd + 3);
    const float *means = priors + C;
    const float *vars = means + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const float LOG_2PI = 1.8378770664093453f;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_logp = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float logp = logf(priors[c]);
            const float *mc = means + (long)c * d;
            const float *vc = vars + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                float var = vc[j];
                logp += -0.5f * (LOG_2PI + logf(var)) - 0.5f * diff * diff / var;
            }
            if (logp > best_logp) {
                best_logp = logp;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```