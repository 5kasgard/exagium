```hypothesis
label-gnb: Gaussian Naive Bayes with per-class per-feature mean/variance. Generative model suits pixel-count data (ordinal 0..16) where features are roughly conditionally independent given class. Extremely fast inference (O(d*C) with small constant), no hyperparameters beyond fixed variance smoothing. Should exceed label-linear's 0.9613 on optdigits; if it falls short, the conditional independence assumption is too crude for this task.
```
```python
"""label-gnb: Gaussian Naive Bayes for fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed not needed), single thread, stdlib+numpy only.
Weights: magic 0x474E4231, int32 d, C; float32 log_prior[C], mean[C][d], inv_var[C][d], log_var[C][d]."""
import json, struct, sys
import numpy as np

VAR_SMOOTH = 1e-6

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
    d, C = X.shape[1], card["classes"]
    Xf = X.astype(np.float32)
    log_prior = np.zeros(C, np.float32)
    mean = np.zeros((C, d), np.float32)
    inv_var = np.zeros((C, d), np.float32)
    log_var = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        log_prior[c] = np.log(n_c / len(y))
        Xc = Xf[mask]
        mean[c] = Xc.mean(axis=0)
        var = Xc.var(axis=0) + VAR_SMOOTH
        inv_var[c] = 1.0 / var
        log_var[c] = np.log(var)
    magic = 0x474E4231  # 'GNB1'
    out = struct.pack("<3i", magic, d, C)
    out += log_prior.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += inv_var.astype("<f4").tobytes()
    out += log_var.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-gnb infer: ./infer weights.bin in.rec N
 * Gaussian Naive Bayes. Input record: d bytes (ordinal 0..255). Output: 1 byte class index. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x474E4231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 12 + (size_t)C * (1 + 3 * d) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(wb + 12);
    const float *mean = log_prior + C;
    const float *inv_var = mean + (size_t)C * d;
    const float *log_var = inv_var + (size_t)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float s = log_prior[c];
            const float *mc = mean + (size_t)c * d;
            const float *ivc = inv_var + (size_t)c * d;
            const float *lvc = log_var + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                s -= 0.5f * (lvc[j] + diff * diff * ivc[j]);
            }
            score[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```