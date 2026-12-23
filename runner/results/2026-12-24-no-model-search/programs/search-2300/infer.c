/* Found by a search that calls no language model: SSE2 byte features, then boosted oblivious trees read from weights.bin.
 * ./infer weights.bin in.rec N : each input record is 64 bytes, each output record is one byte (1 = anomaly). */
#include <emmintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define D 3
#define T 64
#define LD(o) _mm_loadu_si128((const __m128i *)(r + (o)))
#define ABSD(a, b) _mm_or_si128(_mm_subs_epu8(a, b), _mm_subs_epu8(b, a))
#define MX _mm_max_epu8
#define SAD(v) _mm_sad_epu8(v, _mm_setzero_si128())

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

/* eight maxima at once: interleave and take the larger half, three times, then fold */
static inline void max8(uint16_t *f, __m128i a, __m128i b, __m128i c, __m128i d, __m128i e, __m128i g, __m128i h, __m128i i) {
    a = MX(_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)); c = MX(_mm_unpacklo_epi8(c, d), _mm_unpackhi_epi8(c, d));
    e = MX(_mm_unpacklo_epi8(e, g), _mm_unpackhi_epi8(e, g)); h = MX(_mm_unpacklo_epi8(h, i), _mm_unpackhi_epi8(h, i));
    a = MX(_mm_unpacklo_epi16(a, c), _mm_unpackhi_epi16(a, c)); e = MX(_mm_unpacklo_epi16(e, h), _mm_unpackhi_epi16(e, h));
    a = MX(_mm_unpacklo_epi32(a, e), _mm_unpackhi_epi32(a, e)); a = MX(a, _mm_srli_si128(a, 8));
    _mm_storeu_si128((__m128i *)f, _mm_unpacklo_epi8(a, _mm_setzero_si128()));
}

/* four sums at once from their psadbw halves */
static inline __m128i sum4(__m128i a, __m128i b, __m128i c, __m128i d) {
    return _mm_madd_epi16(_mm_packs_epi32(_mm_packs_epi32(a, b), _mm_packs_epi32(c, d)), _mm_set1_epi16(1));
}

static inline void features(const unsigned char *r, uint16_t *f) {
    const __m128i z = _mm_setzero_si128(); (void)z;
    const __m128i x0_0 = LD(0);
    const __m128i x0_1 = LD(16);
    const __m128i x0_2 = LD(32);
    const __m128i x0_3 = LD(48);
    const __m128i d3_0 = ABSD(LD(0), LD(3));
    const __m128i d3_1 = ABSD(LD(16), LD(19));
    const __m128i d3_2 = ABSD(LD(32), LD(35));
    const __m128i d3_3 = ABSD(LD(45), LD(48));
    const __m128i d4_1 = ABSD(LD(16), LD(20));
    const __m128i d10_2 = ABSD(LD(32), LD(42));
    const __m128i d10_3 = ABSD(LD(38), LD(48));
    const __m128i d11_2 = ABSD(LD(32), LD(43));
    const __m128i d11_3 = ABSD(LD(37), LD(48));
    const __m128i d14_3 = ABSD(LD(34), LD(48));
    const __m128i d18_0 = ABSD(LD(0), LD(18));
    const __m128i d18_1 = ABSD(LD(16), LD(34));
    const __m128i d18_2 = ABSD(LD(30), LD(48));
    const __m128i d20_1 = ABSD(LD(16), LD(36));
    const __m128i d20_2 = ABSD(LD(28), LD(48));
    max8(f + 0, MX(MX(MX(x0_0, x0_1), x0_2), x0_3), MX(MX(MX(d3_0, d3_1), d3_2), d3_3), d4_1, MX(d10_2, d10_3), MX(d11_2, d11_3), d14_3, MX(MX(d18_0, d18_1), d18_2), MX(d20_1, d20_2));
    const __m128i d22_0 = ABSD(LD(0), LD(22));
    const __m128i d22_1 = ABSD(LD(16), LD(38));
    const __m128i d22_2 = ABSD(LD(26), LD(48));
    const __m128i d24_0 = ABSD(LD(0), LD(24));
    const __m128i d24_1 = ABSD(LD(16), LD(40));
    const __m128i d24_2 = ABSD(LD(24), LD(48));
    const __m128i c1_0 = ABSD(_mm_avg_epu8(LD(0), LD(2)), LD(1));
    const __m128i c1_1 = ABSD(_mm_avg_epu8(LD(16), LD(18)), LD(17));
    const __m128i c1_2 = ABSD(_mm_avg_epu8(LD(32), LD(34)), LD(33));
    const __m128i c1_3 = ABSD(_mm_avg_epu8(LD(46), LD(48)), LD(47));
    const __m128i c5_1 = ABSD(_mm_avg_epu8(LD(16), LD(26)), LD(21));
    const __m128i c12_2 = ABSD(_mm_avg_epu8(LD(24), LD(48)), LD(36));
    const __m128i m6_2 = _mm_min_epu8(ABSD(LD(32), LD(38)), ABSD(LD(38), LD(44)));
    max8(f + 8, MX(d22_0, d22_1), MX(d22_1, d22_2), d22_2, MX(MX(d24_0, d24_1), d24_2), MX(MX(MX(c1_0, c1_1), c1_2), c1_3), c5_1, c12_2, m6_2);
    const __m128i m6_3 = _mm_min_epu8(ABSD(LD(36), LD(42)), ABSD(LD(42), LD(48)));
    const __m128i w4_0 = _mm_subs_epu8(LD(0), LD(4));
    max8(f + 16, m6_3, w4_0, z, z, z, z, z, z);
    const __m128i d4_3 = ABSD(LD(44), LD(48));
    const __m128i d10_0 = ABSD(LD(0), LD(10));
    const __m128i d16_0 = ABSD(LD(0), LD(16));
    const __m128i d16_1 = ABSD(LD(16), LD(32));
    _mm_storeu_si128((__m128i *)(f + 24), _mm_packs_epi32(sum4(_mm_add_epi32(_mm_add_epi32(_mm_add_epi32(SAD(x0_0), SAD(x0_1)), SAD(x0_2)), SAD(x0_3)), SAD(x0_3), SAD(d3_0), SAD(d4_3)), sum4(SAD(d10_0), SAD(d16_0), SAD(d16_1), _mm_add_epi32(_mm_add_epi32(SAD(d22_0), SAD(d22_1)), SAD(d22_2)))));
    const __m128i c2_3 = ABSD(_mm_avg_epu8(LD(44), LD(48)), LD(46));
    const __m128i c5_2 = ABSD(_mm_avg_epu8(LD(32), LD(42)), LD(37));
    const __m128i c5_3 = ABSD(_mm_avg_epu8(LD(38), LD(48)), LD(43));
    const __m128i m2_0 = _mm_min_epu8(ABSD(LD(0), LD(2)), ABSD(LD(2), LD(4)));
    const __m128i m6_1 = _mm_min_epu8(ABSD(LD(16), LD(22)), ABSD(LD(22), LD(28)));
    const __m128i m8_0 = _mm_min_epu8(ABSD(LD(0), LD(8)), ABSD(LD(8), LD(16)));
    const __m128i u4_0 = _mm_subs_epu8(LD(4), LD(0));
    const __m128i u4_1 = _mm_subs_epu8(LD(20), LD(16));
    const __m128i u4_2 = _mm_subs_epu8(LD(36), LD(32));
    const __m128i u4_3 = _mm_subs_epu8(LD(48), LD(44));
    _mm_storeu_si128((__m128i *)(f + 32), _mm_packs_epi32(sum4(SAD(c2_3), _mm_add_epi32(SAD(c5_2), SAD(c5_3)), SAD(m2_0), SAD(m6_1)), sum4(SAD(m6_3), SAD(m8_0), _mm_add_epi32(_mm_add_epi32(_mm_add_epi32(SAD(u4_0), SAD(u4_1)), SAD(u4_2)), SAD(u4_3)), z)));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    const unsigned char *w = slurp(argv[1], &nw);
    const long nf = (long)D * T, o1 = 16 + ((nf + 3) & ~3L), o2 = o1 + 2 * nf;
    int32_t hd[4];
    if (nw != o2 + 2L * T * (1 << D)) { fprintf(stderr, "bad weights size\n"); return 3; }
    memcpy(hd, w, 16);
    if (hd[0] != 0x31454D4E || hd[1] != D || hd[2] != T) { fprintf(stderr, "bad weights\n"); return 3; }
    for (long i = 0; i < nf; i++) if (w[16 + i] >= 40) { fprintf(stderr, "bad feature\n"); return 3; }
    const unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *out = malloc(N ? 5 * N : 1);
    if (N > (nx / 68)) { fprintf(stderr, "truncated input\n"); return 3; }
    uint16_t f[40];
    for (long i = 0; i < N; i++, pos += 68) {
        uint32_t k; memcpy(&k, x + pos, 4);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos + 4, f);
        const unsigned char *a = w + 16; const uint16_t *th = (const uint16_t *)(w + o1); const int16_t *lf = (const int16_t *)(w + o2);
        int32_t s = hd[3];
        for (int t = 0; t < T; t++, a += D, th += D, lf += 1 << D) s += lf[(f[a[0]] > th[0]) | (f[a[1]] > th[1]) << 1 | (f[a[2]] > th[2]) << 2];
        const uint32_t one = 1; memcpy(out + 5 * i, &one, 4); out[5 * i + 4] = s > 0;
    }
    if (N) fwrite(out, 1, 5 * N, stdout);
    return 0;
}
