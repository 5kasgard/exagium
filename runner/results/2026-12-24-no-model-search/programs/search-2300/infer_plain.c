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

static inline int ab(int v) { return v < 0 ? -v : v; }
static inline void features(const unsigned char *r, uint16_t *f) {
    int x0_0_sum = 0, x0_0_max = 0, x0_0_min = 255; for (int t = 0; t < 16; t++) { int v = r[t]; x0_0_sum += v; if (v > x0_0_max) x0_0_max = v; } (void)x0_0_sum; (void)x0_0_max; (void)x0_0_min;
    int x0_1_sum = 0, x0_1_max = 0, x0_1_min = 255; for (int t = 16; t < 32; t++) { int v = r[t]; x0_1_sum += v; if (v > x0_1_max) x0_1_max = v; } (void)x0_1_sum; (void)x0_1_max; (void)x0_1_min;
    int x0_2_sum = 0, x0_2_max = 0, x0_2_min = 255; for (int t = 32; t < 48; t++) { int v = r[t]; x0_2_sum += v; if (v > x0_2_max) x0_2_max = v; } (void)x0_2_sum; (void)x0_2_max; (void)x0_2_min;
    int x0_3_sum = 0, x0_3_max = 0, x0_3_min = 255; for (int t = 48; t < 64; t++) { int v = r[t]; x0_3_sum += v; if (v > x0_3_max) x0_3_max = v; } (void)x0_3_sum; (void)x0_3_max; (void)x0_3_min;
    int D3_0_sum = 0, D3_0_max = 0, D3_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+3] - r[t]); D3_0_sum += v; if (v > D3_0_max) D3_0_max = v; } (void)D3_0_sum; (void)D3_0_max; (void)D3_0_min;
    int D3_1_sum = 0, D3_1_max = 0, D3_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+3] - r[t]); if (v > D3_1_max) D3_1_max = v; } (void)D3_1_sum; (void)D3_1_max; (void)D3_1_min;
    int D3_2_sum = 0, D3_2_max = 0, D3_2_min = 255; for (int t = 32; t < 48; t++) { int v = ab(r[t+3] - r[t]); if (v > D3_2_max) D3_2_max = v; } (void)D3_2_sum; (void)D3_2_max; (void)D3_2_min;
    int D3_3_sum = 0, D3_3_max = 0, D3_3_min = 255; for (int t = 45; t < 61; t++) { int v = ab(r[t+3] - r[t]); if (v > D3_3_max) D3_3_max = v; } (void)D3_3_sum; (void)D3_3_max; (void)D3_3_min;
    int D4_1_sum = 0, D4_1_max = 0, D4_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+4] - r[t]); if (v > D4_1_max) D4_1_max = v; } (void)D4_1_sum; (void)D4_1_max; (void)D4_1_min;
    int D4_3_sum = 0, D4_3_max = 0, D4_3_min = 255; for (int t = 44; t < 60; t++) { int v = ab(r[t+4] - r[t]); D4_3_sum += v; } (void)D4_3_sum; (void)D4_3_max; (void)D4_3_min;
    int D10_2_sum = 0, D10_2_max = 0, D10_2_min = 255; for (int t = 32; t < 48; t++) { int v = ab(r[t+10] - r[t]); if (v > D10_2_max) D10_2_max = v; } (void)D10_2_sum; (void)D10_2_max; (void)D10_2_min;
    int D10_3_sum = 0, D10_3_max = 0, D10_3_min = 255; for (int t = 38; t < 54; t++) { int v = ab(r[t+10] - r[t]); if (v > D10_3_max) D10_3_max = v; } (void)D10_3_sum; (void)D10_3_max; (void)D10_3_min;
    int D10_0_sum = 0, D10_0_max = 0, D10_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+10] - r[t]); D10_0_sum += v; } (void)D10_0_sum; (void)D10_0_max; (void)D10_0_min;
    int D11_2_sum = 0, D11_2_max = 0, D11_2_min = 255; for (int t = 32; t < 48; t++) { int v = ab(r[t+11] - r[t]); if (v > D11_2_max) D11_2_max = v; } (void)D11_2_sum; (void)D11_2_max; (void)D11_2_min;
    int D11_3_sum = 0, D11_3_max = 0, D11_3_min = 255; for (int t = 37; t < 53; t++) { int v = ab(r[t+11] - r[t]); if (v > D11_3_max) D11_3_max = v; } (void)D11_3_sum; (void)D11_3_max; (void)D11_3_min;
    int D14_3_sum = 0, D14_3_max = 0, D14_3_min = 255; for (int t = 34; t < 50; t++) { int v = ab(r[t+14] - r[t]); if (v > D14_3_max) D14_3_max = v; } (void)D14_3_sum; (void)D14_3_max; (void)D14_3_min;
    int D16_0_sum = 0, D16_0_max = 0, D16_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+16] - r[t]); D16_0_sum += v; } (void)D16_0_sum; (void)D16_0_max; (void)D16_0_min;
    int D16_1_sum = 0, D16_1_max = 0, D16_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+16] - r[t]); D16_1_sum += v; } (void)D16_1_sum; (void)D16_1_max; (void)D16_1_min;
    int D18_0_sum = 0, D18_0_max = 0, D18_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+18] - r[t]); if (v > D18_0_max) D18_0_max = v; } (void)D18_0_sum; (void)D18_0_max; (void)D18_0_min;
    int D18_1_sum = 0, D18_1_max = 0, D18_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+18] - r[t]); if (v > D18_1_max) D18_1_max = v; } (void)D18_1_sum; (void)D18_1_max; (void)D18_1_min;
    int D18_2_sum = 0, D18_2_max = 0, D18_2_min = 255; for (int t = 30; t < 46; t++) { int v = ab(r[t+18] - r[t]); if (v > D18_2_max) D18_2_max = v; } (void)D18_2_sum; (void)D18_2_max; (void)D18_2_min;
    int D20_1_sum = 0, D20_1_max = 0, D20_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+20] - r[t]); if (v > D20_1_max) D20_1_max = v; } (void)D20_1_sum; (void)D20_1_max; (void)D20_1_min;
    int D20_2_sum = 0, D20_2_max = 0, D20_2_min = 255; for (int t = 28; t < 44; t++) { int v = ab(r[t+20] - r[t]); if (v > D20_2_max) D20_2_max = v; } (void)D20_2_sum; (void)D20_2_max; (void)D20_2_min;
    int D22_0_sum = 0, D22_0_max = 0, D22_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+22] - r[t]); D22_0_sum += v; if (v > D22_0_max) D22_0_max = v; } (void)D22_0_sum; (void)D22_0_max; (void)D22_0_min;
    int D22_1_sum = 0, D22_1_max = 0, D22_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+22] - r[t]); D22_1_sum += v; if (v > D22_1_max) D22_1_max = v; } (void)D22_1_sum; (void)D22_1_max; (void)D22_1_min;
    int D22_2_sum = 0, D22_2_max = 0, D22_2_min = 255; for (int t = 26; t < 42; t++) { int v = ab(r[t+22] - r[t]); D22_2_sum += v; if (v > D22_2_max) D22_2_max = v; } (void)D22_2_sum; (void)D22_2_max; (void)D22_2_min;
    int D24_0_sum = 0, D24_0_max = 0, D24_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(r[t+24] - r[t]); if (v > D24_0_max) D24_0_max = v; } (void)D24_0_sum; (void)D24_0_max; (void)D24_0_min;
    int D24_1_sum = 0, D24_1_max = 0, D24_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(r[t+24] - r[t]); if (v > D24_1_max) D24_1_max = v; } (void)D24_1_sum; (void)D24_1_max; (void)D24_1_min;
    int D24_2_sum = 0, D24_2_max = 0, D24_2_min = 255; for (int t = 24; t < 40; t++) { int v = ab(r[t+24] - r[t]); if (v > D24_2_max) D24_2_max = v; } (void)D24_2_sum; (void)D24_2_max; (void)D24_2_min;
    int C1_0_sum = 0, C1_0_max = 0, C1_0_min = 255; for (int t = 0; t < 16; t++) { int v = ab(((r[t] + r[t+2] + 1) >> 1) - r[t+1]); if (v > C1_0_max) C1_0_max = v; } (void)C1_0_sum; (void)C1_0_max; (void)C1_0_min;
    int C1_1_sum = 0, C1_1_max = 0, C1_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(((r[t] + r[t+2] + 1) >> 1) - r[t+1]); if (v > C1_1_max) C1_1_max = v; } (void)C1_1_sum; (void)C1_1_max; (void)C1_1_min;
    int C1_2_sum = 0, C1_2_max = 0, C1_2_min = 255; for (int t = 32; t < 48; t++) { int v = ab(((r[t] + r[t+2] + 1) >> 1) - r[t+1]); if (v > C1_2_max) C1_2_max = v; } (void)C1_2_sum; (void)C1_2_max; (void)C1_2_min;
    int C1_3_sum = 0, C1_3_max = 0, C1_3_min = 255; for (int t = 46; t < 62; t++) { int v = ab(((r[t] + r[t+2] + 1) >> 1) - r[t+1]); if (v > C1_3_max) C1_3_max = v; } (void)C1_3_sum; (void)C1_3_max; (void)C1_3_min;
    int C2_3_sum = 0, C2_3_max = 0, C2_3_min = 255; for (int t = 44; t < 60; t++) { int v = ab(((r[t] + r[t+4] + 1) >> 1) - r[t+2]); C2_3_sum += v; } (void)C2_3_sum; (void)C2_3_max; (void)C2_3_min;
    int C5_1_sum = 0, C5_1_max = 0, C5_1_min = 255; for (int t = 16; t < 32; t++) { int v = ab(((r[t] + r[t+10] + 1) >> 1) - r[t+5]); if (v > C5_1_max) C5_1_max = v; } (void)C5_1_sum; (void)C5_1_max; (void)C5_1_min;
    int C5_2_sum = 0, C5_2_max = 0, C5_2_min = 255; for (int t = 32; t < 48; t++) { int v = ab(((r[t] + r[t+10] + 1) >> 1) - r[t+5]); C5_2_sum += v; } (void)C5_2_sum; (void)C5_2_max; (void)C5_2_min;
    int C5_3_sum = 0, C5_3_max = 0, C5_3_min = 255; for (int t = 38; t < 54; t++) { int v = ab(((r[t] + r[t+10] + 1) >> 1) - r[t+5]); C5_3_sum += v; } (void)C5_3_sum; (void)C5_3_max; (void)C5_3_min;
    int C12_2_sum = 0, C12_2_max = 0, C12_2_min = 255; for (int t = 24; t < 40; t++) { int v = ab(((r[t] + r[t+24] + 1) >> 1) - r[t+12]); if (v > C12_2_max) C12_2_max = v; } (void)C12_2_sum; (void)C12_2_max; (void)C12_2_min;
    int M2_0_sum = 0, M2_0_max = 0, M2_0_min = 255; for (int t = 0; t < 16; t++) { int v = (ab(r[t+2] - r[t]) < ab(r[t+4] - r[t+2]) ? ab(r[t+2] - r[t]) : ab(r[t+4] - r[t+2])); M2_0_sum += v; } (void)M2_0_sum; (void)M2_0_max; (void)M2_0_min;
    int M6_2_sum = 0, M6_2_max = 0, M6_2_min = 255; for (int t = 32; t < 48; t++) { int v = (ab(r[t+6] - r[t]) < ab(r[t+12] - r[t+6]) ? ab(r[t+6] - r[t]) : ab(r[t+12] - r[t+6])); if (v > M6_2_max) M6_2_max = v; } (void)M6_2_sum; (void)M6_2_max; (void)M6_2_min;
    int M6_3_sum = 0, M6_3_max = 0, M6_3_min = 255; for (int t = 36; t < 52; t++) { int v = (ab(r[t+6] - r[t]) < ab(r[t+12] - r[t+6]) ? ab(r[t+6] - r[t]) : ab(r[t+12] - r[t+6])); M6_3_sum += v; if (v > M6_3_max) M6_3_max = v; } (void)M6_3_sum; (void)M6_3_max; (void)M6_3_min;
    int M6_1_sum = 0, M6_1_max = 0, M6_1_min = 255; for (int t = 16; t < 32; t++) { int v = (ab(r[t+6] - r[t]) < ab(r[t+12] - r[t+6]) ? ab(r[t+6] - r[t]) : ab(r[t+12] - r[t+6])); M6_1_sum += v; } (void)M6_1_sum; (void)M6_1_max; (void)M6_1_min;
    int M8_0_sum = 0, M8_0_max = 0, M8_0_min = 255; for (int t = 0; t < 16; t++) { int v = (ab(r[t+8] - r[t]) < ab(r[t+16] - r[t+8]) ? ab(r[t+8] - r[t]) : ab(r[t+16] - r[t+8])); M8_0_sum += v; } (void)M8_0_sum; (void)M8_0_max; (void)M8_0_min;
    int U4_0_sum = 0, U4_0_max = 0, U4_0_min = 255; for (int t = 0; t < 16; t++) { int v = (r[t+4] > r[t] ? r[t+4] - r[t] : 0); U4_0_sum += v; } (void)U4_0_sum; (void)U4_0_max; (void)U4_0_min;
    int U4_1_sum = 0, U4_1_max = 0, U4_1_min = 255; for (int t = 16; t < 32; t++) { int v = (r[t+4] > r[t] ? r[t+4] - r[t] : 0); U4_1_sum += v; } (void)U4_1_sum; (void)U4_1_max; (void)U4_1_min;
    int U4_2_sum = 0, U4_2_max = 0, U4_2_min = 255; for (int t = 32; t < 48; t++) { int v = (r[t+4] > r[t] ? r[t+4] - r[t] : 0); U4_2_sum += v; } (void)U4_2_sum; (void)U4_2_max; (void)U4_2_min;
    int U4_3_sum = 0, U4_3_max = 0, U4_3_min = 255; for (int t = 44; t < 60; t++) { int v = (r[t+4] > r[t] ? r[t+4] - r[t] : 0); U4_3_sum += v; } (void)U4_3_sum; (void)U4_3_max; (void)U4_3_min;
    int W4_0_sum = 0, W4_0_max = 0, W4_0_min = 255; for (int t = 0; t < 16; t++) { int v = (r[t] > r[t+4] ? r[t] - r[t+4] : 0); if (v > W4_0_max) W4_0_max = v; } (void)W4_0_sum; (void)W4_0_max; (void)W4_0_min;
    f[0] = (((x0_0_max > x0_1_max ? x0_0_max : x0_1_max) > x0_2_max ? (x0_0_max > x0_1_max ? x0_0_max : x0_1_max) : x0_2_max) > x0_3_max ? ((x0_0_max > x0_1_max ? x0_0_max : x0_1_max) > x0_2_max ? (x0_0_max > x0_1_max ? x0_0_max : x0_1_max) : x0_2_max) : x0_3_max);
    f[24] = (((x0_0_sum + x0_1_sum) + x0_2_sum) + x0_3_sum);
    f[25] = x0_3_sum;
    f[1] = (((D3_0_max > D3_1_max ? D3_0_max : D3_1_max) > D3_2_max ? (D3_0_max > D3_1_max ? D3_0_max : D3_1_max) : D3_2_max) > D3_3_max ? ((D3_0_max > D3_1_max ? D3_0_max : D3_1_max) > D3_2_max ? (D3_0_max > D3_1_max ? D3_0_max : D3_1_max) : D3_2_max) : D3_3_max);
    f[26] = D3_0_sum;
    f[2] = D4_1_max;
    f[27] = D4_3_sum;
    f[3] = (D10_2_max > D10_3_max ? D10_2_max : D10_3_max);
    f[28] = D10_0_sum;
    f[4] = (D11_2_max > D11_3_max ? D11_2_max : D11_3_max);
    f[5] = D14_3_max;
    f[29] = D16_0_sum;
    f[30] = D16_1_sum;
    f[6] = ((D18_0_max > D18_1_max ? D18_0_max : D18_1_max) > D18_2_max ? (D18_0_max > D18_1_max ? D18_0_max : D18_1_max) : D18_2_max);
    f[7] = (D20_1_max > D20_2_max ? D20_1_max : D20_2_max);
    f[8] = (D22_0_max > D22_1_max ? D22_0_max : D22_1_max);
    f[9] = (D22_1_max > D22_2_max ? D22_1_max : D22_2_max);
    f[10] = D22_2_max;
    f[31] = ((D22_0_sum + D22_1_sum) + D22_2_sum);
    f[11] = ((D24_0_max > D24_1_max ? D24_0_max : D24_1_max) > D24_2_max ? (D24_0_max > D24_1_max ? D24_0_max : D24_1_max) : D24_2_max);
    f[12] = (((C1_0_max > C1_1_max ? C1_0_max : C1_1_max) > C1_2_max ? (C1_0_max > C1_1_max ? C1_0_max : C1_1_max) : C1_2_max) > C1_3_max ? ((C1_0_max > C1_1_max ? C1_0_max : C1_1_max) > C1_2_max ? (C1_0_max > C1_1_max ? C1_0_max : C1_1_max) : C1_2_max) : C1_3_max);
    f[32] = C2_3_sum;
    f[13] = C5_1_max;
    f[33] = (C5_2_sum + C5_3_sum);
    f[14] = C12_2_max;
    f[34] = M2_0_sum;
    f[15] = M6_2_max;
    f[16] = M6_3_max;
    f[35] = M6_1_sum;
    f[36] = M6_3_sum;
    f[37] = M8_0_sum;
    f[38] = (((U4_0_sum + U4_1_sum) + U4_2_sum) + U4_3_sum);
    f[17] = W4_0_max;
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
