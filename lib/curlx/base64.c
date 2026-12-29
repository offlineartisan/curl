/***************************************************************************
 *                                  _   _ ____  _
 *  Project                     ___| | | |  _ \| |
 *                             / __| | | | |_) | |
 *                            | (__| |_| |  _ <| |___
 *                             \___|\___/|_| \_\_____|
 *
 * Copyright (C) Daniel Stenberg, <daniel@haxx.se>, et al.
 *
 * This software is licensed as described in the file COPYING, which
 * you should have received as part of this distribution. The terms
 * are also available at https://curl.se/docs/copyright.html.
 *
 * You may opt to use, copy, modify, merge, publish, distribute and/or sell
 * copies of the Software, and permit persons to whom the Software is
 * furnished to do so, under the terms of the COPYING file.
 *
 * This software is distributed on an "AS IS" basis, WITHOUT WARRANTY OF ANY
 * KIND, either express or implied.
 *
 * SPDX-License-Identifier: curl
 *
 ***************************************************************************/

/* Base64 encoding/decoding */

#include "curl_setup.h"

#include "curlx/base64.h"

#if defined(__x86_64__) && \
  ((defined(__GNUC__) && (__GNUC__ >= 5)) || \
   (defined(__clang__) && (__clang_major__ >= 4))) && \
  !defined(__INTEL_COMPILER) && !defined(CURL_DISABLE_SIMD)
#define CURL_BASE64_X86_SIMD 1
#include <immintrin.h>
#ifndef __AVX2__
#include <cpuid.h>
#endif
#elif defined(__aarch64__) && defined(__ARM_NEON) && \
  !defined(__AARCH64EB__) && !defined(CURL_DISABLE_SIMD)
#define CURL_BASE64_NEON_SIMD 1
#include <arm_neon.h>
#endif

/* ---- Base64 Encoding/Decoding Table --- */
const char curlx_base64encdec[] =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/* The Base 64 encoding with a URL and filename safe alphabet, RFC 4648
   section 5 */
static const char base64url[] =
  "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

static const unsigned char decodetable[256] = {
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 62,   0xff, 0xff, 0xff, 63,
  52,   53,   54,   55,   56,   57,   58,   59,
  60,   61,   0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0,    1,    2,    3,    4,    5,    6,
  7,    8,    9,    10,   11,   12,   13,   14,
  15,   16,   17,   18,   19,   20,   21,   22,
  23,   24,   25,   0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 26,   27,   28,   29,   30,   31,   32,
  33,   34,   35,   36,   37,   38,   39,   40,
  41,   42,   43,   44,   45,   46,   47,   48,
  49,   50,   51,   0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
  0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff
};

#ifdef CURL_BASE64_X86_SIMD

#ifndef __AVX2__
#define BASE64_X86_INIT  1u
#define BASE64_X86_SSSE3 2u
#define BASE64_X86_AVX2  4u

static unsigned int base64_x86_caps(void)
{
  static unsigned int cached = 0;
  unsigned int caps = __atomic_load_n(&cached, __ATOMIC_RELAXED);

  if(!caps) {
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    unsigned int max_leaf = __get_cpuid_max(0, NULL);

    caps = BASE64_X86_INIT;
    if(max_leaf >= 1) {
      __cpuid(1, eax, ebx, ecx, edx);
      if(ecx & (1u << 9)) /* SSSE3 */
        caps |= BASE64_X86_SSSE3;
      if((ecx & (1u << 27)) && (ecx & (1u << 28)) && max_leaf >= 7) {
        /* OSXSAVE + AVX present; verify OS saves XMM and YMM state */
        unsigned int xcr0_lo = 0;
        unsigned int xcr0_hi = 0;
        __asm__ __volatile__("xgetbv"
                             : "=a"(xcr0_lo), "=d"(xcr0_hi)
                             : "c"(0));
        if((xcr0_lo & 0x6u) == 0x6u) {
          __cpuid_count(7, 0, eax, ebx, ecx, edx);
          if(ebx & (1u << 5)) /* AVX2 */
            caps |= BASE64_X86_AVX2;
        }
      }
    }
    __atomic_store_n(&cached, caps, __ATOMIC_RELAXED);
  }
  return caps;
}
#endif

/*
 * Vectorized RFC 4648 Base64 codec (Mula & Lemire):
 *
 * Encode (12 -> 16 in 128-bit lanes, 24 -> 32 in 256-bit AVX2):
 *   1. Shuffle each 3-byte triplet [b0, b1, b2] into [b1, b0, b2, b1].
 *   2. Split the 4 packed 6-bit indices [i0, i1, i2, i3] using two 16-bit
 *      multiplies (pmulhuw + pmullw).
 *   3. Map index i in 0..63 to its ASCII offset via pshufb:
 *        res = saturating_sub(i, 51) | ((i < 26) ? 13 : 0)
 *        res 13     -> 'A' - 0  = +65     (i in 0..25)
 *        res 0      -> 'a' - 26 = +71     (i in 26..51)
 *        res 1..10  -> '0' - 52 = -4      (i in 52..61)
 *        res 11     -> '+' - 62 = -19     (std) or '-' - 62 = -17 (url)
 *        res 12     -> '/' - 63 = -16     (std) or '_' - 63 = +32 (url)
 *
 * Decode (16 -> 12 in 128-bit lanes, 32 -> 24 in 256-bit AVX2):
 *   1. Split each input byte c into hi = c >> 4 and lo = c & 0x0f.
 *   2. Validate every lane with lo_lut[lo] & hi_lut[hi] == 0:
 *        hi 2 (0x20..0x2f): bit 0x01 cleared only for '+' (0x2b), '/' (0x2f)
 *        hi 3 (0x30..0x3f): bit 0x02 cleared only for '0'..'9' (0x30..0x39)
 *        hi 4,6:            bit 0x04 cleared only for 0x41..0x4f, 0x61..0x6f
 *        hi 5,7:            bit 0x08 cleared only for 0x50..0x5a, 0x70..0x7a
 *        hi 0,1,8..15:      bit 0x10 always set in both tables (all invalid)
 *   3. Compute 6-bit value v = c + roll_lut[hi - (c == '/')]:
 *        '/' -> roll[1]=+16, '+' -> roll[2]=+19, '0'..'9' -> roll[3]=+4,
 *        'A'..'Z' -> roll[4,5]=-65, 'a'..'z' -> roll[6,7]=-71.
 *   4. Pack four 6-bit values into three bytes via pmaddubsw + pmaddwd +
 *      pshufb.
 */

#ifndef __AVX2__
__attribute__((target("avx2")))
#endif
static void base64_enc_avx2(const unsigned char **inp, size_t *insizep,
                            char **outp, uint8_t urlsafe)
{
  const unsigned char *in = *inp;
  size_t insize = *insizep;
  char *out = *outp;

  if(insize >= 28) {
    const __m256i shuf_idx = _mm256_setr_epi8(
      1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
      1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
    const __m256i m0 = _mm256_set1_epi32(0x0fc0fc00);
    const __m256i mul0 = _mm256_set1_epi32(0x04000040);
    const __m256i m1 = _mm256_set1_epi32(0x003f03f0);
    const __m256i mul1 = _mm256_set1_epi32(0x01000010);
    const __m256i v51 = _mm256_set1_epi8(51);
    const __m256i v26 = _mm256_set1_epi8(26);
    const __m256i v13 = _mm256_set1_epi8(13);
    const __m256i lut = urlsafe ?
      _mm256_setr_epi8(
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 65, 0, 0,
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 65, 0, 0) :
      _mm256_setr_epi8(
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0,
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0);

    while(insize >= 28) {
      /* Load in[0..15] and in[12..27] without under-reading before in[0] */
      __m128i lo = _mm_loadu_si128((const __m128i_u *)in);
      __m128i hi = _mm_loadu_si128((const __m128i_u *)(in + 12));
      __m256i v = _mm256_set_m128i(hi, lo);
      __m256i s = _mm256_shuffle_epi8(v, shuf_idx);
      __m256i t0 = _mm256_and_si256(s, m0);
      __m256i t1 = _mm256_mulhi_epu16(t0, mul0);
      __m256i t2 = _mm256_and_si256(s, m1);
      __m256i t3 = _mm256_mullo_epi16(t2, mul1);
      __m256i idx = _mm256_or_si256(t1, t3);
      __m256i sub = _mm256_subs_epu8(idx, v51);
      __m256i lt26 = _mm256_cmpgt_epi8(v26, idx);
      __m256i res = _mm256_or_si256(sub, _mm256_and_si256(lt26, v13));
      __m256i ascii = _mm256_add_epi8(idx, _mm256_shuffle_epi8(lut, res));
      _mm256_storeu_si256((__m256i_u *)out, ascii);
      in += 24;
      out += 32;
      insize -= 24;
    }
  }

  if(insize >= 16) {
    const __m128i shuf_idx = _mm_setr_epi8(
      1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
    const __m128i m0 = _mm_set1_epi32(0x0fc0fc00);
    const __m128i mul0 = _mm_set1_epi32(0x04000040);
    const __m128i m1 = _mm_set1_epi32(0x003f03f0);
    const __m128i mul1 = _mm_set1_epi32(0x01000010);
    const __m128i v51 = _mm_set1_epi8(51);
    const __m128i v26 = _mm_set1_epi8(26);
    const __m128i v13 = _mm_set1_epi8(13);
    const __m128i lut = urlsafe ?
      _mm_setr_epi8(
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 65, 0, 0) :
      _mm_setr_epi8(
        71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0);

    while(insize >= 16) {
      __m128i v = _mm_loadu_si128((const __m128i_u *)in);
      __m128i s = _mm_shuffle_epi8(v, shuf_idx);
      __m128i t0 = _mm_and_si128(s, m0);
      __m128i t1 = _mm_mulhi_epu16(t0, mul0);
      __m128i t2 = _mm_and_si128(s, m1);
      __m128i t3 = _mm_mullo_epi16(t2, mul1);
      __m128i idx = _mm_or_si128(t1, t3);
      __m128i sub = _mm_subs_epu8(idx, v51);
      __m128i lt26 = _mm_cmpgt_epi8(v26, idx);
      __m128i res = _mm_or_si128(sub, _mm_and_si128(lt26, v13));
      __m128i ascii = _mm_add_epi8(idx, _mm_shuffle_epi8(lut, res));
      _mm_storeu_si128((__m128i_u *)out, ascii);
      in += 12;
      out += 16;
      insize -= 12;
    }
  }

  *inp = in;
  *insizep = insize;
  *outp = out;
}

#ifndef __AVX2__
__attribute__((target("ssse3")))
static void base64_enc_ssse3(const unsigned char **inp, size_t *insizep,
                             char **outp, uint8_t urlsafe)
{
  const unsigned char *in = *inp;
  size_t insize = *insizep;
  char *out = *outp;
  const __m128i shuf_idx = _mm_setr_epi8(
    1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10);
  const __m128i m0 = _mm_set1_epi32(0x0fc0fc00);
  const __m128i mul0 = _mm_set1_epi32(0x04000040);
  const __m128i m1 = _mm_set1_epi32(0x003f03f0);
  const __m128i mul1 = _mm_set1_epi32(0x01000010);
  const __m128i v51 = _mm_set1_epi8(51);
  const __m128i v26 = _mm_set1_epi8(26);
  const __m128i v13 = _mm_set1_epi8(13);
  const __m128i lut = urlsafe ?
    _mm_setr_epi8(
      71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -17, 32, 65, 0, 0) :
    _mm_setr_epi8(
      71, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -19, -16, 65, 0, 0);

  while(insize >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i_u *)in);
    __m128i s = _mm_shuffle_epi8(v, shuf_idx);
    __m128i t0 = _mm_and_si128(s, m0);
    __m128i t1 = _mm_mulhi_epu16(t0, mul0);
    __m128i t2 = _mm_and_si128(s, m1);
    __m128i t3 = _mm_mullo_epi16(t2, mul1);
    __m128i idx = _mm_or_si128(t1, t3);
    __m128i sub = _mm_subs_epu8(idx, v51);
    __m128i lt26 = _mm_cmpgt_epi8(v26, idx);
    __m128i res = _mm_or_si128(sub, _mm_and_si128(lt26, v13));
    __m128i ascii = _mm_add_epi8(idx, _mm_shuffle_epi8(lut, res));
    _mm_storeu_si128((__m128i_u *)out, ascii);
    in += 12;
    out += 16;
    insize -= 12;
  }

  *inp = in;
  *insizep = insize;
  *outp = out;
}
#endif

#ifndef __AVX2__
__attribute__((target("avx2")))
#endif
static int base64_dec_avx2(const char **srcp, unsigned char **posp,
                           size_t *ip, size_t fullQuantums)
{
  const char *src = *srcp;
  unsigned char *pos = *posp;
  size_t i = *ip;
  __m128i err128 = _mm_setzero_si128();

  /* 32-byte store requires >= 32 bytes remaining: 3 * 11 + 1 (NUL) = 34 */
  if(fullQuantums - i >= 11) {
    const __m256i lo_lut = _mm256_setr_epi8(
      0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
      0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a,
      0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
      0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a);
    const __m256i hi_lut = _mm256_setr_epi8(
      0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
      0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10,
      0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
      0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10);
    const __m256i roll_lut = _mm256_setr_epi8(
      0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0,
      0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m256i pack_shuf = _mm256_setr_epi8(
      2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1,
      2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    const __m256i perm_idx = _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7);
    const __m256i mask0f = _mm256_set1_epi8(0x0f);
    const __m256i slash = _mm256_set1_epi8('/');
    const __m256i mul_ub = _mm256_set1_epi32(0x01400140);
    const __m256i mul_wd = _mm256_set1_epi32(0x00011000);
    __m256i err256 = _mm256_setzero_si256();

    while(fullQuantums - i >= 11) {
      __m256i c = _mm256_loadu_si256((const __m256i_u *)src);
      __m256i hi = _mm256_and_si256(_mm256_srli_epi32(c, 4), mask0f);
      __m256i lo = _mm256_and_si256(c, mask0f);
      __m256i chk = _mm256_and_si256(_mm256_shuffle_epi8(lo_lut, lo),
                                     _mm256_shuffle_epi8(hi_lut, hi));
      __m256i ridx = _mm256_add_epi8(hi, _mm256_cmpeq_epi8(c, slash));
      __m256i v = _mm256_add_epi8(c, _mm256_shuffle_epi8(roll_lut, ridx));
      __m256i m16 = _mm256_maddubs_epi16(v, mul_ub);
      __m256i m32 = _mm256_madd_epi16(m16, mul_wd);
      __m256i p12 = _mm256_shuffle_epi8(m32, pack_shuf);
      __m256i p24 = _mm256_permutevar8x32_epi32(p12, perm_idx);
      err256 = _mm256_or_si256(err256, chk);
      _mm256_storeu_si256((__m256i_u *)pos, p24);
      src += 32;
      pos += 24;
      i += 8;
    }
    err128 = _mm_or_si128(_mm256_castsi256_si128(err256),
                          _mm256_extracti128_si256(err256, 1));
  }

  /* 16-byte store requires >= 16 bytes remaining: 3 * 5 + 1 (NUL) = 16 */
  if(fullQuantums - i >= 5) {
    const __m128i lo_lut = _mm_setr_epi8(
      0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
      0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a);
    const __m128i hi_lut = _mm_setr_epi8(
      0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
      0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10);
    const __m128i roll_lut = _mm_setr_epi8(
      0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i pack_shuf = _mm_setr_epi8(
      2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
    const __m128i mask0f = _mm_set1_epi8(0x0f);
    const __m128i slash = _mm_set1_epi8('/');
    const __m128i mul_ub = _mm_set1_epi32(0x01400140);
    const __m128i mul_wd = _mm_set1_epi32(0x00011000);

    while(fullQuantums - i >= 5) {
      __m128i c = _mm_loadu_si128((const __m128i_u *)src);
      __m128i hi = _mm_and_si128(_mm_srli_epi32(c, 4), mask0f);
      __m128i lo = _mm_and_si128(c, mask0f);
      __m128i chk = _mm_and_si128(_mm_shuffle_epi8(lo_lut, lo),
                                  _mm_shuffle_epi8(hi_lut, hi));
      __m128i ridx = _mm_add_epi8(hi, _mm_cmpeq_epi8(c, slash));
      __m128i v = _mm_add_epi8(c, _mm_shuffle_epi8(roll_lut, ridx));
      __m128i m16 = _mm_maddubs_epi16(v, mul_ub);
      __m128i m32 = _mm_madd_epi16(m16, mul_wd);
      __m128i p12 = _mm_shuffle_epi8(m32, pack_shuf);
      err128 = _mm_or_si128(err128, chk);
      _mm_storeu_si128((__m128i_u *)pos, p12);
      src += 16;
      pos += 12;
      i += 4;
    }
  }

  *srcp = src;
  *posp = pos;
  *ip = i;
  return _mm_movemask_epi8(
    _mm_cmpeq_epi8(err128, _mm_setzero_si128())) != 0xffff;
}

#ifndef __AVX2__
__attribute__((target("ssse3")))
static int base64_dec_ssse3(const char **srcp, unsigned char **posp,
                            size_t *ip, size_t fullQuantums)
{
  const char *src = *srcp;
  unsigned char *pos = *posp;
  size_t i = *ip;
  const __m128i lo_lut = _mm_setr_epi8(
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
    0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a);
  const __m128i hi_lut = _mm_setr_epi8(
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10);
  const __m128i roll_lut = _mm_setr_epi8(
    0, 16, 19, 4, -65, -65, -71, -71, 0, 0, 0, 0, 0, 0, 0, 0);
  const __m128i pack_shuf = _mm_setr_epi8(
    2, 1, 0, 6, 5, 4, 10, 9, 8, 14, 13, 12, -1, -1, -1, -1);
  const __m128i mask0f = _mm_set1_epi8(0x0f);
  const __m128i slash = _mm_set1_epi8('/');
  const __m128i mul_ub = _mm_set1_epi32(0x01400140);
  const __m128i mul_wd = _mm_set1_epi32(0x00011000);
  __m128i err = _mm_setzero_si128();

  while(fullQuantums - i >= 5) {
    __m128i c = _mm_loadu_si128((const __m128i_u *)src);
    __m128i hi = _mm_and_si128(_mm_srli_epi32(c, 4), mask0f);
    __m128i lo = _mm_and_si128(c, mask0f);
    __m128i chk = _mm_and_si128(_mm_shuffle_epi8(lo_lut, lo),
                                _mm_shuffle_epi8(hi_lut, hi));
    __m128i ridx = _mm_add_epi8(hi, _mm_cmpeq_epi8(c, slash));
    __m128i v = _mm_add_epi8(c, _mm_shuffle_epi8(roll_lut, ridx));
    __m128i m16 = _mm_maddubs_epi16(v, mul_ub);
    __m128i m32 = _mm_madd_epi16(m16, mul_wd);
    __m128i p12 = _mm_shuffle_epi8(m32, pack_shuf);
    err = _mm_or_si128(err, chk);
    _mm_storeu_si128((__m128i_u *)pos, p12);
    src += 16;
    pos += 12;
    i += 4;
  }

  *srcp = src;
  *posp = pos;
  *ip = i;
  return _mm_movemask_epi8(
    _mm_cmpeq_epi8(err, _mm_setzero_si128())) != 0xffff;
}
#endif

#elif defined(CURL_BASE64_NEON_SIMD)

static void base64_enc_neon(const char *table64,
                            const unsigned char **inp, size_t *insizep,
                            char **outp)
{
  const unsigned char *in = *inp;
  size_t insize = *insizep;
  char *out = *outp;
  uint8x16x4_t lut;
  const uint8x16_t mask3f = vdupq_n_u8(0x3f);

  lut.val[0] = vld1q_u8((const uint8_t *)table64);
  lut.val[1] = vld1q_u8((const uint8_t *)table64 + 16);
  lut.val[2] = vld1q_u8((const uint8_t *)table64 + 32);
  lut.val[3] = vld1q_u8((const uint8_t *)table64 + 48);

  while(insize >= 48) {
    uint8x16x3_t v = vld3q_u8(in);
    uint8x16x4_t o;
    uint8x16_t i0 = vshrq_n_u8(v.val[0], 2);
    uint8x16_t i1 = vandq_u8(
      vorrq_u8(vshlq_n_u8(v.val[0], 4), vshrq_n_u8(v.val[1], 4)), mask3f);
    uint8x16_t i2 = vandq_u8(
      vorrq_u8(vshlq_n_u8(v.val[1], 2), vshrq_n_u8(v.val[2], 6)), mask3f);
    uint8x16_t i3 = vandq_u8(v.val[2], mask3f);
    o.val[0] = vqtbl4q_u8(lut, i0);
    o.val[1] = vqtbl4q_u8(lut, i1);
    o.val[2] = vqtbl4q_u8(lut, i2);
    o.val[3] = vqtbl4q_u8(lut, i3);
    vst4q_u8((uint8_t *)out, o);
    in += 48;
    out += 64;
    insize -= 48;
  }

  if(insize >= 24) {
    const uint8x8_t mask3f_8 = vdup_n_u8(0x3f);
    uint8x8x3_t v = vld3_u8(in);
    uint8x8x4_t o;
    uint8x8_t i0 = vshr_n_u8(v.val[0], 2);
    uint8x8_t i1 = vand_u8(
      vorr_u8(vshl_n_u8(v.val[0], 4), vshr_n_u8(v.val[1], 4)), mask3f_8);
    uint8x8_t i2 = vand_u8(
      vorr_u8(vshl_n_u8(v.val[1], 2), vshr_n_u8(v.val[2], 6)), mask3f_8);
    uint8x8_t i3 = vand_u8(v.val[2], mask3f_8);
    o.val[0] = vqtbl4_u8(lut, i0);
    o.val[1] = vqtbl4_u8(lut, i1);
    o.val[2] = vqtbl4_u8(lut, i2);
    o.val[3] = vqtbl4_u8(lut, i3);
    vst4_u8((uint8_t *)out, o);
    in += 24;
    out += 32;
    insize -= 24;
  }

  *inp = in;
  *insizep = insize;
  *outp = out;
}

static int base64_dec_neon(const char **srcp, unsigned char **posp,
                           size_t *ip, size_t fullQuantums)
{
  /* Same Mula-Lemire nibble-validation and roll tables as x86 */
  static const uint8_t lo_tbl[16] = {
    0x15, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11,
    0x11, 0x11, 0x13, 0x1a, 0x1b, 0x1b, 0x1b, 0x1a
  };
  static const uint8_t hi_tbl[16] = {
    0x10, 0x10, 0x01, 0x02, 0x04, 0x08, 0x04, 0x08,
    0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10
  };
  static const uint8_t roll_tbl[16] = {
    0, 16, 19, 4, 191, 191, 185, 185,
    0, 0, 0, 0, 0, 0, 0, 0
  };
  const char *src = *srcp;
  unsigned char *pos = *posp;
  size_t i = *ip;
  const uint8x16_t lo_lut = vld1q_u8(lo_tbl);
  const uint8x16_t hi_lut = vld1q_u8(hi_tbl);
  const uint8x16_t roll_lut = vld1q_u8(roll_tbl);
  const uint8x16_t mask0f = vdupq_n_u8(0x0f);
  const uint8x16_t slash = vdupq_n_u8('/');
  uint8x16_t err = vdupq_n_u8(0);
  uint8x8_t err8 = vdup_n_u8(0);

  while(fullQuantums - i >= 16) {
    uint8x16x4_t v = vld4q_u8((const uint8_t *)src);
    uint8x16_t d[4];
    uint8x16x3_t o;
    int k;
    for(k = 0; k < 4; k++) {
      uint8x16_t hi = vshrq_n_u8(v.val[k], 4);
      uint8x16_t lo = vandq_u8(v.val[k], mask0f);
      uint8x16_t chk = vandq_u8(vqtbl1q_u8(lo_lut, lo),
                                vqtbl1q_u8(hi_lut, hi));
      uint8x16_t ridx = vaddq_u8(hi, vceqq_u8(v.val[k], slash));
      err = vorrq_u8(err, chk);
      d[k] = vaddq_u8(v.val[k], vqtbl1q_u8(roll_lut, ridx));
    }
    o.val[0] = vorrq_u8(vshlq_n_u8(d[0], 2), vshrq_n_u8(d[1], 4));
    o.val[1] = vorrq_u8(vshlq_n_u8(d[1], 4), vshrq_n_u8(d[2], 2));
    o.val[2] = vorrq_u8(vshlq_n_u8(d[2], 6), d[3]);
    vst3q_u8(pos, o);
    src += 64;
    pos += 48;
    i += 16;
  }

  if(fullQuantums - i >= 8) {
    const uint8x8_t mask0f_8 = vdup_n_u8(0x0f);
    const uint8x8_t slash_8 = vdup_n_u8('/');
    uint8x8x4_t v = vld4_u8((const uint8_t *)src);
    uint8x8_t d[4];
    uint8x8x3_t o;
    int k;
    for(k = 0; k < 4; k++) {
      uint8x8_t hi = vshr_n_u8(v.val[k], 4);
      uint8x8_t lo = vand_u8(v.val[k], mask0f_8);
      uint8x8_t chk = vand_u8(vqtbl1_u8(lo_lut, lo),
                              vqtbl1_u8(hi_lut, hi));
      uint8x8_t ridx = vadd_u8(hi, vceq_u8(v.val[k], slash_8));
      err8 = vorr_u8(err8, chk);
      d[k] = vadd_u8(v.val[k], vqtbl1_u8(roll_lut, ridx));
    }
    o.val[0] = vorr_u8(vshl_n_u8(d[0], 2), vshr_n_u8(d[1], 4));
    o.val[1] = vorr_u8(vshl_n_u8(d[1], 4), vshr_n_u8(d[2], 2));
    o.val[2] = vorr_u8(vshl_n_u8(d[2], 6), d[3]);
    vst3_u8(pos, o);
    src += 32;
    pos += 24;
    i += 8;
  }

  *srcp = src;
  *posp = pos;
  *ip = i;
  return (vmaxvq_u8(err) | vmaxv_u8(err8)) != 0;
}

#endif

/*
 * curlx_base64_decode()
 *
 * Given a base64 null-terminated string at src, decode it and return a
 * pointer in *outptr to a newly allocated memory area holding decoded data.
 * Size of decoded data is returned in variable pointed by outlen.
 *
 * Returns CURLE_OK on success, otherwise specific error code. Function
 * output shall not be considered valid unless CURLE_OK is returned.
 *
 * When decoded data length is 0, returns NULL in *outptr.
 *
 * @unittest 1302
 */
CURLcode curlx_base64_decode(const char *src,
                             uint8_t **outptr, size_t *outlen)
{
  size_t srclen = 0;
  size_t padding = 0;
  size_t i;
  size_t numQuantums;
  size_t fullQuantums;
  size_t rawlen = 0;
  unsigned char *pos;
  unsigned char *newstr;

  *outptr = NULL;
  *outlen = 0;
  srclen = strlen(src);

  /* Check the length of the input string is valid */
  if(!srclen || srclen % 4)
    return CURLE_BAD_CONTENT_ENCODING;

  /* srclen is at least 4 here */
  while(src[srclen - 1 - padding] == '=') {
    /* count padding characters */
    padding++;
    /* A maximum of two = padding characters is allowed */
    if(padding > 2)
      return CURLE_BAD_CONTENT_ENCODING;
  }

  /* Calculate the number of quantums */
  numQuantums = srclen / 4;
  fullQuantums = numQuantums - (padding ? 1 : 0);

  /* Calculate the size of the decoded string */
  rawlen = (numQuantums * 3) - padding;

  /* Allocate our buffer including room for a null-terminator */
  newstr = curlx_malloc(rawlen + 1);
  if(!newstr)
    return CURLE_OUT_OF_MEMORY;

  pos = newstr;
  i = 0;

#ifdef CURL_BASE64_X86_SIMD
  if(fullQuantums >= 5) {
#ifdef __AVX2__
    if(base64_dec_avx2(&src, &pos, &i, fullQuantums))
      goto bad;
#else
    unsigned int caps = base64_x86_caps();
    if(caps & BASE64_X86_AVX2) {
      if(base64_dec_avx2(&src, &pos, &i, fullQuantums))
        goto bad;
    }
    else if(caps & BASE64_X86_SSSE3) {
      if(base64_dec_ssse3(&src, &pos, &i, fullQuantums))
        goto bad;
    }
#endif
  }
#elif defined(CURL_BASE64_NEON_SIMD)
  if(fullQuantums >= 8) {
    if(base64_dec_neon(&src, &pos, &i, fullQuantums))
      goto bad;
  }
#endif

  /* Decode the remaining complete quantums */
  for(; i < fullQuantums; i++) {
    unsigned char v0 = decodetable[(unsigned char)src[0]];
    unsigned char v1 = decodetable[(unsigned char)src[1]];
    unsigned char v2 = decodetable[(unsigned char)src[2]];
    unsigned char v3 = decodetable[(unsigned char)src[3]];
    if((v0 | v1 | v2 | v3) & 0x80)
      goto bad;
    pos[0] = (unsigned char)((v0 << 2) | (v1 >> 4));
    pos[1] = (unsigned char)((v1 << 4) | (v2 >> 2));
    pos[2] = (unsigned char)((v2 << 6) | v3);
    pos += 3;
    src += 4;
  }
  if(padding) {
    /* this means either 8 or 16 bits output */
    unsigned char val;
    unsigned int x = 0;
    int j;
    size_t padc = 0;
    for(j = 0; j < 4; j++) {
      if(*src == '=') {
        x <<= 6;
        src++;
        if(++padc > padding)
          /* this is a badly placed '=' symbol! */
          goto bad;
      }
      else {
        val = decodetable[(unsigned char)*src++];
        if(val == 0xff) /* bad symbol */
          goto bad;
        x = (x << 6) | val;
      }
    }
    if(padding == 1)
      pos[1] = (unsigned char)((x >> 8) & 0xff);
    pos[0] = (unsigned char)((x >> 16) & 0xff);
    pos += 3 - padding;
  }

  /* null-terminate */
  *pos = '\0';

  /* Return the decoded data */
  *outptr = newstr;
  *outlen = rawlen;

  return CURLE_OK;
bad:
  curlx_free(newstr);
  return CURLE_BAD_CONTENT_ENCODING;
}

static CURLcode base64_encode(const char *table64,
                              uint8_t padbyte,
                              const uint8_t *inputbuff, size_t insize,
                              char **outptr, size_t *outlen)
{
  char *output;
  char *base64data;
  const unsigned char *in = (const unsigned char *)inputbuff;

  *outptr = NULL;
  *outlen = 0;

  if(!insize)
    return CURLE_OK;

  /* safety precaution */
  DEBUGASSERT(insize <= CURL_MAX_BASE64_INPUT);
  if(insize > CURL_MAX_BASE64_INPUT)
    return CURLE_TOO_LARGE;

  base64data = output = curlx_malloc(((insize + 2) / 3 * 4) + 1);
  if(!output)
    return CURLE_OUT_OF_MEMORY;

#ifdef CURL_BASE64_X86_SIMD
  if(insize >= 16) {
    uint8_t urlsafe = (table64 == base64url) ? 1 : 0;
#ifdef __AVX2__
    base64_enc_avx2(&in, &insize, &output, urlsafe);
#else
    unsigned int caps = base64_x86_caps();
    if(caps & BASE64_X86_AVX2)
      base64_enc_avx2(&in, &insize, &output, urlsafe);
    else if(caps & BASE64_X86_SSSE3)
      base64_enc_ssse3(&in, &insize, &output, urlsafe);
#endif
  }
#elif defined(CURL_BASE64_NEON_SIMD)
  if(insize >= 24)
    base64_enc_neon(table64, &in, &insize, &output);
#endif

  while(insize >= 3) {
    /* Load all three input bytes before storing output, avoiding reloads when
       the compiler cannot rule out aliasing. Extract four 6-bit indices from
       the packed value; byte-wise loads avoid alignment and endian issues. */
    uint32_t bits = ((uint32_t)in[0] << 16) |
      ((uint32_t)in[1] << 8) | in[2];
    *output++ = table64[bits >> 18];
    *output++ = table64[(bits >> 12) & 0x3F];
    *output++ = table64[(bits >> 6) & 0x3F];
    *output++ = table64[bits & 0x3F];
    insize -= 3;
    in += 3;
  }
  if(insize) {
    /* this is only one or two bytes now */
    *output++ = table64[in[0] >> 2];
    if(insize == 1) {
      *output++ = table64[((in[0] & 0x03) << 4)];
      if(padbyte) {
        *output++ = padbyte;
        *output++ = padbyte;
      }
    }
    else {
      /* insize == 2 */
      *output++ = table64[((in[0] & 0x03) << 4) | ((in[1] & 0xF0) >> 4)];
      *output++ = table64[((in[1] & 0x0F) << 2)];
      if(padbyte)
        *output++ = padbyte;
    }
  }

  /* null-terminate */
  *output = '\0';

  /* Return the pointer to the new data (allocated memory) */
  *outptr = base64data;

  /* Return the length of the new data */
  *outlen = (size_t)(output - base64data);

  return CURLE_OK;
}

/*
 * curlx_base64_encode()
 *
 * Given a pointer to an input buffer and an input size, encode it and
 * return a pointer in *outptr to a newly allocated memory area holding
 * encoded data. Size of encoded data is returned in variable pointed by
 * outlen.
 *
 * Returns CURLE_OK on success, otherwise specific error code. Function
 * output shall not be considered valid unless CURLE_OK is returned.
 *
 * @unittest 1302
 */
CURLcode curlx_base64_encode(const uint8_t *inputbuff, size_t insize,
                             char **outptr, size_t *outlen)
{
  return base64_encode(curlx_base64encdec, '=',
                       inputbuff, insize, outptr, outlen);
}

/*
 * curlx_base64url_encode()
 *
 * Given a pointer to an input buffer and an input size, encode it and
 * return a pointer in *outptr to a newly allocated memory area holding
 * encoded data. Size of encoded data is returned in variable pointed by
 * outlen.
 *
 * Input length of 0 indicates input buffer holds a null-terminated string.
 *
 * Returns CURLE_OK on success, otherwise specific error code. Function
 * output shall not be considered valid unless CURLE_OK is returned.
 *
 * @unittest 1302
 */
CURLcode curlx_base64url_encode(const uint8_t *inputbuff, size_t insize,
                                char **outptr, size_t *outlen)
{
  return base64_encode(base64url, 0, inputbuff, insize, outptr, outlen);
}
