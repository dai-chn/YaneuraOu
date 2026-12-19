// Constants used in NNUE evaluation function
// NNUE評価関数で用いる定数など

#ifndef CLASSIC_NNUE_COMMON_H_INCLUDED
#define CLASSIC_NNUE_COMMON_H_INCLUDED

#include <algorithm>   // std::min
#include <cassert>
#include <cstring>		// std::memcpy()
#if defined(NNUE_FT_INT8_ROWS)
#include <atomic>
#include <cstdint>
#include <istream>
#include <thread>
#include <vector>
#endif

#include "../../config.h"

#if defined(EVAL_NNUE)

#include "../../misc.h"  // Tools::Result

#if defined(USE_WASM_SIMD)
#include "./wasm_simd.h"
#endif

namespace YaneuraOu {

// HACK: Use _mm256_loadu_si256() instead of _mm256_load_si256. Otherwise a binary
//       compiled with older g++ crashes because the output memory is not aligned
//       even though alignas is specified.

// HACK : _mm256_loadu_si256()を_mm256_load_si256の代わりに使え。さもなくば、
//       古いg++でコンパイルされた実行ファイルはクラッシュする。なぜなら、
//       alignasが指定されているのにalignされていないコードを生成しやがるからだ。

#if defined(USE_AVX2)
#if defined(__GNUC__ ) && (__GNUC__ < 9) && defined(_WIN32) && !defined(__clang__)
#define _mm256_loadA_si256  _mm256_loadu_si256
#define _mm256_storeA_si256 _mm256_storeu_si256
#else
#define _mm256_loadA_si256  _mm256_load_si256
#define _mm256_storeA_si256 _mm256_store_si256
#endif
#endif

#if defined(USE_AVX512)
#if defined(__GNUC__ ) && (__GNUC__ < 9) && defined(_WIN32) && !defined(__clang__)
#define _mm512_loadA_si512   _mm512_loadu_si512
#define _mm512_storeA_si512  _mm512_storeu_si512
#else
#define _mm512_loadA_si512   _mm512_load_si512
#define _mm512_storeA_si512  _mm512_store_si512
#endif
#endif

namespace Eval::NNUE {

  // エンディアン判定
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
  constexpr bool IsLittleEndian = true;
#else
  constexpr bool IsLittleEndian = false;
#endif

  // Version of the evaluation file
  // 評価関数ファイルのバージョンを表す定数
  constexpr std::uint32_t kVersion = 0x7AF32F16u;
  // FT 重みを「int8 + ハフマン符号」で持つ形式のファイル (下の read_i8huff_body 参照)。従来形式しか読めないビルドが
  // このファイルを黙って誤読しないよう、ヘッダのバージョンを変えてある (NNUE_FT_INT8_ROWS のビルドは両方読める)。
  constexpr std::uint32_t kVersionI8Huff = 0x7AF32F17u;

  // LEB128圧縮データを識別するためのmagic string
  constexpr const char        Leb128MagicString[] = "COMPRESSED_LEB128";
  constexpr const std::size_t Leb128MagicStringSize = sizeof(Leb128MagicString) - 1;
  // int8 + ハフマン符号の重みブロックを識別する magic string (長さは Leb128MagicString と同じ)
  constexpr const char        I8HuffMagicString[] = "COMPRESSED_I8HUFF";
  static_assert(sizeof(I8HuffMagicString) == sizeof(Leb128MagicString));

  // Constant used in evaluation value calculation
  // 評価値の計算で利用する定数
  extern int FV_SCALE; // default 16。水匠5では24がベストらしいのでエンジンオプション"FV_SCALE"で変更可能にした。

  constexpr int kWeightScaleBits = 6;

  // Size of cache line (in bytes)
  // キャッシュラインのサイズ（バイト単位）
  constexpr std::size_t kCacheLineSize = 64;

  // SIMD width (in bytes)
  // SIMD幅（バイト単位）
  #if defined(USE_AVX2)
  constexpr std::size_t kSimdWidth = 32;
  #elif defined(USE_SSE2)
  constexpr std::size_t kSimdWidth = 16;
  #elif defined(USE_MMX)
  constexpr std::size_t kSimdWidth = 8;

  #elif defined(USE_NEON)
  constexpr std::size_t kSimdWidth = 16;
  #elif defined(USE_WASM_SIMD)
  constexpr std::size_t kSimdWidth = 16;
  #endif
  constexpr std::size_t kMaxSimdWidth = 32;

  // unique number for each piece type on each square
  // 将棋では、BonaPieceで事足りるのでここでは定義しない。
  #if 0 // チェス用 for chess
  enum {
    PS_NONE     =  0,
    PS_W_PAWN   =  1,
    PS_B_PAWN   =  1 * SQUARE_NB + 1,
    PS_W_KNIGHT =  2 * SQUARE_NB + 1,
    PS_B_KNIGHT =  3 * SQUARE_NB + 1,
    PS_W_BISHOP =  4 * SQUARE_NB + 1,
    PS_B_BISHOP =  5 * SQUARE_NB + 1,
    PS_W_ROOK   =  6 * SQUARE_NB + 1,
    PS_B_ROOK   =  7 * SQUARE_NB + 1,
    PS_W_QUEEN  =  8 * SQUARE_NB + 1,
    PS_B_QUEEN  =  9 * SQUARE_NB + 1,
    PS_W_KING   = 10 * SQUARE_NB + 1,
    PS_END      = PS_W_KING, // pieces without kings (pawns included)
    PS_B_KING   = 11 * SQUARE_NB + 1,
    PS_END2     = 12 * SQUARE_NB + 1
  };
  extern const uint32_t kpp_board_index[PIECE_NB][COLOR_NB];

  #endif

  // Type of input feature after conversion
  // 変換後の入力特徴量の型
  using TransformedFeatureType = std::uint8_t;

  // インデックスの型
  using IndexType = std::uint32_t;

  // 学習用クラステンプレートの前方宣言
  template <typename Layer>
  class Trainer;

  // Round n up to be a multiple of base
  // n以上で最小のbaseの倍数を求める
  template <typename IntType>
  constexpr IntType CeilToMultiple(IntType n, IntType base) {
    return (n + base - 1) / base * base;
  }

  // read_little_endian() is our utility to read an integer (signed or unsigned, any size)
  // from a stream in little-endian order. We swap the byte order after the read if
  // necessary to return a result with the byte ordering of the compiling machine.
  template <typename IntType>
  inline IntType read_little_endian(std::istream& stream) {

      IntType result;
      std::uint8_t u[sizeof(IntType)];
      typename std::make_unsigned<IntType>::type v = 0;

      stream.read(reinterpret_cast<char*>(u), sizeof(IntType));
      for (std::size_t i = 0; i < sizeof(IntType); ++i)
          v = (v << 8) | u[sizeof(IntType) - i - 1];

      std::memcpy(&result, &v, sizeof(IntType));
      return result;
  }

  // little-endianで複数の整数を読み込む
  template <typename IntType>
  inline void read_little_endian(std::istream& stream, IntType* out, std::size_t count) {
	  if (IsLittleEndian)
		  stream.read(reinterpret_cast<char*>(out), sizeof(IntType) * count);
	  else
		  for (std::size_t i = 0; i < count; ++i)
			  out[i] = read_little_endian<IntType>(stream);
  }

  // signed LEB128で圧縮された整数を読み込む (magic string の後ろ = バイト数 + 本体)。
  // magic string を呼び出し側で読んで形式を判別するときはこちらを直接呼ぶ。
  template<typename IntType>
  inline void read_leb_128_body(std::istream& stream, IntType* out, std::size_t count) {

	  static_assert(std::is_signed_v<IntType>, "Not implemented for unsigned types");

	  const std::uint32_t BUF_SIZE = 4096;
	  std::uint8_t        buf[BUF_SIZE];

	  auto bytes_left = read_little_endian<std::uint32_t>(stream);

	  std::uint32_t buf_pos = BUF_SIZE;
	  for (std::size_t i = 0; i < count; ++i)
	  {
		  IntType result = 0;
		  size_t  shift = 0;
		  do
		  {
			  if (buf_pos == BUF_SIZE)
			  {
				  stream.read(reinterpret_cast<char*>(buf), std::min(bytes_left, BUF_SIZE));
				  buf_pos = 0;
			  }

			  std::uint8_t byte = buf[buf_pos++];
			  --bytes_left;
			  result |= (byte & 0x7f) << shift;
			  shift += 7;

			  if ((byte & 0x80) == 0)
			  {
				  out[i] = (sizeof(IntType) * 8 <= shift || (byte & 0x40) == 0)
					  ? result
					  : result | ~((1 << shift) - 1);
				  break;
			  }
		  } while (shift < sizeof(IntType) * 8);
	  }

	  assert(bytes_left == 0);
  }

  // signed LEB128で圧縮された整数を読み込む
  template<typename IntType>
  inline void read_leb_128(std::istream& stream, IntType* out, std::size_t count) {

	  // Check the presence of our LEB128 magic string
	  char leb128MagicString[Leb128MagicStringSize];
	  stream.read(leb128MagicString, Leb128MagicStringSize);
	  assert(strncmp(Leb128MagicString, leb128MagicString, Leb128MagicStringSize) == 0);

	  read_leb_128_body<IntType>(stream, out, count);
  }

#if defined(NNUE_FT_INT8_ROWS)
  // ---- int8 + ハフマン符号の FT 重みブロック (2026-12-19) ----
  // FT 重みは int8 行 (NNUE_FT_INT8_ROWS) としてメモリに置くので、ファイルも int8 で持ち、値の偏り (0 付近に集中) を
  // ハフマン符号で詰める。LEB128 形式 (1 値 ≈ 1 バイト) に比べてファイルが 4 割強小さくなり、int16 の一時領域と
  // 1 バイトずつの復号が無くなるのでロードも速い。チャンクごとに独立に復号できるので複数スレッドで読む。
  //
  // 形式 (little endian、magic string "COMPRESSED_I8HUFF" の後ろ):
  //   u32 format (= 1)
  //   u32 rows, u32 cols                 重み行列の大きさ (行 = 特徴、列 = FT の出力)。列の順はファイル (学習側) の順
  //   u32 n_big, n_big × { u32 index, i16 value }
  //                                      int8 に収まらない値 (|value| > 127) の表。index = row × cols + col の昇順。
  //                                      本体のその位置には ±127 に切った値が入っている
  //   u8  code_len[256]                  記号 (int8 値を uint8 と見たもの) ごとの符号長。0 = 現れない記号、最大 12。
  //                                      符号は canonical Huffman (符号長の昇順、同じ長さなら記号の昇順に割り当て)
  //   u32 chunk_values, u32 n_chunks     1 チャンクの値の数 (最後のチャンクは端数) とチャンク数
  //   u32 chunk_bytes[n_chunks]          各チャンクのバイト数
  //   u64 chunk_sum[n_chunks]            各チャンクの復号結果の検査和: 復号した int8 列を 8 バイトずつ little endian の u64 w[i] と見て
  //                                      (端数は 0 で埋める) Σ w[i] × (2i + 1) を 2^64 を法として取ったもの
  //   u8  data[]                         チャンクを順に並べたもの。各チャンクはバイト境界から始まるビット列で、
  //                                      ビットはバイトの下位から詰め、符号は先頭ビットが下位に来る向き (deflate と同じ)
  struct I8HuffBig { std::uint32_t index; std::int16_t value; };

  // magic string の後ろを読んで out[rows × cols] に int8 値を復号する。|value| > 127 の表は big に返す。
  // 形式が合わない・壊れているときは false。
  inline bool read_i8huff_body(std::istream& stream, std::int8_t* out, std::size_t rows, std::size_t cols,
                               std::vector<I8HuffBig>& big) {
	  constexpr int kMaxLen = 12;
	  const std::size_t total = rows * cols;

	  if (read_little_endian<std::uint32_t>(stream) != 1) return false;
	  if (read_little_endian<std::uint32_t>(stream) != rows) return false;
	  if (read_little_endian<std::uint32_t>(stream) != cols) return false;
	  const std::uint32_t n_big = read_little_endian<std::uint32_t>(stream);
	  if (!stream || n_big > (1u << 20)) return false;
	  big.resize(n_big);
	  for (auto& b : big) {
		  b.index = read_little_endian<std::uint32_t>(stream);
		  b.value = read_little_endian<std::int16_t>(stream);
	  }

	  std::uint8_t len[256];
	  stream.read(reinterpret_cast<char*>(len), sizeof(len));
	  const std::uint32_t chunk_values = read_little_endian<std::uint32_t>(stream);
	  const std::uint32_t n_chunks     = read_little_endian<std::uint32_t>(stream);
	  if (!stream || chunk_values == 0 || std::size_t(n_chunks) != (total + chunk_values - 1) / chunk_values) return false;

	  // 復号表: 下位 kMaxLen ビット → (記号, 符号長)。符号が完全 (Kraft 和 = 1) でなければ壊れたファイル。
	  // 記号 0x80 (= −128) は int8 行の番兵に使うので本体には現れてはいけない。
	  std::uint32_t bl_count[kMaxLen + 1] = {}, next_code[kMaxLen + 2] = {};
	  std::uint32_t kraft = 0;
	  for (int s = 0; s < 256; ++s) {
		  if (len[s] > kMaxLen) return false;
		  if (len[s]) { ++bl_count[len[s]]; kraft += 1u << (kMaxLen - len[s]); }
	  }
	  if (kraft != (1u << kMaxLen) || len[0x80] != 0) return false;
	  for (int l = 1; l <= kMaxLen; ++l)
		  next_code[l + 1] = (next_code[l] + bl_count[l]) << 1;
	  std::vector<std::uint16_t> tab(std::size_t(1) << kMaxLen);
	  for (int s = 0; s < 256; ++s) {
		  const int l = len[s];
		  if (!l) continue;
		  const std::uint32_t code = next_code[l]++;
		  std::uint32_t rev = 0;
		  for (int k = 0; k < l; ++k) rev |= ((code >> k) & 1u) << (l - 1 - k);
		  for (std::uint32_t k = rev; k < (1u << kMaxLen); k += 1u << l)
			  tab[k] = std::uint16_t(s | (l << 8));
	  }

	  std::vector<std::uint32_t> csize(n_chunks);
	  std::vector<std::size_t>   coff(std::size_t(n_chunks) + 1);
	  coff[0] = 0;
	  for (std::uint32_t c = 0; c < n_chunks; ++c) {
		  csize[c] = read_little_endian<std::uint32_t>(stream);
		  coff[c + 1] = coff[c] + csize[c];
	  }
	  std::vector<std::uint64_t> csum(n_chunks);
	  for (std::uint32_t c = 0; c < n_chunks; ++c)
		  csum[c] = read_little_endian<std::uint64_t>(stream);
	  if (!stream || coff[n_chunks] > total * 2) return false;

	  // 本体を丸ごと読む。末尾の 16 バイトはビット読みの先読み用の余白。
	  std::vector<std::uint8_t> data(coff[n_chunks] + 16);
	  stream.read(reinterpret_cast<char*>(data.data()), std::streamsize(coff[n_chunks]));
	  if (!stream) return false;
	  const std::uint8_t* const limit = data.data() + coff[n_chunks] + 8;   // ここまでは 8 バイト読める

	  std::atomic<std::uint32_t> next_chunk{0};
	  std::atomic<bool>          ok{true};
	  auto work = [&]() {
		  const std::uint16_t* const t = tab.data();
		  for (;;) {
			  const std::uint32_t c = next_chunk.fetch_add(1);
			  if (c >= n_chunks) break;
			  const std::uint8_t* const p0 = data.data() + coff[c];
			  const std::uint8_t* p = p0;
			  const std::size_t begin = std::size_t(c) * chunk_values;
			  const std::size_t n = std::min<std::size_t>(chunk_values, total - begin);
			  std::int8_t* o = out + begin;
			  std::uint64_t buf = 0;
			  unsigned bits = 0;
			  std::size_t i = 0;
			  bool good = true;
			  // 56 ビット以上に補充して 4 記号 (最大 48 ビット) をまとめて復号する
			  for (; i + 4 <= n; i += 4) {
				  if (p > limit) { good = false; break; }
				  std::uint64_t x;
				  std::memcpy(&x, p, 8);
				  buf |= x << bits;
				  p += (63 - bits) >> 3;
				  bits |= 56;
				  for (int k = 0; k < 4; ++k) {
					  const std::uint16_t e = t[buf & ((1u << kMaxLen) - 1)];
					  o[i + k] = static_cast<std::int8_t>(e & 0xff);
					  buf >>= (e >> 8);
					  bits -= (e >> 8);
				  }
			  }
			  for (; good && i < n; ++i) {
				  if (p > limit) { good = false; break; }
				  std::uint64_t x;
				  std::memcpy(&x, p, 8);
				  buf |= x << bits;
				  p += (63 - bits) >> 3;
				  bits |= 56;
				  const std::uint16_t e = t[buf & ((1u << kMaxLen) - 1)];
				  o[i] = static_cast<std::int8_t>(e & 0xff);
				  buf >>= (e >> 8);
				  bits -= (e >> 8);
			  }
			  // 壊れたファイルの検出: 使ったビット数がチャンクのバイト数と合うことと、復号結果の検査和
			  const std::size_t used_bits = std::size_t(p - p0) * 8 - bits;
			  if (!good || (used_bits + 7) / 8 != csize[c]) { ok = false; continue; }
			  std::uint64_t sum = 0;
			  std::size_t j = 0;
			  for (; j + 8 <= n; j += 8) {
				  std::uint64_t w;
				  std::memcpy(&w, o + j, 8);
				  sum += w * (2 * std::uint64_t(j / 8) + 1);
			  }
			  if (j < n) {
				  std::uint64_t w = 0;
				  std::memcpy(&w, o + j, n - j);
				  sum += w * (2 * std::uint64_t(j / 8) + 1);
			  }
			  if (sum != csum[c]) ok = false;
		  }
	  };
	  unsigned n_threads = std::thread::hardware_concurrency();
	  n_threads = std::max(1u, std::min({n_threads, 8u, unsigned(n_chunks)}));
	  std::vector<std::thread> threads;
	  for (unsigned k = 1; k < n_threads; ++k) threads.emplace_back(work);
	  work();
	  for (auto& th : threads) th.join();
	  return ok.load();
  }
#endif  // defined(NNUE_FT_INT8_ROWS)
} // namespace Eval::NNUE
} // namespace YaneuraOu

#endif  // defined(EVAL_NNUE)

#endif // #ifndef NNUE_COMMON_H_INCLUDED
