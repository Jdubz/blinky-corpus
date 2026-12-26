// numpy's arithmetic, operation for operation, where the Python scorer's result depends on it: the
// pattern lock (pattern_lock.h) and the track grid (track_grid.h) sum, average, round and wrap with
// numpy, and the C++ must give the same doubles.
//
// - np_sum: numpy's pairwise summation of a contiguous float64 array (ndarray.sum(), np.sum):
//   blocks of 8 partial sums up to 128 elements, halves (rounded down to a multiple of 8) above, the
//   identity 0.0 added first. Order matters: a plain loop differs in the last bits.
// - np_mean_unit_phasor: abs and angle of np.mean(np.exp(2j * np.pi * t / d)) as numpy computes it:
//   the phase is (2 pi t) * (1 / d) (numpy's complex-by-real division multiplies by the reciprocal),
//   cos and sin from libm (glibc's cexp with a zero real part), the real and imaginary parts summed
//   pairwise (4 partial sums of complex values up to 64), then each multiplied by 1 / n. abs() of
//   the numpy scalar is libm's hypot, np.angle libm's atan2.
// - np_mod: np.mod / Python's % on floats (the result takes the divisor's sign).
// - np_rint: np.round(x) (half to even), Python's round() to an integer.
// - mul: a product rounded to a double before the add that follows it (no FMA contraction).
// - SplitMix64: the seeded generator for the scorer's random draws (not numpy's: see the class).
//
// Checked against numpy 2.2 bit for bit (tests/test_pattern_lock.cpp has the hand cases; the parity
// harness the rest). Compile without -ffast-math.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "onset_scoring.h"  // detail::rounded_product, kNaN

namespace blinky_scoring {

inline constexpr double kPi = 3.141592653589793;  // np.pi

namespace detail {

// a * b, rounded before use (see onset_scoring.h's rounded_product).
inline double mul(double a, double b) { return rounded_product(a, b); }

// numpy's pairwise_sum_DOUBLE on a[0..n).
inline double pairwise_sum(const double* a, std::size_t n) {
  if (n < 8) {
    double res = 0.0;
    for (std::size_t i = 0; i < n; ++i) res += a[i];
    return res;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::size_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] += a[i + static_cast<std::size_t>(j)];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res += a[i];
    return res;
  }
  std::size_t n2 = n / 2;
  n2 -= n2 % 8;
  return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

// numpy's CDOUBLE pairwise sum, one component: x[0..n) are the real (or imaginary) parts of n
// complex values (numpy counts 2n doubles: under 8 a loop, up to 128 four partial sums).
inline double complex_pairwise_sum(const double* x, std::size_t n) {
  if (2 * n < 8) {
    double res = -0.0;
    for (std::size_t i = 0; i < n; ++i) res += x[i];
    return res;
  }
  if (2 * n <= 128) {
    double r[4] = {x[0], x[1], x[2], x[3]};
    std::size_t i = 4;
    for (; i < n - (n % 4); i += 4)
      for (int j = 0; j < 4; ++j) r[j] += x[i + static_cast<std::size_t>(j)];
    double res = (r[0] + r[1]) + (r[2] + r[3]);
    for (; i < n; ++i) res += x[i];
    return res;
  }
  std::size_t h = n;  // (2n) / 2 doubles
  h -= h % 8;
  return complex_pairwise_sum(x, h / 2) + complex_pairwise_sum(x + h / 2, n - h / 2);
}

}  // namespace detail

// ndarray.sum() of a float64 array.
inline double np_sum(const std::vector<double>& a) { return 0.0 + detail::pairwise_sum(a.data(), a.size()); }

// np.mean of a non-empty float64 array.
inline double np_mean(const std::vector<double>& a) {
  if (a.empty()) throw std::runtime_error("np_mean of an empty array");
  return np_sum(a) / static_cast<double>(a.size());
}

// The mean of exp(2 pi i t / d) over t, as numpy computes np.mean(np.exp(2j * np.pi * t / d)).
struct Phasor {
  double re;
  double im;
  double abs() const { return std::hypot(re, im); }    // abs() of the numpy scalar
  double angle() const { return std::atan2(im, re); }  // np.angle
};

inline Phasor np_mean_unit_phasor(const std::vector<double>& t, double d) {
  if (t.empty()) throw std::runtime_error("np_mean_unit_phasor of an empty array");
  const double two_pi = 2.0 * kPi;
  const double inv = 1.0 / d;
  std::vector<double> re(t.size()), im(t.size());
  for (std::size_t i = 0; i < t.size(); ++i) {
    double x = detail::mul(two_pi * t[i], inv);
    re[i] = std::cos(x);
    im[i] = std::sin(x);
  }
  const double sr = 0.0 + detail::complex_pairwise_sum(re.data(), re.size());
  const double si = 0.0 + detail::complex_pairwise_sum(im.data(), im.size());
  const double scl = 1.0 / static_cast<double>(t.size());
  return {detail::mul(sr, scl), detail::mul(si, scl)};
}

// np.mod(a, b) for floats (Python's a % b).
inline double np_mod(double a, double b) {
  double m = std::fmod(a, b);
  if (m != 0.0) {
    if ((b < 0) != (m < 0)) m += b;
  } else {
    m = std::copysign(0.0, b);
  }
  return m;
}

// np.round(x) / Python's round(x): to the nearest integer, half to even.
inline double np_rint(double x) { return std::nearbyint(x); }

// Python's floor division and modulo on integers.
inline long long floor_div(long long a, long long b) {
  long long q = a / b;
  if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
  return q;
}
inline long long floor_mod(long long a, long long b) { return a - floor_div(a, b) * b; }

// np.searchsorted(sorted, x, side="left") / side="right".
inline std::size_t search_left(const std::vector<double>& sorted, double x) {
  return static_cast<std::size_t>(std::lower_bound(sorted.begin(), sorted.end(), x) - sorted.begin());
}
inline std::size_t search_right(const std::vector<double>& sorted, double x) {
  return static_cast<std::size_t>(std::upper_bound(sorted.begin(), sorted.end(), x) - sorted.begin());
}

// np.median of a non-empty array (the two middle values' mean for an even count).
inline double np_median(std::vector<double> a) {
  if (a.empty()) throw std::runtime_error("np_median of an empty array");
  std::sort(a.begin(), a.end());
  std::size_t n = a.size();
  if (n % 2) return a[n / 2];
  return (a[n / 2 - 1] + a[n / 2]) / 2.0;
}

// A seeded SplitMix64 (Steele, Lea & Flood 2014; the reference constants of Vigna's splitmix64.c):
// the scorer's generator wherever it draws random numbers (the pattern lock's null, where the
// Python draws from numpy's default_rng, and the lag check's bootstrap, lag.h).
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed = 0) : s_(seed) {}
  std::uint64_t next() {
    std::uint64_t z = (s_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  // Uniform in [0, 1): the top 53 bits.
  double uniform01() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double uniform(double lo, double hi) { return lo + detail::mul(hi - lo, uniform01()); }
  // Uniform integer in [lo, hi) (rejection: no modulo bias). hi > lo.
  long long integers(long long lo, long long hi) {
    if (hi <= lo) throw std::runtime_error("integers: high <= low");
    const std::uint64_t range = static_cast<std::uint64_t>(hi - lo);
    const std::uint64_t limit = std::numeric_limits<std::uint64_t>::max() -
                                std::numeric_limits<std::uint64_t>::max() % range;
    std::uint64_t x;
    do x = next();
    while (x >= limit);
    return lo + static_cast<long long>(x % range);
  }

 private:
  std::uint64_t s_;
};

}  // namespace blinky_scoring
