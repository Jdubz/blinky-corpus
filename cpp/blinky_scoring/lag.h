// The constant lag between a run's detections and the labels, and where it came from
// (blinky_scoring/lag.py; its docstring has the method and the evidence for the windows). Best
// first: the caller's measured lag (cross-checked against the music), else the lag on a 10 ms grid
// that matches the most labels one-to-one within the rig's window (periodic ties, McNemar's test,
// go to the rig's typical lag), refined by estimate_audio_latency; else the caller's fallback.
//
// Same semantics as the Python, operation for operation. The Python also logs a warning for a
// fallback, an ambiguous lag and a disputed measured lag; here that text is only in `note`.
//
// C++ only (the Python scorer is being retired, so it has no copy; CPP_ONLY_LAG_KEYS): how tightly
// the music pins the measured lag's cross-check.
//   - lagCheckWidthMs: the width of the check's 95% bootstrap percentile interval (Efron &
//     Tibshirani 1993, ch. 13; Zoubir & Boashash 1998, the bootstrap for signal-processing
//     estimators with no closed-form error): the run's detections resampled with replacement
//     CHECK_RESAMPLES times, the whole check (search_lag and refine) redone on each, and the span
//     between the 2.5% and 97.5% quantiles of the checks. A resample the music gives no check for
//     counts as unbounded; if one falls inside the interval the width is null (unbounded). The
//     check is an argmax followed by a histogram mode, so it has no closed-form error (no peak
//     curvature or Cramer-Rao bound as for a smooth cross-correlation), and it fails two ways: a
//     flat top of the match count (a plateau ~140 ms wide, any point of it the argmax) and, under
//     one sharp coarse peak, a refinement histogram with two modes tens of ms apart. The
//     bootstrap sees both; a test on the coarse grid sees only the first. On the test box's
//     captures (2026-12-25: two staging jobs, all 18 tracks on both chips, 360 runs) the width was
//     1-21 ms on every run of the ten tracks whose check repeats run to run (within +-11 ms), and
//     47-121 ms (nRF) and 88-90 ms (S3) on techno-minimal-emotion, whose check jumps between modes
//     40-90 ms apart. The statistic tried first, the span of the
//     check window's grid lags whose matched labels McNemar's test can't tell from the best
//     lag's, was 10-80 ms on those ten tracks against 10-130 ms (nRF) and 0-10 ms (S3) on that
//     one: no threshold separates them.
//   - lagCheckAmbiguous, lagCheckRunnerUpMs: the check's own search_lag result: another peak of
//     the match count in the check window, at least 2 x tol away, that McNemar's test can't tell
//     from the best. The bootstrap can miss this one (every resample breaks the tie towards the
//     measured lag the same way), so a consumer reads both.
// All three are null without a check (an estimated or fallback lag, or no lag near the measured
// one).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "json.h"
#include "mutant.h"
#include "numeric.h"
#include "onset_scoring.h"

namespace blinky_scoring {

// Where the lag comes from (LagEstimate::source).
inline constexpr const char* MEASURED = "measured";
inline constexpr const char* ESTIMATED = "estimated";
inline constexpr const char* FALLBACK = "fallback";

inline constexpr long long GRID_MS = 10;
inline constexpr long long MIN_MATCHES = 3;
inline constexpr double CHECK_HALF_WIDTH_MS = 100.0;
inline constexpr double AMBIGUITY_ALPHA = 0.05;
// The check's bootstrap: resamples (Efron & Tibshirani's 1000 for a percentile interval), the
// interval's level (1 - AMBIGUITY_ALPHA) and a fixed seed, so a run always gets the same width.
inline constexpr int CHECK_RESAMPLES = 1000;
inline constexpr std::uint64_t CHECK_SEED = 0;

// The keys LagEstimate::as_dict() writes that the Python's doesn't: a parity check comparing the
// two key for key leaves exactly these out.
inline constexpr const char* CPP_ONLY_LAG_KEYS[] = {"lagCheckWidthMs", "lagCheckAmbiguous",
                                                    "lagCheckRunnerUpMs"};

// A detection as the drum scorer takes it: (time_s, strength).
using Detection = std::pair<double, double>;

// The window of lags the rig can produce, and its typical lag (where a tie between aliases goes).
struct LagSearch {
  double lo_ms;
  double hi_ms;
  double prior_ms;
};

// Simulated runs (the audio fed straight in): the detector's own few frames.
inline constexpr LagSearch SIMULATED{-50.0, 300.0, 0.0};
// Acoustic runs on the test box whose start wasn't measured, by the player that ran.
inline constexpr LagSearch ACOUSTIC_FFPLAY{100.0, 700.0, 270.0};
inline constexpr LagSearch ACOUSTIC_ALSA{100.0, 700.0, 220.0};

// The window and prior for an acoustic box run played by `player` ("alsa" or "ffplay"). An unknown
// player throws: a guessed prior would resolve every periodic track's tie the wrong way.
inline LagSearch acoustic_search(std::string_view player) {
  if (player == "alsa") return ACOUSTIC_ALSA;
  if (player == "ffplay") return ACOUSTIC_FFPLAY;
  json::Value p{std::string(player)};
  throw std::runtime_error("unknown audio player " + json::py_repr(&p) +
                           ": expected one of ['alsa', 'ffplay']");
}

namespace detail {

// Unsigned big integers, little-endian 32-bit limbs: just enough for an exact binomial tail.
class BigUint {
 public:
  explicit BigUint(std::uint32_t v = 0) {
    if (v) limbs_.push_back(v);
  }
  void add(const BigUint& o) {
    if (o.limbs_.size() > limbs_.size()) limbs_.resize(o.limbs_.size(), 0);
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < limbs_.size(); ++i) {
      std::uint64_t s = carry + limbs_[i] + (i < o.limbs_.size() ? o.limbs_[i] : 0);
      limbs_[i] = static_cast<std::uint32_t>(s);
      carry = s >> 32;
    }
    if (carry) limbs_.push_back(static_cast<std::uint32_t>(carry));
  }
  void mul_small(std::uint32_t m) {
    std::uint64_t carry = 0;
    for (auto& l : limbs_) {
      std::uint64_t p = static_cast<std::uint64_t>(l) * m + carry;
      l = static_cast<std::uint32_t>(p);
      carry = p >> 32;
    }
    if (carry) limbs_.push_back(static_cast<std::uint32_t>(carry));
    trim();
  }
  // Exact division (the remainder must be 0, as in C(n, i) * (n - i) / (i + 1)).
  void div_small_exact(std::uint32_t d) {
    std::uint64_t rem = 0;
    for (std::size_t i = limbs_.size(); i-- > 0;) {
      std::uint64_t cur = (rem << 32) | limbs_[i];
      limbs_[i] = static_cast<std::uint32_t>(cur / d);
      rem = cur % d;
    }
    if (rem) throw std::logic_error("BigUint: inexact division");
    trim();
  }
  // this / 2^n as the nearest double (half to even), as Python's int / int is.
  double ldexp_neg(long long n) const {
    if (limbs_.empty()) return 0.0;
    long long bits = static_cast<long long>(limbs_.size()) * 32;
    for (std::uint32_t top = limbs_.back(); !(top & 0x80000000u); top <<= 1) --bits;
    // The top 64 bits (zero-padded) and whether any bit below them is set.
    std::uint64_t top64 = 0;
    bool sticky = false;
    for (long long b = bits - 1, k = 63; b >= 0; --b, --k) {
      bool bit = (limbs_[static_cast<std::size_t>(b / 32)] >> (b % 32)) & 1u;
      if (k >= 0) {
        if (bit) top64 |= std::uint64_t(1) << k;
      } else if (bit) {
        sticky = true;
        break;
      }
    }
    std::uint64_t mant = top64 >> 11;  // 53 bits
    std::uint64_t rest = top64 & 0x7FF;
    long long exp = bits - 53;  // mant's unit
    if (rest > 0x400 || (rest == 0x400 && (sticky || (mant & 1)))) {
      ++mant;
      if (mant >> 53) {
        mant >>= 1;
        ++exp;
      }
    }
    // Exact unless the result is subnormal (far below any threshold it is compared with).
    return std::ldexp(static_cast<double>(mant), static_cast<int>(std::max(exp - n, -100000LL)));
  }

 private:
  void trim() {
    while (!limbs_.empty() && limbs_.back() == 0) limbs_.pop_back();
  }
  std::vector<std::uint32_t> limbs_;
};

}  // namespace detail

// Two-sided exact McNemar p-value for b vs c discordant pairs (binomial, p = 1/2), exact in integers
// as the Python's (no overflow at thousands of pairs).
inline double mcnemar_p(long long b, long long c) {
  long long n = b + c;
  if (n == 0) return 1.0;
  long long k = std::min(b, c);
  detail::BigUint term(1);  // C(n, 0)
  detail::BigUint sum(1);
  for (long long i = 0; i < k; ++i) {  // C(n, i + 1) = C(n, i) * (n - i) / (i + 1)
    term.mul_small(static_cast<std::uint32_t>(n - i));
    term.div_small_exact(static_cast<std::uint32_t>(i + 1));
    sum.add(term);
  }
  if (!BS_MUTANT(10)) sum.mul_small(2);
  return std::min(1.0, sum.ldexp_neg(n));
}

namespace detail {

// Size of the maximum one-to-one matching of two sorted lists within +-tol (greedy in time order
// is optimal for equal windows on a line). Fills `matched_refs` (indices into ref) and
// `matched_ests` (the index into est each of those was matched to, in the same order) if given.
inline long long match_sorted(const std::vector<double>& est, const std::vector<double>& ref,
                              double tol, std::vector<std::size_t>* matched_refs = nullptr,
                              std::vector<std::size_t>* matched_ests = nullptr) {
  std::size_t j = 0;
  long long n = 0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    double r = ref[i];
    while (j < est.size() && est[j] < r - tol) ++j;
    bool hit = BS_MUTANT(1) ? (j < est.size() && est[j] < r + tol)
                            : (j < est.size() && est[j] <= r + tol);
    if (hit) {
      ++n;
      if (matched_ests) matched_ests->push_back(BS_MUTANT(53) ? j + 1 : j);
      ++j;
      if (matched_refs) matched_refs->push_back(i);
    } else if (BS_MUTANT(8) && j < est.size()) {
      ++j;
    }
  }
  return n;
}

inline std::vector<long long> grid(double lo, double hi) {
  if (!std::isfinite(lo) || !std::isfinite(hi))
    throw std::runtime_error(std::isnan(lo) || std::isnan(hi)
                                 ? "cannot convert float NaN to integer"
                                 : "cannot convert float infinity to integer");
  auto start = static_cast<long long>(std::ceil(lo / GRID_MS)) * GRID_MS;
  auto stop = static_cast<long long>(std::floor(hi / GRID_MS)) * GRID_MS;
  std::vector<long long> out;
  for (long long l = start; l <= stop; l += GRID_MS) out.push_back(l);
  return out;
}

struct Peak {
  long long lag;  // centre of the plateau (ms, on the grid)
  long long first;
  long long last;
  long long n;  // one-to-one matches
};

// Local maxima of the match count (plateaus with lower or no neighbours), best first, each at
// least `sep_ms` from every better one.
inline std::vector<Peak> peaks(const std::vector<long long>& lags,
                               const std::vector<long long>& counts, double sep_ms) {
  std::vector<Peak> plateaus;
  std::size_t i = 0;
  while (i < lags.size()) {
    std::size_t j = i;
    while (j + 1 < lags.size() && counts[j + 1] == counts[i]) ++j;
    long long left = i > 0 ? counts[i - 1] : -1;
    long long right = j + 1 < lags.size() ? counts[j + 1] : -1;
    if (counts[i] > left && counts[i] > right)
      plateaus.push_back({lags[(i + j) / 2], lags[i], lags[j], counts[i]});
    i = j + 1;
  }
  std::stable_sort(plateaus.begin(), plateaus.end(), [](const Peak& a, const Peak& b) {
    if (a.n != b.n) return a.n > b.n;
    long long wa = a.last - a.first, wb = b.last - b.first;
    if (wa != wb) return wa > wb;
    return a.first < b.first;
  });
  std::vector<Peak> kept;
  for (const auto& p : plateaus) {
    bool apart = true;
    for (const auto& k : kept)
      if (!(p.last < k.first - sep_ms || p.first > k.last + sep_ms)) {
        apart = false;
        break;
      }
    if (apart) kept.push_back(p);
  }
  return kept;
}

inline std::vector<double> shifted(const std::vector<double>& det, long long lag) {
  std::vector<double> out;
  out.reserve(det.size());
  for (double t : det) out.push_back(t - static_cast<double>(lag) / 1000.0);
  return out;
}

}  // namespace detail

struct SearchResult {
  long long lag;  // the chosen coarse lag (ms, on the grid)
  long long matches;
  std::optional<long long> runner_up;  // the best other peak (among the tied ones when ambiguous)
  std::optional<long long> runner_up_matches;
  bool ambiguous;  // other peaks the music can't tell from the best one
};

// The coarse lag for `det_s - lag` against `ref_s`: the peak of the one-to-one match count over the
// grid in `search`'s window. Peaks McNemar's test can't tell from the best (p >= AMBIGUITY_ALPHA) tie
// with it: the run is ambiguous and the tied peak nearest `search.prior_ms` is chosen. nullopt when
// no lag reaches MIN_MATCHES.
inline std::optional<SearchResult> search_lag(const std::vector<double>& det_s,
                                              const std::vector<double>& ref_s,
                                              const LagSearch& search, double tol_s) {
  std::vector<double> det = det_s;
  std::vector<double> ref = ref_s;
  std::stable_sort(det.begin(), det.end());
  std::stable_sort(ref.begin(), ref.end());
  std::vector<long long> lags = detail::grid(search.lo_ms, search.hi_ms);
  if (lags.empty() || det.empty() || ref.empty()) return std::nullopt;
  std::vector<long long> counts;
  for (long long lag : lags) counts.push_back(detail::match_sorted(detail::shifted(det, lag), ref, tol_s));
  if (*std::max_element(counts.begin(), counts.end()) < MIN_MATCHES) return std::nullopt;
  std::vector<detail::Peak> pk = detail::peaks(lags, counts, 2.0 * tol_s * 1000.0);
  const detail::Peak best = pk[0];

  auto matched = [&](long long lag) {
    std::vector<std::size_t> m;
    detail::match_sorted(detail::shifted(det, lag), ref, tol_s, &m);
    return m;  // sorted
  };
  auto minus = [](const std::vector<std::size_t>& a, const std::vector<std::size_t>& b) {
    std::vector<std::size_t> out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return static_cast<long long>(out.size());
  };
  const std::vector<std::size_t> at_best = matched(best.lag);
  std::vector<std::size_t> tied{0};  // indices into pk
  for (std::size_t i = 1; i < pk.size(); ++i) {
    std::vector<std::size_t> m = matched(pk[i].lag);
    if (mcnemar_p(minus(at_best, m), minus(m, at_best)) >= AMBIGUITY_ALPHA) tied.push_back(i);
  }
  auto dist = [&](const detail::Peak& p) {
    return std::fabs(static_cast<double>(p.lag) - search.prior_ms);
  };
  // min(tied, key=(|lag - prior|, -n)): the first minimum.
  std::size_t chosen = tied[0];
  if (!BS_MUTANT(15)) {
    for (std::size_t i : tied) {
      const auto& p = pk[i];
      const auto& c = pk[chosen];
      if (dist(p) < dist(c) || (dist(p) == dist(c) && -p.n < -c.n)) chosen = i;
    }
  }
  std::vector<std::size_t> others;
  if (tied.size() > 1) {
    for (std::size_t i : tied)
      if (i != chosen) others.push_back(i);
  } else {
    for (std::size_t i = 0; i < pk.size(); ++i)
      if (i != chosen) others.push_back(i);
  }
  // max(others, key=(n, -|lag - prior|)): the first maximum.
  std::optional<std::size_t> ru;
  for (std::size_t i : others) {
    if (!ru) {
      ru = i;
      continue;
    }
    const auto& p = pk[i];
    const auto& r = pk[*ru];
    if (p.n > r.n || (p.n == r.n && -dist(p) > -dist(r))) ru = i;
  }
  SearchResult out{pk[chosen].lag, pk[chosen].n, std::nullopt, std::nullopt, tied.size() > 1};
  if (ru) {
    out.runner_up = pk[*ru].lag;
    out.runner_up_matches = pk[*ru].n;
  }
  return out;
}

namespace detail {

// The coarse lag plus the nearest-label histogram estimate of what's left, kept only if within the
// match tolerance of the coarse lag.
inline double refine(const std::vector<Detection>& det, const std::vector<double>& ref_s,
                     long long coarse_ms, double duration_s, double tol_s) {
  std::vector<OnsetDetection> d;
  d.reserve(det.size());
  for (const auto& [t, s] : det)
    d.push_back({rounded_product(t, 1000.0) - static_cast<double>(coarse_ms), s});
  std::vector<GtHit> hits;
  hits.reserve(ref_s.size());
  for (double t : ref_s) hits.push_back({t, 1.0, true});
  std::optional<double> fine = estimate_audio_latency(d, hits, duration_s * 1000.0);
  if (!fine || std::fabs(*fine) > tol_s * 1000.0) return static_cast<double>(coarse_ms);
  return static_cast<double>(coarse_ms) + *fine;
}

// The measured lag's cross-check: the music's lag in `check_search` (search_lag), refined.
struct Check {
  std::optional<SearchResult> found;
  std::optional<double> ms;  // set exactly when found is
};

inline Check check_lag(const std::vector<Detection>& detections, const std::vector<double>& ref_s,
                       const LagSearch& check_search, double duration_s, double tol_s) {
  std::vector<double> det_s;
  det_s.reserve(detections.size());
  for (const auto& d : detections) det_s.push_back(d.first);
  Check c;
  c.found = search_lag(det_s, ref_s, check_search, tol_s);
  if (c.found) c.ms = refine(detections, ref_s, c.found->lag, duration_s, tol_s);
  return c;
}

// The width (ms) of the check's 95% bootstrap percentile interval (the file's header): nullopt when
// it is unbounded (more than the interval's tail of resamples gave no check).
inline std::optional<double> check_width(const std::vector<Detection>& detections,
                                         const std::vector<double>& ref_s,
                                         const LagSearch& check_search, double duration_s,
                                         double tol_s) {
  const auto n = static_cast<long long>(detections.size());
  if (n == 0) return std::nullopt;
  SplitMix64 rng(CHECK_SEED);
  std::vector<double> checks;
  checks.reserve(CHECK_RESAMPLES);
  std::vector<Detection> resample(detections.size());
  for (int b = 0; b < CHECK_RESAMPLES; ++b) {
    for (long long i = 0; i < n; ++i)
      resample[static_cast<std::size_t>(i)] =
          detections[static_cast<std::size_t>(BS_MUTANT(38) ? i : rng.integers(0, n))];
    const std::optional<double> c = check_lag(resample, ref_s, check_search, duration_s, tol_s).ms;
    if (c)
      checks.push_back(*c);
    else if (!BS_MUTANT(40))
      checks.push_back(std::numeric_limits<double>::infinity());
  }
  if (checks.empty()) return std::nullopt;  // only under mutant 40: every resample is unbounded
  std::stable_sort(checks.begin(), checks.end());
  // Equal tails: `tail` resamples below the interval and `tail` above (25 of 1000 each).
  const auto tail = static_cast<std::size_t>(
      std::llround(AMBIGUITY_ALPHA / 2 * static_cast<double>(checks.size())));
  const double lo = checks[tail];
  const double hi = checks[checks.size() - 1 - tail];
  if (!std::isfinite(hi)) return std::nullopt;
  return hi - lo;
}

}  // namespace detail

// The lag a run is scored at, and the evidence for it.
struct LagEstimate {
  double lag_ms = 0.0;
  std::string source;  // MEASURED, ESTIMATED or FALLBACK
  LagSearch search{};  // the lags searched (for MEASURED: the cross-check's, around it)
  long long matches = 0;  // one-to-one matches at the coarse lag (0 for FALLBACK)
  std::optional<double> runner_up_ms;  // best lag >= 2 x tolerance from the chosen one
  std::optional<long long> runner_up_matches;
  bool ambiguous = false;           // the music can't tell lag_ms from runner_up_ms
  std::optional<double> check_ms;   // MEASURED only: the music's lag near the measured one
  // MEASURED with a check only (C++ only: the file's header): how tightly the music pins check_ms.
  std::optional<double> check_width_ms;  // its 95% bootstrap interval's width; nullopt: unbounded
  std::optional<bool> check_ambiguous;   // the check's search_lag can't tell two peaks apart
  std::optional<double> check_runner_up_ms;
  std::optional<std::string> note;  // why it fell back, or what disagreed

  static LagEstimate make(double lag_ms, const char* source, const LagSearch& search,
                          long long matches) {
    LagEstimate e;
    e.lag_ms = lag_ms;
    e.source = source;
    e.search = search;
    e.matches = matches;
    return e;
  }

  // LagEstimate.as_dict(): the same keys, order and rounding, plus CPP_ONLY_LAG_KEYS after
  // lagCheckMs.
  json::Value as_dict() const {
    using json::Value;
    Value out = Value::object();
    out.set("lagMs", Value::number(json::py_round(lag_ms, 1)));
    out.set("lagSource", Value(source));
    out.set("lagWindowMs", Value::array({Value::number(search.lo_ms), Value::number(search.hi_ms)}));
    out.set("lagPriorMs", Value::number(search.prior_ms));
    out.set("lagMatches", Value::integer(matches));
    out.set("lagRunnerUpMs",
            runner_up_ms ? Value::number(json::py_round(*runner_up_ms, 1)) : Value());
    out.set("lagRunnerUpMatches", runner_up_matches ? Value::integer(*runner_up_matches) : Value());
    out.set("lagAmbiguous", Value(ambiguous));
    out.set("lagCheckMs", check_ms ? Value::number(json::py_round(*check_ms, 1)) : Value());
    out.set("lagCheckWidthMs",
            check_width_ms ? Value::number(json::py_round(*check_width_ms, 1)) : Value());
    out.set("lagCheckAmbiguous", check_ambiguous ? Value(*check_ambiguous) : Value());
    out.set("lagCheckRunnerUpMs",
            check_runner_up_ms ? Value::number(json::py_round(*check_runner_up_ms, 1)) : Value());
    out.set("lagNote", note ? Value(*note) : Value());
    return out;
  }
};

// The lag to score `detections` (time_s, strength) against `ref_s` at: measured, else estimated
// within `search`, else `fallback_ms` (lag.py's estimate_lag).
inline LagEstimate estimate_lag(const std::vector<Detection>& detections,
                                const std::vector<double>& ref_s, double duration_s,
                                const LagSearch& search, double tol_s,
                                std::optional<double> measured_ms = std::nullopt,
                                double fallback_ms = 0.0) {
  std::vector<double> det_s;
  det_s.reserve(detections.size());
  for (const auto& d : detections) det_s.push_back(d.first);
  if (measured_ms) {
    const double m = *measured_ms;
    const LagSearch check_search{m - CHECK_HALF_WIDTH_MS, m + CHECK_HALF_WIDTH_MS, m};
    const detail::Check c = detail::check_lag(detections, ref_s, check_search, duration_s, tol_s);
    const std::optional<SearchResult>& found = c.found;
    const std::optional<double>& check = c.ms;
    std::optional<std::string> note;
    if (!check)
      note = "the music gave no lag near the measured one to check it against";
    else if (std::fabs(*check - m) > tol_s * 1000.0)
      note = "the music's lag (" + json::format_fixed(*check, 0) +
             " ms) disagrees with the measured one";
    LagEstimate out = LagEstimate::make(m, MEASURED, check_search, found ? found->matches : 0);
    out.check_ms = check;
    if (found) {
      out.check_width_ms =
          detail::check_width(detections, ref_s, check_search, duration_s, tol_s);
      out.check_ambiguous = BS_MUTANT(39) ? false : found->ambiguous;
      if (found->runner_up) out.check_runner_up_ms = static_cast<double>(*found->runner_up);
    }
    out.note = note;
    return out;
  }
  std::optional<SearchResult> found = search_lag(det_s, ref_s, search, tol_s);
  if (!found) {
    LagEstimate out = LagEstimate::make(fallback_ms, BS_MUTANT(11) ? ESTIMATED : FALLBACK, search, 0);
    out.note = "fewer than " + std::to_string(MIN_MATCHES) +
               " detections match a label at any lag in " + json::format_fixed(search.lo_ms, 0) +
               ".." + json::format_fixed(search.hi_ms, 0) + " ms; scored at the fallback " +
               json::format_fixed(fallback_ms, 0) + " ms";
    return out;
  }
  const double lag = detail::refine(detections, ref_s, found->lag, duration_s, tol_s);
  LagEstimate out = LagEstimate::make(lag, ESTIMATED, search, found->matches);
  if (found->runner_up) out.runner_up_ms = static_cast<double>(*found->runner_up);
  out.runner_up_matches = found->runner_up_matches;
  out.ambiguous = found->ambiguous;
  if (found->ambiguous) {
    auto opt_int = [](const std::optional<long long>& v) {
      return v ? std::to_string(*v) : std::string("None");
    };
    out.note = "lag " + json::format_fixed(lag, 0) + " ms (" + std::to_string(found->matches) +
               " matches) and " + opt_int(found->runner_up) + " ms (" +
               opt_int(found->runner_up_matches) +
               ") aren't told apart (McNemar p >= 0.05): periodic drums; took the one nearer the "
               "rig's typical " +
               json::format_fixed(search.prior_ms, 0) + " ms. Measure the lag to rank this run";
  }
  return out;
}

}  // namespace blinky_scoring
