// The pattern lock score (blinky-firmware docs/COUPLED_RHYTHM_PLAN_2026_12.md section 4.26; the
// owner's north star, 2026-12-08): does a predictor lock in with the music's repetition, keep the
// lock, and get it back after a break. A port of blinky-firmware tests/tracker/confidence_study.py's
// pattern lock (pattern_anchors .. pattern_lock) and the window grid and helpers it uses
// (span_window_starts, window_starts' grid, place, pair_index, horizon_predictions).
//
// Truth is anchors: the human kicks and snares as one deduplicated set (pattern_anchors). Each
// predictor predicts at the tracker's own cycles and is scored
//   (a) by the lock F over the anchors, counted per T3 window (lock_windows) and summed over the
//       track (micro_f), read above its own chance level: PL = F - F0, F0 the same score with every
//       cycle rotated by its own uniform whole number of the music's 16ths (rot-16ths), taken
//       exactly (expected_lock_windows) or from the caller's draws; windows with no anchor read
//       counted (f) and left out (u); minor hits and unlabelled repeats are don't-care;
//   (b) by the re-lock time after each boundary (relock), and the lock share (lock_share);
//   (c) by each boundary's entry hit (relock's entry_hit).
//
// Same semantics as the Python, operation for operation, in numpy's arithmetic (numeric.h): the
// exact chance level and every real score are identical to the last bit. Where the Python draws
// random numbers (numpy's default_rng(SEED): the phase draws' generators and the sampled fallback of
// the exact null past EXACT_MAX_STATES), this port draws from a seeded SplitMix64 (Steele, Lea &
// Flood 2014; the reference constants of Vigna's splitmix64.c), so those paths agree with the
// Python in distribution, not draw for draw. NaN is quiet_NaN (no -ffast-math), None nullopt, the
// ValueErrors std::runtime_errors with the same messages.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "drum_scoring.h"
#include "json.h"
#include "labels.h"
#include "mutant.h"
#include "numeric.h"

namespace blinky_scoring {

// confidence_study's grid and the pattern lock's constants.
inline constexpr double PL_WARMUP_S = 10.0;  // run_tracker_eval.WARMUP_S: windows start here
inline constexpr double WIN_S = 4.0;
inline constexpr double HOP_S = 1.0;
inline constexpr int NULL_DRAWS = 20;
inline constexpr std::size_t EXACT_MAX_STATES = 100000;
inline constexpr int EXACT_SAMPLED_DRAWS = 4000;
inline constexpr double PL_TOL = DRUM_TOL_SEC;  // +-50 ms one-to-one, T3's match
inline constexpr double DEDUP_S = 0.050;
inline constexpr double BREAK_GAP_S = 6.0;
inline constexpr double MERGE_S = 3.0;
inline constexpr int LOCK_K = 3;
inline constexpr double TAU_CAP_S = 30.0;
inline constexpr double W_E_FIXED = 8.0;
inline constexpr double FOTF_SHARE = 0.75;
inline constexpr std::uint64_t PL_SEED = 0;
inline constexpr double EPS_T = 1e-9;
inline constexpr double GRID_FIT_FLAG = 0.90;
inline constexpr double REPEAT_BEATS[] = {1.0, 2.0, 4.0};

// A seeded SplitMix64: the port's generator wherever the Python draws from numpy's default_rng.
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed = PL_SEED) : s_(seed) {}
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

// One tracker cycle on the label clock: its start, period, the times it predicts in its own cycle,
// and its bins (nb; only bin_phases reads it).
struct Cycle {
  double start;
  double period;
  std::vector<double> times;
  long long nb = 0;
};

struct Span {
  double lo = 0.0;
  double hi = 0.0;
  bool operator==(const Span& o) const { return lo == o.lo && hi == o.hi; }
};

// ---- the window grid ------------------------------------------------------------------------

// confidence_study.span_window_starts: every window start (label clock) from warm-up in HOP_S steps
// while the window fits before `end_label`.
inline std::vector<double> span_window_starts(double end_label) {
  std::vector<double> out;
  for (double w0 = PL_WARMUP_S; w0 + WIN_S <= end_label; w0 += HOP_S) out.push_back(w0);
  return out;
}

// confidence_study.place: bin b of nb sits b / nb of the period after the start.
inline std::vector<double> place(double start, double period_s, const std::vector<long long>& bins,
                                 long long nb) {
  std::vector<double> out;
  const double d = static_cast<double>(std::max<long long>(1, nb));
  for (long long b : bins) out.push_back(start + detail::mul(static_cast<double>(b) / d, period_s));
  return out;
}

// ---- matching -------------------------------------------------------------------------------

// confidence_study.pair_index: a maximum one-to-one matching within tol, as (ref index, est index),
// sorted by ref. `est` must be sorted. Closest pairs first, then augmenting paths (Kuhn's) from each
// unmatched ref, in the Python's exact visiting order (so the same pairs, not just as many).
inline std::vector<std::pair<std::size_t, std::size_t>> pair_index(const std::vector<double>& ref,
                                                                   const std::vector<double>& est,
                                                                   double tol) {
  const std::size_t n = ref.size();
  std::vector<std::vector<std::size_t>> nbr(n);
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t lo = BS_MUTANT(17) ? search_right(est, ref[i] - tol) : search_left(est, ref[i] - tol);
    std::size_t hi = BS_MUTANT(17) ? search_left(est, ref[i] + tol) : search_right(est, ref[i] + tol);
    for (std::size_t j = lo; j < hi; ++j) nbr[i].push_back(j);
    const double r = ref[i];
    std::stable_sort(nbr[i].begin(), nbr[i].end(),
                     [&](std::size_t a, std::size_t b) { return std::fabs(r - est[a]) < std::fabs(r - est[b]); });
  }
  struct Cand {
    double d;
    std::size_t i, j;
  };
  std::vector<Cand> cand;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j : nbr[i]) cand.push_back({std::fabs(ref[i] - est[j]), i, j});
  std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
    if (a.d != b.d) return a.d < b.d;
    if (a.i != b.i) return a.i < b.i;
    return a.j < b.j;
  });
  constexpr long long kNone = -1;
  std::vector<long long> of_ref(n, kNone), of_est(est.size(), kNone);
  for (const Cand& c : cand)
    if (of_ref[c.i] == kNone && of_est[c.j] == kNone) {
      of_ref[c.i] = static_cast<long long>(c.j);
      of_est[c.j] = static_cast<long long>(c.i);
    }
  if (!BS_MUTANT(18)) {
    std::vector<std::size_t> seen_at(est.size(), 0);  // the search that last saw each est (1-based)
    std::vector<std::pair<long long, long long>> parent(est.size());
    std::size_t search = 0;
    for (std::size_t i0 = 0; i0 < n; ++i0) {
      if (of_ref[i0] != kNone || nbr[i0].empty()) continue;
      ++search;
      std::vector<std::pair<std::size_t, std::size_t>> stack{{i0, 0}};  // (ref, next neighbour)
      long long end = kNone;
      while (!stack.empty() && end == kNone) {
        const std::size_t i = stack.back().first;
        bool pushed = false;
        while (stack.back().second < nbr[i].size()) {
          const std::size_t j = nbr[i][stack.back().second++];
          if (seen_at[j] == search) continue;
          seen_at[j] = search;
          parent[j] = {static_cast<long long>(i), of_ref[i]};
          if (of_est[j] == kNone) {
            end = static_cast<long long>(j);
          } else {
            stack.emplace_back(static_cast<std::size_t>(of_est[j]), 0);
          }
          pushed = true;
          break;
        }
        if (!pushed) stack.pop_back();
      }
      if (end == kNone) continue;
      long long j = end;
      while (j != kNone) {  // flip the path: each ref on it takes the est that reached it
        auto [i, prev] = parent[static_cast<std::size_t>(j)];
        of_ref[static_cast<std::size_t>(i)] = j;
        of_est[static_cast<std::size_t>(j)] = i;
        j = static_cast<std::size_t>(i) != i0 ? prev : kNone;
      }
    }
  }
  std::vector<std::pair<std::size_t, std::size_t>> out;
  for (std::size_t i = 0; i < n; ++i)
    if (of_ref[i] != kNone) out.emplace_back(i, static_cast<std::size_t>(of_ref[i]));
  return out;
}

// ---- truth: anchors and boundaries ------------------------------------------------------------

// The pattern lock's truth: one entry per musical event, sorted. t: the cluster's first hit; kick,
// snare: which classes the cluster holds.
struct Anchors {
  std::vector<double> t;
  std::vector<bool> kick;
  std::vector<bool> snare;
};

// confidence_study.pattern_anchors: the kicks and snares in non-chaining clusters (each later hit
// within `dedup` of the cluster's FIRST hit joins it).
inline Anchors pattern_anchors(const std::vector<double>& kicks, const std::vector<double>& snares,
                               double dedup = DEDUP_S) {
  std::vector<std::pair<double, int>> ev;
  for (double k : kicks) ev.emplace_back(k, 0);
  for (double s : snares) ev.emplace_back(s, 1);
  std::sort(ev.begin(), ev.end());
  Anchors out;
  double first = -std::numeric_limits<double>::infinity();
  for (const auto& [x, c] : ev) {
    if (x - first <= dedup + EPS_T) {  // within dedup of the cluster's first hit: the same event
      if (c == 0) out.kick.back() = true;
      if (c == 1) out.snare.back() = true;
      if (BS_MUTANT(19)) first = x;
      continue;
    }
    first = x;
    out.t.push_back(x);
    out.kick.push_back(c == 0);
    out.snare.push_back(c == 1);
  }
  return out;
}

// confidence_study.label_breaks: for every gap of at least `gap` between consecutive human kicks, the
// returning kick, at or after t_from.
inline std::vector<double> label_breaks(std::vector<double> kicks, double gap = BREAK_GAP_S,
                                        double t_from = PL_WARMUP_S) {
  std::sort(kicks.begin(), kicks.end());
  std::vector<double> out;
  for (std::size_t i = 1; i < kicks.size(); ++i) {
    const double a = kicks[i - 1], b = kicks[i];
    const bool is_gap = BS_MUTANT(20) ? b - a > gap + EPS_T : b - a >= gap - EPS_T;
    if (is_gap && b >= t_from) out.push_back(b);
  }
  return out;
}

struct OwnerMarker {
  double t;
  std::optional<std::string> type;
};

struct Boundary {
  double t;
  std::vector<std::string> sources;  // "label", "owner", or both (sorted)
  std::optional<std::string> type;   // the owner marker's type
};

// confidence_study.lock_boundaries: each label break, in time order, merges with the nearest owner
// marker not yet merged within `merge` s (a tie: the earlier marker), taking its time and type.
inline std::vector<Boundary> lock_boundaries(std::vector<double> breaks, std::vector<OwnerMarker> owner = {},
                                             double merge = MERGE_S) {
  std::stable_sort(owner.begin(), owner.end(),
                   [](const OwnerMarker& a, const OwnerMarker& b) { return a.t < b.t; });
  struct Rec {
    double t;
    std::set<std::string> src;
    std::optional<std::string> type;
  };
  std::vector<Rec> rec;
  for (const auto& m : owner) rec.push_back({m.t, {"owner"}, m.type});
  std::vector<bool> used(owner.size(), false);
  std::sort(breaks.begin(), breaks.end());
  for (double b : breaks) {
    long long best = -1;
    for (std::size_t i = 0; i < owner.size(); ++i) {
      const double d = std::fabs(owner[i].t - b);
      const bool out = BS_MUTANT(21) ? d >= merge : d > merge + EPS_T;
      if (used[i] || out) continue;
      if (best < 0 || d < std::fabs(owner[static_cast<std::size_t>(best)].t - b))
        best = static_cast<long long>(i);
    }
    if (best < 0) {
      rec.push_back({b, {"label"}, std::nullopt});
    } else {
      used[static_cast<std::size_t>(best)] = true;
      rec[static_cast<std::size_t>(best)].src.insert("label");
    }
  }
  std::stable_sort(rec.begin(), rec.end(), [](const Rec& a, const Rec& b) { return a.t < b.t; });
  std::vector<Boundary> out;
  for (const auto& r : rec) out.push_back({r.t, std::vector<std::string>(r.src.begin(), r.src.end()), r.type});
  return out;
}

// ---- predictions and the null's rotations -----------------------------------------------------

// confidence_study.horizon_predictions: at each cycle, its times extrapolated h - 1 periods (no
// later cycle read), sorted; the span from the first cycle's target to the end of the last's, in
// report order.
inline std::pair<std::vector<double>, Span> horizon_predictions(const std::vector<Cycle>& cycles, int h) {
  if (h < 1) throw std::runtime_error("horizon must be >= 1, not " + std::to_string(h));
  if (cycles.empty()) return {{}, {0.0, 0.0}};
  const double ext = static_cast<double>(BS_MUTANT(33) ? h : h - 1);
  std::vector<double> pred;
  for (const auto& c : cycles)
    for (double t : c.times) pred.push_back(t + detail::mul(ext, c.period));
  std::sort(pred.begin(), pred.end());
  const Cycle& a = cycles.front();
  const Cycle& b = cycles.back();
  return {pred, {a.start + detail::mul(static_cast<double>(h - 1), a.period),
                 b.start + detail::mul(static_cast<double>(h), b.period)}};
}

// confidence_study.rotate_cycles: each cycle's times moved by its own phase (s), wrapping within it:
// t -> start + ((t - start + phase) mod period).
inline std::vector<Cycle> rotate_cycles(const std::vector<Cycle>& cycles, const std::vector<double>& phases) {
  if (phases.size() != cycles.size())
    throw std::runtime_error(std::to_string(phases.size()) + " phases for " + std::to_string(cycles.size()) +
                             " cycles");
  std::vector<Cycle> out;
  for (std::size_t i = 0; i < cycles.size(); ++i) {
    Cycle c = cycles[i];
    for (double& t : c.times) t = c.start + np_mod(t - c.start + phases[i], c.period);
    out.push_back(std::move(c));
  }
  return out;
}

// The rotations of one group under rot-16ths: n = round(period / q), at least 1.
inline long long sixteenths_in(double period, double q) {
  return std::max<long long>(1, static_cast<long long>(np_rint(period / q)));
}

// The continuous null's draw: a uniform phase in [0, period) per cycle (a diagnostic).
inline std::vector<double> null_phases(const std::vector<Cycle>& cycles, SplitMix64& rng) {
  std::vector<double> out;
  for (const auto& c : cycles) out.push_back(rng.uniform(0.0, c.period));
  return out;
}

// rot-bins (a diagnostic): a uniform whole number of the cycle's own bins.
inline std::vector<double> bin_phases(const std::vector<Cycle>& cycles, SplitMix64& rng) {
  std::vector<double> out;
  for (const auto& c : cycles)
    out.push_back(c.nb > 0 ? static_cast<double>(rng.integers(0, c.nb)) * c.period / static_cast<double>(c.nb)
                           : 0.0);
  return out;
}

// rot-16ths, the deciding chance level: each cycle by a uniform whole number of the music's 16ths q.
inline std::vector<double> grid_phases(const std::vector<Cycle>& cycles, SplitMix64& rng, double q) {
  if (!(q > 0)) throw std::runtime_error("the 16th must be > 0 s, not " + json::repr(q));
  std::vector<double> out;
  for (const auto& c : cycles) out.push_back(static_cast<double>(rng.integers(0, sixteenths_in(c.period, q))) * q);
  return out;
}

// The null every deciding row reads (one switch): rot-16ths.
inline std::vector<double> deciding_phases(const std::vector<Cycle>& cycles, SplitMix64& rng, double q) {
  return grid_phases(cycles, rng, q);
}

// confidence_study.wrap_remainder: |P - n q|, n = round(P / q) (at least 1).
inline double wrap_remainder(double period, double q) {
  if (!(period > 0 && q > 0))
    throw std::runtime_error("period " + json::repr(period) + " and 16th " + json::repr(q) + " must be > 0");
  return std::fabs(period - detail::mul(static_cast<double>(sixteenths_in(period, q)), q));
}

// confidence_study.bar_cycles: the predictions at horizon h regrouped into the music's bars (origin,
// 4 beats a bar, 16 16ths): (bar start, bar, its predictions, 16) per bar the span touches.
inline std::vector<Cycle> bar_cycles(const std::vector<Cycle>& cycles, int h, double origin, double beat_s) {
  if (!(beat_s > 0)) throw std::runtime_error("the beat must be > 0 s, not " + json::repr(beat_s));
  auto [pred, span] = horizon_predictions(cycles, h);
  if (cycles.empty() || span.hi <= span.lo) return {};
  const double bar = 4.0 * beat_s;
  const long long k0 = static_cast<long long>(std::floor((span.lo - origin) / bar));
  const long long k1 = static_cast<long long>(std::ceil((span.hi - origin) / bar));
  std::vector<Cycle> out;
  for (long long k = k0; k < k1; ++k) {
    const double b0 = origin + detail::mul(static_cast<double>(k), bar);
    Cycle c{b0, bar, {}, 16};
    for (double t : pred)
      if (t >= b0 && t < b0 + bar) c.times.push_back(t);
    out.push_back(std::move(c));
  }
  return out;
}

// confidence_study.null_groups: each cycle as horizon_predictions places it h - 1 periods on.
inline std::vector<Cycle> null_groups(const std::vector<Cycle>& cycles, int h) {
  std::vector<Cycle> out;
  for (const auto& c : cycles) {
    const double d = detail::mul(static_cast<double>(h - 1), c.period);
    Cycle g = c;
    g.start = c.start + d;
    for (double& t : g.times) t = t + d;
    out.push_back(std::move(g));
  }
  return out;
}

// ---- (a) the lock F --------------------------------------------------------------------------

struct LockMatch {
  std::vector<bool> inside;     // per anchor: inside the span
  std::vector<bool> matched;    // per anchor (false outside the span)
  std::vector<double> unmatched;  // the predictions left unmatched, sorted
  std::vector<double> ignored;    // the predictions matched to a don't-care event, sorted
};

namespace detail {
inline std::vector<double> sorted_in_span(const std::vector<double>* v, const Span& span) {
  std::vector<double> out;
  if (v)
    for (double x : *v)
      if (x >= span.lo && x < span.hi) out.push_back(x);
  std::sort(out.begin(), out.end());
  return out;
}
}  // namespace detail

// confidence_study.lock_match: the anchors inside `span` matched one-to-one (pair_index) to the
// predictions; then the predictions still unmatched matched to the don't-care events inside the span,
// which are neither hits nor false.
inline LockMatch lock_match(const std::vector<double>& anchors_t, std::vector<double> pred, const Span& span,
                            double tol = PL_TOL, const std::vector<double>* dontcare = nullptr) {
  const std::size_t na = anchors_t.size();
  LockMatch out;
  out.inside.assign(na, false);
  out.matched.assign(na, false);
  std::vector<std::size_t> idx;
  std::vector<double> at_in;
  for (std::size_t i = 0; i < na; ++i)
    if (anchors_t[i] >= span.lo && anchors_t[i] < span.hi) {
      out.inside[i] = true;
      idx.push_back(i);
      at_in.push_back(anchors_t[i]);
    }
  std::sort(pred.begin(), pred.end());
  std::vector<bool> used(pred.size(), false);
  for (auto [i, j] : pair_index(at_in, pred, tol)) {
    out.matched[idx[i]] = true;
    used[j] = true;
  }
  std::vector<double> rest;
  for (std::size_t j = 0; j < pred.size(); ++j)
    if (!used[j]) rest.push_back(pred[j]);
  const std::vector<double> dc = detail::sorted_in_span(dontcare, span);
  std::vector<bool> ign(rest.size(), false);
  if (!BS_MUTANT(25))
    for (auto [ci, j] : pair_index(dc, rest, tol)) {
      (void)ci;
      ign[j] = true;  // matched to a don't-care event: neither a hit nor false
    }
  for (std::size_t j = 0; j < rest.size(); ++j) (ign[j] ? out.ignored : out.unmatched).push_back(rest[j]);
  return out;
}

// Per-window counts and F: lock_windows' result, or expected_lock_windows' (counts as expectations;
// no match, `null` and `states` set).
struct LockWindows {
  std::vector<double> F_f, F_u, P, R;  // P, R: lock_windows only
  std::vector<double> m, ua, up, Mw, Uaw;
  std::vector<bool> scored, anchored;
  // lock_windows' match
  std::vector<bool> inside, matched;
  std::vector<double> unmatched, ignored;
  long long n_matches = 0;
  // expected_lock_windows: "exact", or "sampled:<draws>" with the live-state count that stopped
  // the sweep
  std::string null;
  std::size_t states = 0;
};

namespace detail {
inline void unscored_window(LockWindows& out, bool with_pr) {
  out.F_f.push_back(kNaN);
  out.F_u.push_back(kNaN);
  if (with_pr) {
    out.P.push_back(kNaN);
    out.R.push_back(kNaN);
  }
  out.m.push_back(0);
  out.ua.push_back(0);
  out.up.push_back(0);
  out.Mw.push_back(0.0);
  out.Uaw.push_back(0.0);
  out.scored.push_back(false);
  out.anchored.push_back(false);
}

inline bool window_scored(double w0, const Span& span) {
  const double w1 = w0 + WIN_S;
  return w0 >= span.lo && (BS_MUTANT(26) ? w1 < span.hi : w1 <= span.hi);
}

inline double lock_den(double M, double Ua, double up) {
  return BS_MUTANT(35) ? 2 * M + Ua : 2 * M + Ua + up;
}
}  // namespace detail

// confidence_study.lock_windows: the lock F per T3 window [w0, w0 + WIN_S), scored only inside the
// span. Matched once over the track; each pair counted in its anchor's window, each unmatched anchor
// or prediction in its own. F_w = 2M / (2M + U_a + U_p) (M, U_a weighted; U_p counted). F_f reads a
// window with no anchor as T3 does, F_u leaves it unscored. P and R unweighted.
inline LockWindows lock_windows(const std::vector<double>& anchors_t, const std::vector<double>& pred,
                                const Span& span, const std::vector<double>& starts,
                                const std::vector<double>* weights = nullptr, double tol = PL_TOL,
                                const std::vector<double>* dontcare = nullptr) {
  const std::size_t na = anchors_t.size();
  std::vector<double> w = weights ? *weights : std::vector<double>(na, 1.0);
  if (w.size() != na)
    throw std::runtime_error(std::to_string(w.size()) + " weights for " + std::to_string(na) + " anchors");
  LockMatch lm = lock_match(anchors_t, pred, span, tol, dontcare);
  LockWindows out;
  for (bool m : lm.matched) out.n_matches += m ? 1 : 0;
  for (double w0 : starts) {
    const double w1 = w0 + WIN_S;
    if (!detail::window_scored(w0, span)) {
      detail::unscored_window(out, true);
      continue;
    }
    std::vector<double> wm, wu;
    long long m = 0, ua = 0;
    bool any = false;
    for (std::size_t i = 0; i < na; ++i) {
      if (!(lm.inside[i] && anchors_t[i] >= w0 && anchors_t[i] < w1)) continue;
      any = true;
      if (lm.matched[i]) {
        wm.push_back(w[i]);
        ++m;
      } else {
        wu.push_back(w[i]);
        ++ua;
      }
    }
    const double M = np_sum(wm), Ua = np_sum(wu);
    long long up = 0;
    for (double u : lm.unmatched) up += (u >= w0 && u < w1) ? 1 : 0;
    const double den = detail::lock_den(M, Ua, static_cast<double>(up));
    const double f = den > 0 ? 2 * M / den : kNaN;
    out.F_f.push_back(f);
    out.F_u.push_back(any || BS_MUTANT(36) ? f : kNaN);
    out.P.push_back(m + up ? static_cast<double>(m) / static_cast<double>(m + up) : kNaN);
    out.R.push_back(any ? static_cast<double>(m) / static_cast<double>(m + ua) : kNaN);
    out.m.push_back(static_cast<double>(m));
    out.ua.push_back(static_cast<double>(ua));
    out.up.push_back(static_cast<double>(up));
    out.Mw.push_back(M);
    out.Uaw.push_back(Ua);
    out.scored.push_back(true);
    out.anchored.push_back(any);
  }
  out.inside = std::move(lm.inside);
  out.matched = std::move(lm.matched);
  out.unmatched = std::move(lm.unmatched);
  out.ignored = std::move(lm.ignored);
  return out;
}

// ---- the exact chance level ------------------------------------------------------------------

namespace detail {

// One state of expected_lock_windows' sweep: the live groups as (group, rotation, predictions
// joined), the open cluster (anchor indices, prediction times, don't-care indices) and its last
// item's time.
struct Cluster {
  std::vector<long long> ai;
  std::vector<double> pt;
  std::vector<long long> ci;
  bool empty() const { return ai.empty() && pt.empty() && ci.empty(); }
  bool operator==(const Cluster& o) const { return ai == o.ai && pt == o.pt && ci == o.ci; }
};

struct SweepState {
  std::vector<std::array<long long, 3>> st;
  Cluster cl;
  double last;
  bool operator==(const SweepState& o) const { return last == o.last && st == o.st && cl == o.cl; }
};

inline void hash_mix(std::size_t& h, std::uint64_t v) {
  h ^= static_cast<std::size_t>(v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2));
}
inline std::uint64_t double_bits(double x) {
  if (x == 0.0) x = 0.0;  // 0.0 == -0.0, as Python's dict keys
  std::uint64_t b;
  std::memcpy(&b, &x, sizeof b);
  return b;
}
struct ClusterHash {
  std::size_t operator()(const Cluster& c) const {
    std::size_t h = 0;
    for (long long a : c.ai) hash_mix(h, static_cast<std::uint64_t>(a));
    hash_mix(h, 0xa1);
    for (double p : c.pt) hash_mix(h, double_bits(p));
    hash_mix(h, 0xb2);
    for (long long x : c.ci) hash_mix(h, static_cast<std::uint64_t>(x));
    return h;
  }
};
struct StateHash {
  std::size_t operator()(const SweepState& s) const {
    std::size_t h = ClusterHash()(s.cl);
    hash_mix(h, double_bits(s.last));
    for (const auto& g : s.st)
      for (long long v : g) hash_mix(h, static_cast<std::uint64_t>(v));
    return h;
  }
};

// An insertion-ordered map (Python's dict) of states to probabilities.
class StateMap {
 public:
  void add(SweepState key, double p) {
    auto it = index_.find(key);
    if (it != index_.end()) {
      items_[it->second].second += p;
      return;
    }
    index_.emplace(key, items_.size());
    items_.emplace_back(std::move(key), 0.0 + p);
  }
  std::size_t size() const { return items_.size(); }
  const std::vector<std::pair<SweepState, double>>& items() const { return items_; }

 private:
  std::vector<std::pair<SweepState, double>> items_;
  std::unordered_map<SweepState, std::size_t, StateHash> index_;
};

}  // namespace detail

// confidence_study.expected_lock_windows: lock_windows' per-window counts expected under the null,
// exactly: every group (start, period, times) rotated by a uniform whole number k of the music's 16ths
// q, k in [0, round(period / q)), all independently. One sweep in time carries the distribution over
// the live groups' rotations with each state's open cluster; a cluster more than tol from the next
// item is closed and decided by lock_match. Past max_states live states the expectation is
// estimated from sampled_draws joint rotations (SplitMix64(PL_SEED): see the file's header) and
// `null` says "sampled:<draws>". F_f / F_u from the expected counts.
inline LockWindows expected_lock_windows(const std::vector<Cycle>& groups, const std::vector<double>& anchors_t,
                                         const Span& span, const std::vector<double>& starts, double q,
                                         const std::vector<double>* weights = nullptr, double tol = PL_TOL,
                                         const std::vector<double>* dontcare = nullptr,
                                         std::size_t max_states = EXACT_MAX_STATES,
                                         int sampled_draws = EXACT_SAMPLED_DRAWS) {
  using detail::Cluster;
  using detail::SweepState;
  if (!(q > 0)) throw std::runtime_error("the 16th must be > 0 s, not " + json::repr(q));
  const std::vector<double>& at = anchors_t;
  const std::size_t na = at.size();
  const std::vector<double> wt = weights ? *weights : std::vector<double>(na, 1.0);
  if (wt.size() != na)
    throw std::runtime_error(std::to_string(wt.size()) + " weights for " + std::to_string(na) + " anchors");
  std::vector<bool> ins(na);
  for (std::size_t i = 0; i < na; ++i) ins[i] = at[i] >= span.lo && at[i] < span.hi;
  std::vector<double> pa(na, 0.0);  // P(anchor matched)
  const std::vector<double> dc = detail::sorted_in_span(dontcare, span);
  // per group, per rotation k: its sorted times
  std::vector<std::vector<std::vector<double>>> rot;
  for (const auto& g : groups) {
    const double s = g.start, p = g.period;
    long long n = sixteenths_in(p, q);
    double step = q;
    if (BS_MUTANT(23) && g.nb > 0) {  // rotate by the group's own bins, not the music's 16ths
      n = g.nb;
      step = p / static_cast<double>(g.nb);
    }
    std::vector<std::vector<double>> r;
    for (long long k = 0; k < n; ++k) {
      const double shift = detail::mul(static_cast<double>(k), step);
      std::vector<double> x;
      for (double t : g.times) x.push_back(s + np_mod(t - s + shift, p));
      std::sort(x.begin(), x.end());
      r.push_back(std::move(x));
    }
    rot.push_back(std::move(r));
  }
  // the fixed items in time order: anchors (inside the span) and don't-care events; births first
  struct Item {
    double t;
    int order;
    char kind;
    long long idx;
  };
  std::vector<Item> items;
  for (std::size_t i = 0; i < na; ++i)
    if (ins[i]) items.push_back({at[i], 1, 'a', static_cast<long long>(i)});
  for (std::size_t j = 0; j < dc.size(); ++j) items.push_back({dc[j], 1, 'c', static_cast<long long>(j)});
  for (std::size_t gi = 0; gi < groups.size(); ++gi)
    if (!groups[gi].times.empty()) items.push_back({groups[gi].start - tol, 0, 'b', static_cast<long long>(gi)});
  std::stable_sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
    if (a.t != b.t) return a.t < b.t;
    if (a.order != b.order) return a.order < b.order;
    return a.idx < b.idx;
  });
  std::vector<double> up_t, up_p;
  std::unordered_map<Cluster, std::pair<std::vector<long long>, std::vector<double>>, detail::ClusterHash> cache;

  auto decide = [&](const Cluster& cl, double pr) {
    if (cl.pt.empty()) return;  // anchors alone: missed; events alone: nothing
    if (cl.pt.size() == 1 && cl.ai.size() <= 1 && cl.ci.empty()) {
      if (!cl.ai.empty()) {
        pa[static_cast<std::size_t>(cl.ai[0])] += pr;  // one anchor, one prediction: a pair
      } else {
        up_t.push_back(cl.pt[0]);
        up_p.push_back(pr);
      }
      return;
    }
    auto it = cache.find(cl);
    if (it == cache.end()) {
      std::vector<double> a_sub, d_sub;
      for (long long i : cl.ai) a_sub.push_back(at[static_cast<std::size_t>(i)]);
      if (!BS_MUTANT(22))
        for (long long j : cl.ci) d_sub.push_back(dc[static_cast<std::size_t>(j)]);
      LockMatch lm = lock_match(a_sub, cl.pt, span, tol, d_sub.empty() ? nullptr : &d_sub);
      std::vector<long long> hit;
      for (std::size_t i = 0; i < lm.matched.size(); ++i)
        if (lm.matched[i]) hit.push_back(cl.ai[i]);
      it = cache.emplace(cl, std::make_pair(std::move(hit), std::move(lm.unmatched))).first;
    }
    for (long long i : it->second.first) pa[static_cast<std::size_t>(i)] += pr;
    for (double u : it->second.second) {
      up_t.push_back(u);
      up_p.push_back(pr);
    }
  };

  // The state's predictions before `until` joined in time order (each closing the open cluster when
  // more than tol past its last item); groups whose predictions are all in leave.
  auto advance = [&](SweepState s, double until, double pr) {
    while (true) {
      bool found = false;
      double nxt = 0.0;
      std::size_t slot = 0;
      for (std::size_t li = 0; li < s.st.size(); ++li) {
        const auto& g = s.st[li];
        const auto& x = rot[static_cast<std::size_t>(g[0])][static_cast<std::size_t>(g[1])];
        const std::size_t i = static_cast<std::size_t>(g[2]);
        if (i < x.size() && x[i] < until && (!found || x[i] < nxt)) {
          found = true;
          nxt = x[i];
          slot = li;
        }
      }
      if (!found) break;
      if (!s.cl.empty() && nxt - s.last > tol + EPS_T) {
        decide(s.cl, pr);
        s.cl = Cluster{};
      }
      s.cl.pt.push_back(nxt);
      s.last = nxt;
      s.st[slot][2] += 1;
    }
    std::vector<std::array<long long, 3>> live;
    for (const auto& g : s.st)
      if (static_cast<std::size_t>(g[2]) <
          rot[static_cast<std::size_t>(g[0])][static_cast<std::size_t>(g[1])].size())
        live.push_back(g);
    s.st = std::move(live);
    return s;
  };

  detail::StateMap states;
  states.add(SweepState{{}, Cluster{}, -std::numeric_limits<double>::infinity()}, 1.0);
  std::size_t too_many = 0;
  for (const Item& item : items) {
    detail::StateMap nxt;
    for (const auto& [key, pr] : states.items()) {
      SweepState s = advance(key, item.t, pr);
      if (item.kind == 'b') {
        const auto& r = rot[static_cast<std::size_t>(item.idx)];
        for (std::size_t k = 0; k < r.size(); ++k) {
          SweepState b = s;
          b.st.push_back({item.idx, static_cast<long long>(k), 0});
          nxt.add(std::move(b), pr / static_cast<double>(r.size()));
        }
        continue;
      }
      if (!s.cl.empty() && item.t - s.last > tol + EPS_T) {
        decide(s.cl, pr);
        s.cl = Cluster{};
      }
      (item.kind == 'a' ? s.cl.ai : s.cl.ci).push_back(item.idx);
      s.last = item.t;
      nxt.add(std::move(s), pr);
    }
    states = std::move(nxt);
    if (states.size() > max_states) {
      too_many = states.size();
      break;
    }
  }
  if (too_many) {
    std::fill(pa.begin(), pa.end(), 0.0);
    up_t.clear();
    up_p.clear();
    SplitMix64 rng(PL_SEED);
    std::vector<std::size_t> aidx;
    std::vector<double> a_in;
    for (std::size_t i = 0; i < na; ++i)
      if (ins[i]) {
        aidx.push_back(i);
        a_in.push_back(at[i]);
      }
    const double w = 1.0 / sampled_draws;
    for (int d = 0; d < sampled_draws; ++d) {
      std::vector<double> pred;
      for (const auto& r : rot) {
        const auto& x = r[static_cast<std::size_t>(rng.integers(0, static_cast<long long>(r.size())))];
        pred.insert(pred.end(), x.begin(), x.end());
      }
      LockMatch lm = lock_match(a_in, pred, span, tol, dc.empty() ? nullptr : &dc);
      for (std::size_t i = 0; i < aidx.size(); ++i)
        if (lm.matched[i]) pa[aidx[i]] += w;
      for (double u : lm.unmatched) {
        up_t.push_back(u);
        up_p.push_back(w);
      }
    }
  } else {
    for (const auto& [key, pr] : states.items()) {
      SweepState s = advance(key, std::numeric_limits<double>::infinity(), pr);
      decide(s.cl, pr);
    }
  }
  LockWindows out;
  for (double w0 : starts) {
    const double w1 = w0 + WIN_S;
    if (!detail::window_scored(w0, span)) {
      detail::unscored_window(out, false);
      continue;
    }
    std::vector<double> mw, uw, pm, pu, upw;
    bool any = false;
    for (std::size_t i = 0; i < na; ++i) {
      if (!(ins[i] && at[i] >= w0 && at[i] < w1)) continue;
      any = true;
      mw.push_back(detail::mul(wt[i], pa[i]));
      uw.push_back(detail::mul(wt[i], 1.0 - pa[i]));
      pm.push_back(pa[i]);
      pu.push_back(1.0 - pa[i]);
    }
    for (std::size_t k = 0; k < up_t.size(); ++k)
      if (up_t[k] >= w0 && up_t[k] < w1) upw.push_back(up_p[k]);
    const double M = np_sum(mw), Ua = np_sum(uw), up = np_sum(upw);
    const double den = detail::lock_den(M, Ua, up);
    const double f = den > 0 ? 2 * M / den : kNaN;
    out.F_f.push_back(f);
    out.F_u.push_back(any || BS_MUTANT(36) ? f : kNaN);
    out.m.push_back(np_sum(pm));
    out.ua.push_back(np_sum(pu));
    out.up.push_back(up);
    out.Mw.push_back(M);
    out.Uaw.push_back(Ua);
    out.scored.push_back(true);
    out.anchored.push_back(any);
  }
  out.null = too_many ? "sampled:" + std::to_string(sampled_draws) : "exact";
  out.states = too_many;
  return out;
}

// ---- aggregation -----------------------------------------------------------------------------

// confidence_study.micro_f: a track's lock F from its windows' counts summed (micro), not a mean of
// per-window F. mask: the windows to count (none: all), within the scored ones; reading "f" counts
// every scored window, "u" only those holding an anchor. NaN when nothing is counted.
inline double micro_f(const LockWindows& rec, const std::vector<bool>* mask = nullptr, char reading = 'f') {
  if (reading != 'f' && reading != 'u')
    throw std::runtime_error(std::string("reading must be 'f' or 'u', not '") + reading + "'");
  const std::size_t n = rec.scored.size();
  if (mask && mask->size() != n)
    throw std::runtime_error("mask of (" + std::to_string(mask->size()) + ",) for (" + std::to_string(n) +
                             ",) windows");
  std::vector<double> M, Ua, Up, F;
  for (std::size_t i = 0; i < n; ++i) {
    bool sel = rec.scored[i] && (!mask || (*mask)[i]);
    if (reading == 'u') sel = sel && rec.anchored[i];
    if (!sel) continue;
    M.push_back(rec.Mw[i]);
    Ua.push_back(rec.Uaw[i]);
    Up.push_back(rec.up[i]);
    const double fi = reading == 'f' ? rec.F_f[i] : rec.F_u[i];
    if (std::isfinite(fi)) F.push_back(fi);
  }
  if (BS_MUTANT(27)) return F.empty() ? kNaN : np_mean(F);  // a mean of per-window F
  const double m = np_sum(M), ua = np_sum(Ua), up = np_sum(Up);
  const double den = detail::lock_den(m, ua, up);
  return den > 0 ? 2 * m / den : kNaN;
}

struct Micro {
  double F;
  double F0;
  double PL;
};

// confidence_study.lock_micro: per reading ('f' then 'u') the real micro F, F0 (the mean of the
// draws' finite micro F) and PL = F - F0.
inline std::array<Micro, 2> lock_micro(const LockWindows& real, const std::vector<LockWindows>& draws,
                                       const std::vector<bool>* mask = nullptr) {
  std::array<Micro, 2> out{};
  const char readings[2] = {'f', 'u'};
  for (int r = 0; r < 2; ++r) {
    const double f = micro_f(real, mask, readings[r]);
    std::vector<double> d;
    for (const auto& x : draws) {
      double v = micro_f(x, mask, readings[r]);
      if (std::isfinite(v)) d.push_back(v);
    }
    const double f0 = d.empty() ? kNaN : np_mean(d);
    out[static_cast<std::size_t>(r)] = {f, f0, std::isfinite(f) && std::isfinite(f0) ? f - f0 : kNaN};
  }
  return out;
}

// confidence_study.null_mean: per window, the mean over the draws of their finite values.
inline std::vector<double> null_mean(const std::vector<const std::vector<double>*>& per_draw, std::size_t n) {
  std::vector<double> out(n, kNaN);
  if (per_draw.empty()) return out;
  for (std::size_t w = 0; w < n; ++w) {
    double tot = 0.0;
    long long cnt = 0;
    for (const auto* d : per_draw) {
      const double v = (*d)[w];
      tot += std::isfinite(v) ? v : 0.0;
      cnt += std::isfinite(v) ? 1 : 0;
    }
    out[w] = cnt > 0 ? tot / static_cast<double>(cnt) : kNaN;
  }
  return out;
}

// ---- (b) re-lock, lock share, break predictions ------------------------------------------------

// confidence_study.stray: an unmatched prediction u with a <= u <= b (un sorted).
inline bool stray(const std::vector<double>& un, double a, double b) {
  const std::size_t i = search_left(un, a);
  return i < un.size() && un[i] <= b;
}

// confidence_study.lock_index: the first anchor j >= i0 before `limit` that starts a run of k
// consecutive anchors, all inside and matched, with no unmatched prediction from t[j] to t[j + k - 1].
inline std::optional<std::size_t> lock_index(const std::vector<double>& at, const std::vector<bool>& inside,
                                             const std::vector<bool>& matched, const std::vector<double>& un,
                                             std::size_t i0, int k, double limit) {
  const std::size_t kk = static_cast<std::size_t>(k);
  for (std::size_t j = i0; j + kk <= at.size(); ++j) {
    if (at[j] >= limit) break;
    bool ok = true;
    for (std::size_t x = j; x < j + kk; ++x) ok = ok && inside[x] && matched[x];
    if (ok && (BS_MUTANT(29) || !stray(un, at[j], at[j + kk - 1]))) return j;
  }
  return std::nullopt;
}

struct Relock {
  double entry;          // a0: the first anchor at or after the boundary
  std::size_t i0;
  std::optional<std::size_t> j;  // the lock's first anchor
  double cap;            // limit - a0
  bool entry_hit;        // H_E's: a0 matched
  double tau;            // t(a_j) - a0, or the cap when not locked
  std::optional<long long> before;  // anchors before the lock
  bool locked;
};

// confidence_study.relock: per boundary (sorted), the re-lock after it and its entry's hit; nullopt
// when there is no entry or it is outside the span. Capped at the next boundary after the entry,
// `end`, or the entry + cap.
inline std::vector<std::optional<Relock>> relock(const std::vector<double>& at, const std::vector<bool>& inside,
                                                 const std::vector<bool>& matched,
                                                 std::vector<double> unmatched,
                                                 std::vector<double> boundaries_t, double end,
                                                 std::optional<int> k = std::nullopt, double cap = TAU_CAP_S) {
  const int kk = BS_MUTANT(24) ? 1 : (k ? *k : LOCK_K);
  std::sort(unmatched.begin(), unmatched.end());
  std::sort(boundaries_t.begin(), boundaries_t.end());
  std::vector<std::optional<Relock>> out;
  for (double b : boundaries_t) {
    const std::size_t i0 = search_left(at, b);
    if (i0 >= at.size() || !inside[i0]) {
      out.push_back(std::nullopt);
      continue;
    }
    const double a0 = at[i0];
    double nxt = std::numeric_limits<double>::infinity();
    for (double x : boundaries_t)
      if (x > a0) {
        nxt = x;
        break;
      }
    const double limit = std::min({nxt, end, a0 + cap});
    auto j = lock_index(at, inside, matched, unmatched, i0, kk, limit);
    Relock r{a0, i0, j, limit - a0, static_cast<bool>(matched[i0]), 0.0, std::nullopt, false};
    if (!j) {
      r.tau = BS_MUTANT(37) ? std::numeric_limits<double>::infinity() : limit - a0;  // capped: not locked
    } else {
      r.tau = BS_MUTANT(28) ? at[*j] - b : at[*j] - a0;
      r.before = static_cast<long long>(*j - i0);
      r.locked = true;
    }
    out.push_back(r);
  }
  return out;
}

// confidence_study.lock_share: (anchors in a run of at least K consecutive matched anchors with no
// unmatched prediction between consecutive ones, anchors inside the span).
inline std::pair<long long, long long> lock_share(const std::vector<double>& at, const std::vector<bool>& inside,
                                                  const std::vector<bool>& matched, std::vector<double> unmatched,
                                                  std::optional<int> k = std::nullopt) {
  const long long kk = BS_MUTANT(24) ? 1 : (k ? *k : LOCK_K);
  std::sort(unmatched.begin(), unmatched.end());
  long long n_in = 0, run = 0, n = 0;
  std::size_t prev = 0;
  for (std::size_t i = 0; i < at.size(); ++i) {
    if (!inside[i]) continue;
    ++n;
    if (matched[i] && run && !stray(unmatched, at[prev], at[i])) {
      ++run;
    } else {
      n_in += run >= kk ? run : 0;
      run = matched[i] ? 1 : 0;
    }
    prev = i;
  }
  n_in += run >= kk ? run : 0;
  return {n_in, n};
}

// confidence_study.break_rate: predictions in the drumless stretches (the union of the scored windows
// holding no anchor): (predictions inside it, its length s).
inline std::pair<long long, double> break_rate(const std::vector<double>& pred, const std::vector<double>& anchors_t,
                                               const Span& span, const std::vector<double>& starts) {
  std::vector<double> at;
  for (double a : anchors_t)
    if (a >= span.lo && a < span.hi) at.push_back(a);
  struct Interval {
    double a, b;
  };
  std::vector<Interval> iv;
  for (double w0 : starts) {
    const double w1 = w0 + WIN_S;
    if (!(w0 >= span.lo && w1 <= span.hi)) continue;
    bool any = false;
    for (double a : at) any = any || (a >= w0 && a < w1);
    if (!any) iv.push_back({w0, w1});
  }
  std::sort(iv.begin(), iv.end(),
            [](const Interval& x, const Interval& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
  std::vector<Interval> merged;
  for (const auto& x : iv) {
    if (!merged.empty() && x.a <= merged.back().b)
      merged.back().b = std::max(merged.back().b, x.b);
    else
      merged.push_back(x);
  }
  long long n = 0;
  double len = 0.0;
  for (const auto& x : merged) {
    for (double p : pred) n += (p >= x.a && p < x.b) ? 1 : 0;
    len += x.b - x.a;
  }
  return {n, 0.0 + len};
}

// confidence_study.without: a (sorted) with each value of b removed once; throws if one is absent.
inline std::vector<double> without(std::vector<double> a, const std::vector<double>& b) {
  std::sort(a.begin(), a.end());
  for (double x : b) {
    auto it = std::find(a.begin(), a.end(), x);
    if (it == a.end()) throw std::runtime_error("list.remove(x): x not in list");
    a.erase(it);
  }
  return a;
}

// ---- label properties and the entry-weighted row -------------------------------------------------

// confidence_study.bar_of: a time's human bar (its nearest 16th, 16 to a bar).
inline long long bar_of(double t, double beat_s, double origin_s) {
  return floor_div(static_cast<long long>(np_rint((t - origin_s) / (beat_s / 4))), 16);
}

// confidence_study.four_on_the_floor: the share of the human bars holding a kick that hold one within
// +-tol of each of their 4 beats, flagged at FOTF_SHARE; (NaN, false) without kicks.
inline std::pair<double, bool> four_on_the_floor(std::vector<double> kicks, double beat_s, double origin_s,
                                                 double tol = PL_TOL) {
  std::sort(kicks.begin(), kicks.end());
  if (kicks.empty()) return {kNaN, false};
  std::set<long long> bars;
  for (double k : kicks) bars.insert(bar_of(k, beat_s, origin_s));
  long long ok = 0;
  for (long long b : bars) {
    bool all = true;
    for (int i = 0; i < 4; ++i) {
      const double x = origin_s + detail::mul(static_cast<double>(4 * b + i), beat_s);
      double best = std::numeric_limits<double>::infinity();
      for (double k : kicks) best = std::min(best, std::fabs(k - x));
      all = all && best <= tol + EPS_T;
    }
    ok += all ? 1 : 0;
  }
  const double share = static_cast<double>(ok) / static_cast<double>(bars.size());
  return {share, share >= FOTF_SHARE};
}

// confidence_study.anchors_per_bar: the mean number of anchors per human bar (bars holding any).
inline double anchors_per_bar(const std::vector<double>& anchors_t, double beat_s, double origin_s) {
  if (anchors_t.empty()) return kNaN;
  std::map<long long, long long> n;
  for (double a : anchors_t) ++n[bar_of(a, beat_s, origin_s)];
  std::vector<double> counts;
  for (const auto& [b, c] : n) counts.push_back(static_cast<double>(c));
  return np_mean(counts);
}

// confidence_study.entry_weights: per anchor, w_e at each boundary's entry, 1 elsewhere.
inline std::vector<double> entry_weights(const std::vector<double>& anchors_t, const std::vector<double>& entries,
                                         double w_e) {
  std::vector<double> w(anchors_t.size(), 1.0);
  for (double e : entries)
    for (std::size_t i = 0; i < anchors_t.size(); ++i)
      if (anchors_t[i] == e) w[i] = w_e;
  return w;
}

// ---- don't-care events -------------------------------------------------------------------------

// confidence_study.minor_hits: the owner's minor hits (load_drum_labels' minor kicks and snares),
// sorted.
inline std::vector<double> minor_hits(const DrumLabels& labels) { return labels.minor(); }

// confidence_study.unlabelled_repeats: the onsets farther than tol from every labelled hit that
// repeat: another onset (labelled or not) within tol of t -+ L beats, L in REPEAT_BEATS. Sorted.
inline std::vector<double> unlabelled_repeats(std::vector<double> onsets, std::vector<double> labelled,
                                              double beat_s, double tol = PL_TOL) {
  if (!(beat_s > 0)) throw std::runtime_error("beat " + json::repr(beat_s) + " must be > 0 s");
  std::sort(onsets.begin(), onsets.end());
  std::sort(labelled.begin(), labelled.end());
  if (onsets.empty()) return onsets;
  auto near_any = [&](const std::vector<double>& ref, double t) {
    if (ref.empty()) return false;
    double d;
    if (ref.size() > 1) {
      std::size_t i = std::min(std::max<std::size_t>(search_left(ref, t), 1), ref.size() - 1);
      d = std::min(std::fabs(ref[i] - t), std::fabs(ref[i - 1] - t));
    } else {
      d = std::fabs(ref[0] - t);
    }
    return d <= tol + 1e-9;
  };
  std::vector<double> cand;
  for (double t : onsets)
    if (!near_any(labelled, t)) cand.push_back(t);
  std::vector<double> every = onsets;
  every.insert(every.end(), labelled.begin(), labelled.end());
  std::sort(every.begin(), every.end());
  std::vector<double> out;
  for (double t : cand) {
    bool rep = BS_MUTANT(32);
    for (double L : REPEAT_BEATS)
      for (double sgn : {-1.0, 1.0}) rep = rep || near_any(every, t + detail::mul(sgn * L, beat_s));
    if (rep) out.push_back(t);
  }
  return out;
}

// ---- the score -----------------------------------------------------------------------------------

struct PatternLock {
  LockWindows real;
  std::vector<double> pred;
  Span span;
  std::vector<LockWindows> draws;  // the chance level's: the phase draws, or the one expected record
  std::array<Micro, 2> micro{};    // 'f', 'u'
  std::vector<double> F0_f, F0_u, PL_f, PL_u;
  // h = 1 only
  bool has_relock = false;
  std::vector<std::optional<Relock>> relock;
  std::vector<std::vector<std::optional<Relock>>> relock_null;
  std::pair<long long, long long> lock_share{0, 0};
  std::pair<long long, double> brk{0, 0.0};
};

// confidence_study.pattern_lock: one predictor's pattern lock at horizon h. cycles: on the label
// clock (an empty cycle abstains). The chance level: the same score after rotate_cycles by each
// draw's phases (phases_list, the caller's), or, with exact_q (the music's 16th), the null's exact
// expected counts (expected_lock_windows) as its one draw. null_cycles: the cycles the null rotates
// instead (bar_cycles: the bar null), already at horizon h, scored on the real span. At h = 1 also
// the re-lock per boundary (real and per phase draw), the lock share and the break predictions.
inline PatternLock pattern_lock(const std::vector<Cycle>& cycles, const std::vector<double>& anchors_t,
                                const std::vector<double>& boundaries_t, const std::vector<double>& starts,
                                double end, int h, const std::vector<std::vector<double>>& phases_list,
                                const std::vector<double>* weights = nullptr, std::optional<int> k = std::nullopt,
                                double cap = TAU_CAP_S, const std::vector<double>* dontcare = nullptr,
                                const std::vector<Cycle>* null_cycles = nullptr,
                                std::optional<double> exact_q = std::nullopt) {
  PatternLock out;
  auto [pred, span] = horizon_predictions(cycles, h);
  out.pred = pred;
  out.span = span;
  out.real = lock_windows(anchors_t, pred, span, starts, weights, PL_TOL, dontcare);
  std::vector<LockWindows> draws;
  for (const auto& ph : phases_list) {
    if (!null_cycles) {
      auto [p0, s0] = horizon_predictions(rotate_cycles(cycles, ph), h);
      draws.push_back(lock_windows(anchors_t, p0, s0, starts, weights, PL_TOL, dontcare));
    } else {
      auto p0 = horizon_predictions(rotate_cycles(*null_cycles, ph), 1).first;
      draws.push_back(lock_windows(anchors_t, p0, span, starts, weights, PL_TOL, dontcare));
    }
  }
  if (exact_q) {
    const std::vector<Cycle> groups =
        null_cycles ? *null_cycles : (BS_MUTANT(34) ? cycles : null_groups(cycles, h));
    out.draws = {expected_lock_windows(groups, anchors_t, span, starts, *exact_q, weights, PL_TOL, dontcare)};
  } else {
    out.draws = draws;
  }
  out.micro = lock_micro(out.real, out.draws);
  std::vector<const std::vector<double>*> df, du;
  for (const auto& d : out.draws) {
    df.push_back(&d.F_f);
    du.push_back(&d.F_u);
  }
  out.F0_f = null_mean(df, starts.size());
  out.F0_u = null_mean(du, starts.size());
  for (std::size_t i = 0; i < starts.size(); ++i) {
    out.PL_f.push_back(out.real.F_f[i] - out.F0_f[i]);
    out.PL_u.push_back(out.real.F_u[i] - out.F0_u[i]);
  }
  if (h == 1) {
    out.has_relock = true;
    out.relock = relock(anchors_t, out.real.inside, out.real.matched, out.real.unmatched, boundaries_t, end, k, cap);
    for (const auto& d : draws)  // the draws' own matches (the exact chance level has none)
      out.relock_null.push_back(relock(anchors_t, d.inside, d.matched, d.unmatched, boundaries_t, end, k, cap));
    out.lock_share = lock_share(anchors_t, out.real.inside, out.real.matched, out.real.unmatched, k);
    out.brk = break_rate(without(pred, out.real.ignored), anchors_t, span, starts);
  }
  return out;
}

// confidence_study.pair_micro: two predictors' pattern locks compared on the windows both score (and
// mask): per reading, each one's micro PL there.
struct PairMicro {
  double a_f, b_f;  // reading f: PL_a, PL_b
  double a_u, b_u;  // reading u
};

inline PairMicro pair_micro(const PatternLock& a, const PatternLock& b, const std::vector<bool>* mask = nullptr) {
  std::vector<bool> both(a.real.scored.size());
  if (b.real.scored.size() != both.size()) throw std::runtime_error("pair_micro: different windows");
  for (std::size_t i = 0; i < both.size(); ++i)
    both[i] = a.real.scored[i] && b.real.scored[i] && (!mask || (*mask)[i]);
  auto ma = lock_micro(a.real, a.draws, &both), mb = lock_micro(b.real, b.draws, &both);
  return {ma[0].PL, mb[0].PL, ma[1].PL, mb[1].PL};
}

}  // namespace blinky_scoring
