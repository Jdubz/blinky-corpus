// The grid of a track's kicks and snares (blinky_scoring/adtof_refine.py's track_grid and what it
// calls: fit_grid, meter, three_halves, bar_repeat, sixteenth_phase, bar_phase, beat_phase,
// downbeat_score, kick_entries): one constant tempo fitted to the hits, checked against a 3/2 lock,
// and bar 1. The pattern lock reads its beat (the music's 16th is beat_s / 4) and origin.
//
// Same operations as the Python, in numpy's arithmetic (numeric.h), but for one: each refinement's
// least-squares line (np.linalg.lstsq, LAPACK's SVD solver) is solved here in closed form, centred,
// in long double. The two agree to the last bits or so, and the outputs are rounded as the Python
// rounds them (beat_s to 6 decimals, origin_s to 4), so the grid is the same unless a hit sits
// within a rounding error of a threshold.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mutant.h"
#include "numeric.h"

namespace blinky_scoring {

inline constexpr int GRID_SLOTS = 16;
inline constexpr double GRID_TOL_S = 0.012;
inline constexpr std::size_t MIN_GRID_HITS = 16;
inline constexpr double BACKBEAT_MIN = 0.5;
inline constexpr int ENTRY_GAP_BARS = 2;
inline constexpr double REPEAT_TOL_S = 0.030;
inline constexpr double REPEAT_MARGIN = 0.20;

struct TrackGrid {
  double bpm;
  double beat_s;
  double origin_s;
  double fit_within_12ms;
  double fit_residual_ms_median;
  long long bars;
};

namespace grid_detail {

struct Line {
  double T;
  double t0;
};

// adtof_refine._refine: the beat refined by least squares on its 16th grid (4 passes); nullopt when
// fewer than 8 hits sit within a quarter 16th of the grid.
inline std::optional<Line> refine(const std::vector<double>& t, double T, int iters = 4) {
  double t0 = 0.0;
  for (int it = 0; it < iters; ++it) {
    const double s = T / 4;
    const double ph = detail::mul(np_mean_unit_phasor(t, s).angle() / (2 * kPi), s);
    std::vector<long double> ks, ts;
    for (double x : t) {
      double k = np_rint((x - ph) / s);
      if (std::fabs(x - (ph + detail::mul(k, s))) < 0.25 * s) {
        ks.push_back(k);
        ts.push_back(x);
      }
    }
    if (ks.size() < 8) return std::nullopt;
    long double kb = 0, tb = 0;
    for (std::size_t i = 0; i < ks.size(); ++i) {
      kb += ks[i];
      tb += ts[i];
    }
    kb /= static_cast<long double>(ks.size());
    tb /= static_cast<long double>(ks.size());
    long double skk = 0, skt = 0;
    for (std::size_t i = 0; i < ks.size(); ++i) {
      skk += (ks[i] - kb) * (ks[i] - kb);
      skt += (ks[i] - kb) * (ts[i] - tb);
    }
    if (skk == 0) throw std::runtime_error("the grid's least-squares fit is degenerate (one 16th)");
    const long double slope = skt / skk;
    t0 = static_cast<double>(tb - slope * kb);
    T = 4 * static_cast<double>(slope);
  }
  return Line{T, t0};
}

struct Score {
  double score;
  double on;
  std::vector<double> res;
};

// adtof_refine._grid_score.
inline Score grid_score(const std::vector<double>& t, double T, double t0) {
  const double s = T / 4;
  Score out{0, 0, {}};
  long long on = 0;
  for (double x : t) {
    double r = x - (t0 + detail::mul(np_rint((x - t0) / s), s));
    out.res.push_back(r);
    on += std::fabs(r) <= GRID_TOL_S ? 1 : 0;
  }
  out.on = static_cast<double>(on) / static_cast<double>(t.size());
  out.score = out.on - std::min(1.0, 2 * GRID_TOL_S / s);
  return out;
}

inline double median_abs_ms(const std::vector<double>& res) {
  std::vector<double> a;
  for (double r : res) a.push_back(std::fabs(r));
  return np_median(a) * 1000;
}

inline std::vector<double> sorted(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v;
}

inline std::vector<double> concat(const std::vector<double>& a, const std::vector<double>& b) {
  std::vector<double> out = a;
  out.insert(out.end(), b.begin(), b.end());
  return out;
}

// The 16th indices (from t0, s apart) of the times within 0.4 slot of one, or within tol_s.
inline std::vector<long long> slot_indices(const std::vector<double>& times, double t0, double s,
                                           std::optional<double> tol_s = std::nullopt) {
  const double tol = tol_s ? *tol_s / s : 0.4;
  std::vector<long long> out;
  for (double x0 : times) {
    double x = (x0 - t0) / s;
    double k = std::floor(x + 0.5);
    if (std::fabs(x - k) <= tol) out.push_back(static_cast<long long>(k));
  }
  return out;
}

}  // namespace grid_detail

// The beat moved by octaves into 100-200 BPM.
inline double fold_beat(double T) {
  while (60 / T < 100) T /= 2;
  while (60 / T >= 200) T *= 2;
  return T;
}

struct GridFit {
  double T;
  double t0;
  double on16;
  double res_ms_median;
  std::string which = "fit";
};

// adtof_refine.fit_grid (no tempo hint): throws the Python's ValueErrors.
inline GridFit fit_grid(const std::vector<double>& times) {
  using namespace grid_detail;
  const std::vector<double> t = sorted(times);
  if (t.size() < MIN_GRID_HITS)
    throw std::runtime_error("only " + std::to_string(t.size()) +
                             " kick/snare labels: too few to fit a grid");
  // np.arange(60, 200, 0.05): 2800 values, start + i * (buffer[1] - start).
  const double delta = (60.0 + 0.05) - 60.0;
  const std::size_t n = static_cast<std::size_t>(std::ceil((200.0 - 60.0) / 0.05));
  std::vector<double> Ts(n), vs(n);
  for (std::size_t i = 0; i < n; ++i) {
    double a = i == 0 ? 60.0 : 60.0 + detail::mul(static_cast<double>(i), delta);
    Ts[i] = 60.0 / a;
    vs[i] = np_mean_unit_phasor(t, Ts[i]).abs();
  }
  std::vector<std::size_t> peaks;
  for (std::size_t i = 1; i + 1 < n; ++i)
    if (vs[i] >= vs[i - 1] && vs[i] > vs[i + 1]) peaks.push_back(i);
  std::stable_sort(peaks.begin(), peaks.end(),
                   [&](std::size_t a, std::size_t b) { return -vs[a] < -vs[b]; });
  if (peaks.size() > 25) peaks.resize(25);
  bool have = false;
  double best_sc = 0, best_T = 0, best_t0 = 0;
  for (std::size_t i : peaks) {
    auto r = refine(t, Ts[i]);
    if (!r || !(60.0 / 200 <= r->T && r->T <= 60.0 / 50)) continue;
    double sc = grid_score(t, r->T, r->t0).score;
    if (!have || sc > best_sc + 1e-9) {
      have = true;
      best_sc = sc;
      best_T = r->T;
      best_t0 = r->t0;
    }
  }
  if (!have) throw std::runtime_error("no tempo candidate fits");
  const double T = fold_beat(best_T);
  Score g = grid_score(t, T, best_t0);
  return {T, best_t0, g.on, median_abs_ms(g.res)};
}

// adtof_refine.bar_repeat: how well the hits repeat at the bar of beat T (one or two bars on).
inline double bar_repeat(const std::vector<double>& kicks, const std::vector<double>& snares, double T) {
  double best = 0.0;
  for (int bars : {1, 2}) {
    const double lag = (4 * T) * bars;
    long long hit = 0, n = 0;
    for (const auto* times : {&kicks, &snares}) {
      const std::vector<double> t = grid_detail::sorted(*times);
      if (t.size() < 2) continue;
      for (double x : t) {
        if (!(x + lag <= t.back() + REPEAT_TOL_S)) continue;
        const double y = x + lag;
        std::size_t j = search_left(t, y);
        j = std::min(std::max<std::size_t>(j, 1), t.size() - 1);
        double d = std::min(std::fabs(t[j] - y), std::fabs(t[j - 1] - y));
        hit += d <= REPEAT_TOL_S ? 1 : 0;
        ++n;
      }
    }
    if (n) best = std::max(best, static_cast<double>(hit) / static_cast<double>(n));
  }
  return best;
}

// adtof_refine.sixteenth_phase: a t0 for beat T, the 1 ms phase with the most hits on the grid,
// moved by their median residual.
inline double sixteenth_phase(const std::vector<double>& t, double T) {
  const double s = T / 4;
  const std::size_t n = static_cast<std::size_t>(std::ceil(s / 0.001));
  long long best_n = -1;
  double o = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double c = static_cast<double>(i) * 0.001;
    long long cnt = 0;
    for (double x : t) {
      double r = (x - c) / s;
      cnt += std::fabs(r - std::floor(r + 0.5)) * s <= GRID_TOL_S ? 1 : 0;
    }
    if (cnt > best_n) {
      best_n = cnt;
      o = c;
    }
  }
  std::vector<double> ok;
  for (double v : t) {
    double x = (v - o) / s;
    double res = (x - std::floor(x + 0.5)) * s;
    if (std::fabs(res) <= GRID_TOL_S) ok.push_back(res);
  }
  return o + (ok.empty() ? 0.0 : np_median(ok));
}

// adtof_refine.meter: fit_grid's beat checked against a 3/2 lock (three_halves), in 100-200 BPM.
inline GridFit meter(const std::vector<double>& kicks, const std::vector<double>& snares) {
  using namespace grid_detail;
  const std::vector<double> times = sorted(concat(kicks, snares));
  const GridFit g = fit_grid(times);
  // three_halves
  const double keep = bar_repeat(kicks, snares, g.T);
  double best_rep = keep, T = g.T, t0 = g.t0;
  std::string which = "fit";
  const std::pair<double, const char*> alts[] = {{2.0 / 3, "x3/2 tempo"}, {1.5, "x2/3 tempo"}};
  for (const auto& [f, name] : alts) {
    auto r = refine(times, fold_beat(g.T * f));
    if (!r || !(60.0 / 200 <= r->T && r->T <= 60.0 / 50)) continue;
    double rep = bar_repeat(kicks, snares, r->T);
    if (rep > keep + REPEAT_MARGIN && rep > best_rep) {
      best_rep = rep;
      T = r->T;
      t0 = sixteenth_phase(times, r->T);
      which = name;
    }
  }
  T = fold_beat(T);
  Score sc = grid_score(times, T, t0);
  return {T, t0, sc.on, median_abs_ms(sc.res), which};
}

// adtof_refine.beat_phase: which 16th of the beat (0-3 from t0) holds the most onsets (a kick and a
// snare together one onset), on the straight grid (within GRID_TOL_S); ties to the first.
inline int beat_phase(const std::vector<double>& kicks, const std::vector<double>& snares, double s,
                      double t0) {
  std::vector<long long> on = grid_detail::slot_indices(kicks, t0, s, GRID_TOL_S);
  auto sn = grid_detail::slot_indices(snares, t0, s, GRID_TOL_S);
  on.insert(on.end(), sn.begin(), sn.end());
  std::sort(on.begin(), on.end());
  if (!BS_MUTANT(30)) on.erase(std::unique(on.begin(), on.end()), on.end());
  long long count[4] = {0, 0, 0, 0};
  for (long long k : on) ++count[floor_mod(k, 4)];
  int best = 0;
  for (int i = 1; i < 4; ++i)
    if (count[i] > count[best]) best = i;
  return best;
}

// adtof_refine.downbeat_score: (score, backbeat) for bars starting at 16th c.
inline std::pair<long long, bool> downbeat_score(const std::vector<long long>& ki,
                                                 const std::vector<long long>& si, long long c) {
  std::set<long long> kick1, on2, on4, either;
  for (long long k : ki)
    if (floor_mod(k - c, GRID_SLOTS) == 0) kick1.insert(floor_div(k - c, GRID_SLOTS));
  for (long long k : si) {
    long long rel = k - c, m = floor_mod(rel, GRID_SLOTS);
    if (m == 4) on2.insert(floor_div(rel, GRID_SLOTS));
    if (m == 12) on4.insert(floor_div(rel, GRID_SLOTS));
  }
  either = on2;
  either.insert(on4.begin(), on4.end());
  std::size_t both = 0;
  for (long long b : on2) both += on4.count(b);
  const bool backbeat = !either.empty() && static_cast<double>(both) >=
                                               BACKBEAT_MIN * static_cast<double>(either.size());
  long long score = static_cast<long long>(kick1.size()) +
                    (backbeat ? static_cast<long long>(on2.size() + on4.size()) : 0);
  return {score, backbeat};
}

// adtof_refine.kick_entries: the first kick and each first kick after ENTRY_GAP_BARS bars without.
inline std::vector<double> kick_entries(const std::vector<double>& kicks, double s) {
  std::vector<double> out;
  if (kicks.empty()) return out;
  std::vector<double> k(kicks.begin(), kicks.end());
  std::sort(k.begin(), k.end());
  const double gap = (ENTRY_GAP_BARS * GRID_SLOTS) * s;
  out.reserve(k.size());
  out.push_back(k.front());
  for (std::size_t i = 1; i < k.size(); ++i)
    if (k[i] - k[i - 1] >= gap) out.push_back(k[i]);
  return out;
}

struct BarPhase {
  double origin;
  long long first_bar;
  long long bars;
};

// adtof_refine.bar_phase: (origin, first bar, bars) on the 16th grid of beat T from t0.
inline BarPhase bar_phase(const std::vector<double>& kicks, const std::vector<double>& snares, double T,
                          double t0, double duration) {
  const double s = T / 4;
  const auto ki = grid_detail::slot_indices(kicks, t0, s);
  const auto si = grid_detail::slot_indices(snares, t0, s);
  const int p = beat_phase(kicks, snares, s, t0);
  const auto ent = grid_detail::slot_indices(kick_entries(kicks, s), t0, s);
  bool have = false;
  std::pair<long long, long long> best_key{0, 0};
  long long c = p;
  for (long long cc = p; cc < GRID_SLOTS; cc += 4) {
    long long score = downbeat_score(ki, si, cc).first;
    long long n_ent = 0;
    for (long long e : ent) n_ent += floor_mod(e - cc, GRID_SLOTS) == 0 ? 1 : 0;
    std::pair<long long, long long> key{score, n_ent};
    if (!have || key > best_key) {
      have = true;
      best_key = key;
      c = cc;
    }
  }
  const long long k_first = static_cast<long long>(std::floor(-t0 / s));
  const long long k_last = static_cast<long long>(std::ceil((duration - t0) / s));
  const long long fb = floor_div(k_first - c, GRID_SLOTS);
  const long long nb = floor_div(k_last - (fb * GRID_SLOTS + c), GRID_SLOTS) + 1;
  return {t0 + detail::mul(static_cast<double>(c), s), fb, nb};
}

// adtof_refine.track_grid (no tempo hint): the tempo (meter) and bar 1 (bar_phase), rounded as the
// Python rounds them.
inline TrackGrid track_grid(const std::vector<double>& kicks, const std::vector<double>& snares,
                            double duration) {
  const GridFit g = meter(kicks, snares);
  const BarPhase b = bar_phase(kicks, snares, g.T, g.t0, duration);
  return {json::py_round(60.0 / g.T, 4), json::py_round(g.T, 6), json::py_round(b.origin, 4),
          json::py_round(g.on16, 3),     json::py_round(g.res_ms_median, 2), b.bars};
}

}  // namespace blinky_scoring
