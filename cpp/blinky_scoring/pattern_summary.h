// Pattern summary: a track's hits reduced to the pattern that repeats (docs/PATTERN_SUMMARY.md).
// Offline: it sees the whole track. Every length below is in bits; times are quantised at SUM_DT.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mutant.h"

namespace blinky_scoring {

inline constexpr double SUM_DT = 0.010;      // the labels' own resolution (100 fps)
inline constexpr double SUM_TOL = 0.030;     // a hit belongs to a position within this
inline constexpr double SUM_MIN_CYCLE = 0.3;
inline constexpr double SUM_MAX_CYCLE = 10.0;
inline constexpr std::size_t SUM_CANDIDATES = 60;
inline constexpr int SUM_MIN_CYCLES = 4;     // a shorter section is no pattern
inline constexpr double SUM_RARE = 0.25;     // a hit at a rate below this is an extra, for the breaks
inline constexpr double SUM_SAME = 0.7;      // two sections are one pattern: shared rate / all rate
inline constexpr double SUM_CLEAR_SHARE = 0.5;
inline constexpr double SUM_CLEAR_RATE = 0.5;

struct SumHit {
  double t;
  int cls;  // labels: 0 kick, 1 snare; drum_onsets.h: the pitch range
  double strength = 1.0;
};

struct SumPosition {
  double phase;  // s after the cycle's start
  int cls;
  double strength = 0;  // its hits' median
};

struct SumSection {
  int first, last;            // cycles, inclusive
  double start, end;          // s
  int pattern = -1;           // sections alike share it; -1: too short, or its hits don't repeat
  std::vector<double> rate;   // per position: share of the section's cycles that hit it
};

struct SumBreak {
  double start, end;
  bool returned;  // the same pattern follows
};

struct SummaryHit {
  double t;
  int cls;
  double rate;  // how often its section's cycles have it; 0 for a hit on no position or in no pattern
};

struct ExpectedHit {
  double t;
  int cls;
  double rate;
};

struct PatternSummary {
  bool clear = false;
  double cycle = 0;
  double origin = 0;          // a cycle starts at origin + k * cycle
  double bits_per_hit = 0;    // saved against coding every hit on its own
  double mean_rate = 0;       // over every hit: how likely its repeat is
  double covered = 0;         // share of the hits' span in sections with a pattern
  std::vector<SumPosition> positions;
  std::vector<SumSection> sections;
  std::vector<SumBreak> breaks;
  std::vector<SummaryHit> hits;
  std::vector<ExpectedHit> expected;  // every position's time in every cycle of its pattern, hit or not
};

namespace detail {

inline double log2_factorial(double n) { return std::lgamma(n + 1.0) / std::log(2.0); }

// n[c] hits of each class placed freely in `span` (their order carries nothing; their class does).
inline double free_bits(const std::vector<double>& n, double span) {
  double bits = 0, all = 0;
  const double each = std::log2(std::max(2.0, span / SUM_DT));
  for (double c : n) {
    bits += c * each - log2_factorial(c);
    all += c;
  }
  return BS_MUTANT(61) ? all * each - log2_factorial(all) : bits;
}

// The Krichevsky-Trofimov code of `n` cells with `k` ones, from a table.
struct KtTable {
  std::vector<double> half, whole;  // log2 gamma(i + 1/2), log2 gamma(i + 1)
  explicit KtTable(std::size_t n) {
    for (std::size_t i = 0; i <= n; ++i) {
      half.push_back(std::lgamma(static_cast<double>(i) + 0.5) / std::log(2.0));
      whole.push_back(std::lgamma(static_cast<double>(i) + 1.0) / std::log(2.0));
    }
  }
  double bits(int k, int n) const {
    if (n == 0) return 0.0;
    if (BS_MUTANT(54)) {  // no parameter cost: the maximum likelihood code
      double p = static_cast<double>(k) / n;
      return (k == 0 || k == n) ? 0.0 : -(k * std::log2(p) + (n - k) * std::log2(1 - p));
    }
    const auto uk = static_cast<std::size_t>(k), un = static_cast<std::size_t>(n);
    return whole[un] + std::log2(3.141592653589793) - half[uk] - half[un - uk];
  }
};

// The cycle nearest `lag`, from ever longer spans: the median of the hit pairs near k * lag, over k.
inline double refine_cycle(const std::vector<SumHit>& h, double lag, double span) {
  if (BS_MUTANT(58)) return lag;
  double p = lag;
  for (int k = 1; k * p < span / 2; k *= 2) {
    const double target = k * p;
    std::vector<double> d;
    std::size_t j = 0;
    for (std::size_t i = 0; i < h.size(); ++i) {
      while (j < h.size() && h[j].t < h[i].t + target - SUM_TOL) ++j;
      for (std::size_t m = j; m < h.size() && h[m].t <= h[i].t + target + SUM_TOL; ++m)
        if (h[m].cls == h[i].cls) d.push_back(h[m].t - h[i].t);
    }
    if (d.size() < 4) break;
    auto mid = d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2);
    std::nth_element(d.begin(), mid, d.end());
    p = *mid / k;
  }
  return p;
}

inline std::vector<double> cycle_candidates(const std::vector<SumHit>& h, double span) {
  constexpr double BIN = 0.005;
  const auto n = static_cast<std::size_t>(SUM_MAX_CYCLE / BIN) + 8;
  std::vector<double> raw(n, 0.0), s(n, 0.0);
  for (std::size_t i = 0; i < h.size(); ++i)
    for (std::size_t j = i + 1; j < h.size() && h[j].t - h[i].t < SUM_MAX_CYCLE + BIN; ++j)
      if (h[j].cls == h[i].cls) raw[static_cast<std::size_t>((h[j].t - h[i].t) / BIN + 0.5)] += 1.0;
  for (std::size_t i = 3; i + 3 < n; ++i)
    for (int w = -3; w <= 3; ++w) s[i] += (4 - std::abs(w)) * raw[i + static_cast<std::size_t>(w + 3) - 3];
  std::vector<std::pair<double, double>> peaks;  // (-score, lag)
  for (std::size_t i = static_cast<std::size_t>(SUM_MIN_CYCLE / BIN); i + 4 < n; ++i) {
    const double lag = static_cast<double>(i) * BIN;
    if (lag > span / SUM_MIN_CYCLES) break;
    if (s[i] > 0 && s[i] >= s[i - 1] && s[i] > s[i + 1]) peaks.emplace_back(-s[i] / (span - lag), lag);
  }
  std::sort(peaks.begin(), peaks.end());
  if (peaks.size() > SUM_CANDIDATES) peaks.resize(SUM_CANDIDATES);
  std::vector<double> out;
  for (const auto& p : peaks) {
    const double c = refine_cycle(h, p.second, span);
    bool seen = !(c >= SUM_MIN_CYCLE && c <= SUM_MAX_CYCLE + 0.1);
    for (double o : out) seen = seen || std::fabs(o - c) < 1e-5;
    if (!seen) out.push_back(c);
  }
  return out;
}

// The hits folded on one cycle: positions, and which cell (position, cycle) each hit fills.
struct Fold {
  double cycle = 0, origin = 0, bits = std::numeric_limits<double>::infinity();
  int k0 = 0, n_cycles = 0;
  std::vector<SumPosition> pos;
  std::vector<int> hit_pos, hit_cycle;         // per hit; -1 off every position
  std::vector<std::vector<int>> ones, cells;   // per position: prefix counts over the cycles
  std::vector<int> cuts;                       // the sections' first cycles
};

inline Fold fold_hits(const std::vector<SumHit>& h, double P) {
  constexpr double BIN = 0.005;
  Fold f;
  f.cycle = P;
  const double t0 = h.front().t, t1 = h.back().t;
  const int nb = std::max(1, static_cast<int>(P / BIN));
  const double w = P / nb;
  const int reach = static_cast<int>(SUM_TOL / w);
  double best = -1;
  int n_cls = 0;
  for (const auto& x : h) n_cls = std::max(n_cls, x.cls + 1);
  for (int c = 0; c < n_cls; ++c) {
    std::vector<double> raw(static_cast<std::size_t>(nb), 0.0), s(raw);
    for (const auto& x : h)
      if (x.cls == c) {
        const double ph = x.t - t0 - std::floor((x.t - t0) / P) * P;
        raw[static_cast<std::size_t>(std::min(nb - 1, static_cast<int>(ph / w)))] += 1.0;
      }
    for (int i = 0; i < nb; ++i)
      for (int d = -reach; d <= reach; ++d)
        s[static_cast<std::size_t>(i)] +=
            (1.0 - std::fabs(d) / (reach + 1.0)) * raw[static_cast<std::size_t>(((i + d) % nb + nb) % nb)];
    std::vector<int> order(static_cast<std::size_t>(nb));
    for (int i = 0; i < nb; ++i) order[static_cast<std::size_t>(i)] = i;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return s[static_cast<std::size_t>(a)] > s[static_cast<std::size_t>(b)];
    });
    std::vector<double> taken;
    for (int i : order) {
      if (s[static_cast<std::size_t>(i)] < 1.5) break;  // one hit alone is no position
      const double ph = (i + 0.5) * w;
      bool close = false;
      for (double q : taken) {
        const double d = std::fabs(q - ph);
        close = close || std::min(d, P - d) < 2 * SUM_TOL;
      }
      if (close) continue;
      taken.push_back(ph);
      f.pos.push_back({ph, c});
      if (s[static_cast<std::size_t>(i)] > best) {
        best = s[static_cast<std::size_t>(i)];
        f.origin = t0 + ph;
      }
    }
  }
  if (f.pos.empty()) return f;
  // The cycle starts at the most used position, a tolerance early so that its hits stay inside.
  f.origin -= SUM_TOL;
  for (auto& p : f.pos) {
    p.phase = t0 + p.phase - f.origin;
    p.phase -= std::floor(p.phase / P) * P;
  }
  std::sort(f.pos.begin(), f.pos.end(), [](const SumPosition& a, const SumPosition& b) {
    return a.phase != b.phase ? a.phase < b.phase : a.cls < b.cls;
  });
  f.k0 = static_cast<int>(std::floor((t0 - f.origin) / P)) - 1;
  f.n_cycles = static_cast<int>(std::floor((t1 - f.origin) / P)) + 2 - f.k0;
  const std::size_t np = f.pos.size(), nk = static_cast<std::size_t>(f.n_cycles);
  std::vector<std::vector<char>> used(np, std::vector<char>(nk, 0));
  std::vector<double> off(static_cast<std::size_t>(n_cls), 0.0);
  double on = 0;
  for (const auto& x : h) {
    int at = -1, cyc = -1;
    double dist = SUM_TOL + 1e-9;
    for (std::size_t p = 0; p < np; ++p) {
      if (f.pos[p].cls != x.cls) continue;
      const double k = std::nearbyint((x.t - f.origin - f.pos[p].phase) / P);
      const double d = std::fabs(x.t - f.origin - f.pos[p].phase - k * P);
      const int c = static_cast<int>(k) - f.k0;
      if (d <= dist && c >= 0 && c < f.n_cycles && !used[p][static_cast<std::size_t>(c)]) {
        dist = d;
        at = static_cast<int>(p);
        cyc = c;
      }
    }
    if (at >= 0) {
      used[static_cast<std::size_t>(at)][static_cast<std::size_t>(cyc)] = 1;
      on += 1;
    } else {
      off[static_cast<std::size_t>(x.cls)] += 1;
    }
    f.hit_pos.push_back(at);
    f.hit_cycle.push_back(cyc);
  }
  f.ones.assign(np, std::vector<int>(nk + 1, 0));
  f.cells = f.ones;
  for (std::size_t p = 0; p < np; ++p)
    for (std::size_t k = 0; k < nk; ++k) {
      const double t = f.origin + f.pos[p].phase + (static_cast<int>(k) + f.k0) * P;
      const bool in = t >= t0 - SUM_TOL && t <= t1 + SUM_TOL;
      f.cells[p][k + 1] = f.cells[p][k] + (in ? 1 : 0);
      f.ones[p][k + 1] = f.ones[p][k] + (in && used[p][k] ? 1 : 0);
    }
  // The cheapest cut into sections, exactly.
  const KtTable kt(nk + 1);
  const double cut = std::log2(static_cast<double>(f.n_cycles));
  std::vector<double> cost(nk + 1, std::numeric_limits<double>::infinity());
  std::vector<std::size_t> from(nk + 1, 0);
  cost[0] = 0;
  for (std::size_t b = 1; b <= nk; ++b)
    for (std::size_t a = b; a-- > 0;) {
      double c = cost[a] + cut;
      for (std::size_t p = 0; p < np && c < cost[b]; ++p)
        c += kt.bits(f.ones[p][b] - f.ones[p][a], f.cells[p][b] - f.cells[p][a]);
      if (c < cost[b]) {
        cost[b] = c;
        from[b] = a;
      }
    }
  for (std::size_t b = nk; b > 0; b = from[b]) f.cuts.push_back(static_cast<int>(from[b]));
  std::reverse(f.cuts.begin(), f.cuts.end());
  f.bits = cost[nk] + static_cast<double>(np) * std::log2(P / SUM_DT) + free_bits(off, t1 - t0) +
           on * std::log2(2 * SUM_TOL / SUM_DT) + std::log2(SUM_MAX_CYCLE / SUM_DT);
  return f;
}

}  // namespace detail

// `hits` in any order. A track too short or too sparse for a pattern comes back not clear.
inline PatternSummary summarize_pattern(std::vector<SumHit> hits) {
  for (const auto& x : hits)
    if (!std::isfinite(x.t) || x.cls < 0) throw std::runtime_error("pattern summary: bad hit");
  std::stable_sort(hits.begin(), hits.end(), [](const SumHit& a, const SumHit& b) {
    return a.t != b.t ? a.t < b.t : a.cls < b.cls;
  });
  PatternSummary out;
  for (const auto& x : hits) out.hits.push_back({x.t, x.cls, 0.0});
  if (hits.size() < 8) return out;
  const double t0 = hits.front().t, span = hits.back().t - t0;
  if (span < SUM_MIN_CYCLES * SUM_MIN_CYCLE) return out;
  detail::Fold f;
  for (double P : detail::cycle_candidates(hits, span)) {
    detail::Fold g = detail::fold_hits(hits, P);
    if (g.bits < f.bits) f = std::move(g);
  }
  if (f.pos.empty()) return out;
  const double n = static_cast<double>(hits.size());
  out.cycle = f.cycle;
  out.origin = f.origin + f.k0 * f.cycle;
  out.positions = f.pos;
  std::vector<double> per_class;
  for (const auto& x : hits) {
    per_class.resize(std::max(per_class.size(), static_cast<std::size_t>(x.cls) + 1), 0.0);
    per_class[static_cast<std::size_t>(x.cls)] += 1;
  }
  out.bits_per_hit = (detail::free_bits(per_class, span) - f.bits) / n;

  const std::size_t np = f.pos.size();
  for (std::size_t p = 0; p < np; ++p) {
    std::vector<double> v;
    for (std::size_t i = 0; i < hits.size(); ++i)
      if (f.hit_pos[i] == static_cast<int>(p)) v.push_back(hits[i].strength);
    if (v.empty()) continue;
    auto mid = v.begin() + static_cast<std::ptrdiff_t>(v.size() / 2);
    std::nth_element(v.begin(), mid, v.end());
    out.positions[p].strength = *mid;
  }
  const detail::KtTable kt(static_cast<std::size_t>(f.n_cycles) + 1);
  std::vector<std::vector<double>> patterns;  // each one's first section's rates
  auto cycle_time = [&](int k) { return out.origin + k * f.cycle; };
  std::vector<int> cycle_of;  // per hit
  for (std::size_t i = 0; i < hits.size(); ++i)
    cycle_of.push_back(f.hit_cycle[i] >= 0
                           ? f.hit_cycle[i]
                           : std::clamp(static_cast<int>(std::floor((hits[i].t - out.origin) / f.cycle)), 0,
                                        f.n_cycles - 1));
  for (std::size_t s = 0; s < f.cuts.size(); ++s) {
    SumSection sec;
    sec.first = f.cuts[s];
    sec.last = (s + 1 < f.cuts.size() ? f.cuts[s + 1] : f.n_cycles) - 1;
    sec.start = std::max(t0, cycle_time(sec.first));
    sec.end = std::min(hits.back().t, cycle_time(sec.last + 1));
    int full = 0;
    double bits = 0, on = 0;
    std::vector<double> placed(per_class.size(), 0.0);
    for (std::size_t p = 0; p < np; ++p) {
      const auto a = static_cast<std::size_t>(sec.first), b = static_cast<std::size_t>(sec.last) + 1;
      const int c = f.cells[p][b] - f.cells[p][a], k = f.ones[p][b] - f.ones[p][a];
      full = std::max(full, c);
      on += k;
      placed[static_cast<std::size_t>(f.pos[p].cls)] += k;
      bits += kt.bits(k, c);
      sec.rate.push_back(c ? static_cast<double>(k) / c : 0.0);
    }
    // A pattern if its cells cost less than its hits placed freely (where in the tolerance aside).
    const double free = detail::free_bits(placed, std::max(SUM_DT, sec.end - sec.start)) - on * std::log2(2 * SUM_TOL / SUM_DT);
    if (full >= SUM_MIN_CYCLES && on > 0 && bits < free) {
      for (std::size_t q = 0; q < patterns.size() && sec.pattern < 0; ++q) {
        double both = 0, any = 0;
        for (std::size_t p = 0; p < np; ++p) {
          both += std::min(sec.rate[p], patterns[q][p]);
          any += std::max(sec.rate[p], patterns[q][p]);
        }
        if (both >= SUM_SAME * any) sec.pattern = static_cast<int>(q);
      }
      if (sec.pattern < 0) {
        sec.pattern = static_cast<int>(patterns.size());
        patterns.push_back(sec.rate);
      }
      out.covered += (sec.end - sec.start) / span;
      for (int k = sec.first; k <= sec.last; ++k)
        for (std::size_t p = 0; p < np; ++p) {
          const auto uk = static_cast<std::size_t>(k);
          if (sec.rate[p] > 0 && f.cells[p][uk + 1] > f.cells[p][uk])
            out.expected.push_back({cycle_time(k) + f.pos[p].phase, f.pos[p].cls, BS_MUTANT(55) ? 1.0 : sec.rate[p]});
        }
    }
    out.sections.push_back(std::move(sec));
  }
  std::stable_sort(out.expected.begin(), out.expected.end(),
                   [](const ExpectedHit& a, const ExpectedHit& b) { return a.t < b.t; });

  // Each hit's rate, and each cycle's extras.
  std::vector<int> section_of(static_cast<std::size_t>(f.n_cycles), 0), extras(section_of);
  for (std::size_t s = 0; s < out.sections.size(); ++s)
    for (int k = out.sections[s].first; k <= out.sections[s].last; ++k)
      section_of[static_cast<std::size_t>(k)] = static_cast<int>(s);
  for (std::size_t i = 0; i < hits.size(); ++i) {
    const auto k = static_cast<std::size_t>(cycle_of[i]);
    const SumSection& sec = out.sections[static_cast<std::size_t>(section_of[k])];
    if (f.hit_pos[i] >= 0 && sec.pattern >= 0) out.hits[i].rate = sec.rate[static_cast<std::size_t>(f.hit_pos[i])];
    out.mean_rate += out.hits[i].rate / n;
    if (out.hits[i].rate < SUM_RARE) ++extras[k];
  }
  std::vector<char> broken(static_cast<std::size_t>(f.n_cycles), 0);
  for (const auto& sec : out.sections) {
    std::vector<int> ex(extras.begin() + sec.first, extras.begin() + sec.last + 1);
    auto mid = ex.begin() + static_cast<std::ptrdiff_t>(ex.size() / 2);
    std::nth_element(ex.begin(), mid, ex.end());
    const int usual = *mid;
    for (int k = sec.first; k <= sec.last; ++k) {
      const auto uk = static_cast<std::size_t>(k);
      double due = 0, missed = 0;
      int cells = 0;
      for (std::size_t p = 0; p < np; ++p) {
        const bool cell = f.cells[p][uk + 1] > f.cells[p][uk];
        cells += cell;
        if (sec.pattern < 0 || !cell) continue;
        due += sec.rate[p];
        if (f.ones[p][uk + 1] == f.ones[p][uk]) missed += sec.rate[p];
      }
      if (cells == 0) continue;  // before the first hit or after the last
      broken[uk] = sec.pattern < 0 || (due > 0 && 2 * missed >= due) ||
                   extras[uk] - usual >= std::max(2.0, due / 2.0);
    }
  }
  int before = -1;  // the pattern before the break
  for (int k = 0; k < f.n_cycles; ++k) {
    const auto uk = static_cast<std::size_t>(k);
    if (!broken[uk]) {
      before = out.sections[static_cast<std::size_t>(section_of[uk])].pattern;
      continue;
    }
    int e = k;
    while (e + 1 < f.n_cycles && broken[static_cast<std::size_t>(e) + 1]) ++e;
    const int after = e + 1 < f.n_cycles && cycle_time(e + 1) < hits.back().t
                          ? out.sections[static_cast<std::size_t>(section_of[static_cast<std::size_t>(e) + 1])].pattern
                          : -1;
    if (before >= 0 && !BS_MUTANT(56)) {
      // From the first hit out of place (or likely hit missed) to the first likely hit after the last one;
      // a silent break has neither inside it, so it spans its cycles.
      double from = std::numeric_limits<double>::infinity(), to = -from;
      auto odd = [&](double t) {
        from = std::min(from, t);
        to = std::max(to, t);
      };
      for (int c = k; c <= e; ++c) {
        const auto uc = static_cast<std::size_t>(c);
        const SumSection& sec = out.sections[static_cast<std::size_t>(section_of[uc])];
        for (std::size_t p = 0; p < np; ++p)
          if (sec.pattern >= 0 && sec.rate[p] >= 1 - SUM_RARE && f.cells[p][uc + 1] > f.cells[p][uc] &&
              f.ones[p][uc + 1] == f.ones[p][uc])
            odd(cycle_time(c) + f.pos[p].phase);
      }
      for (std::size_t i = 0; i < hits.size(); ++i)
        if (cycle_of[i] >= k && cycle_of[i] <= e && out.hits[i].rate < SUM_RARE) odd(hits[i].t);
      if (from > to) {
        from = std::max(t0, cycle_time(k));
        to = std::min(hits.back().t, cycle_time(e + 1));
      }
      double back = to;
      for (const auto& h : out.hits)
        if (h.rate >= 1 - SUM_RARE && h.t > to) {
          back = h.t;
          break;
        }
      out.breaks.push_back({from, back, after == before});
    }
    k = e;
  }
  // Random hits on a regular grid save bits too (the grid's), but their repeats are unlikely.
  out.clear = out.bits_per_hit > 0 && out.covered >= SUM_CLEAR_SHARE &&
              (out.mean_rate >= SUM_CLEAR_RATE || BS_MUTANT(57));
  return out;
}

inline json::Value summary_json(const PatternSummary& s) {
  using json::Value;
  auto num = [](double x) { return Value::number(json::py_round(x, 4)); };
  Value out = Value::object();
  out.set("clear", Value(s.clear));
  out.set("cycle_s", Value::number(json::py_round(s.cycle, 6)));
  out.set("origin_s", num(s.origin));
  out.set("bits_per_hit", num(s.bits_per_hit));
  out.set("mean_rate", num(s.mean_rate));
  out.set("covered", num(s.covered));
  std::vector<Value> pos, sec, brk, hit;
  for (const auto& p : s.positions) pos.push_back(Value::array({num(p.phase), Value::integer(p.cls), num(p.strength)}));
  for (const auto& x : s.sections) {
    Value v = Value::object();
    v.set("start", num(x.start));
    v.set("end", num(x.end));
    v.set("pattern", Value::integer(x.pattern));
    std::vector<Value> r;
    for (double q : x.rate) r.push_back(num(q));
    v.set("rate", Value::array(r));
    sec.push_back(v);
  }
  for (const auto& b : s.breaks) brk.push_back(Value::array({num(b.start), num(b.end), Value(b.returned)}));
  for (const auto& h : s.hits)
    hit.push_back(Value::array({num(h.t), Value::integer(h.cls), num(h.rate)}));
  out.set("positions", Value::array(pos));
  out.set("sections", Value::array(sec));
  out.set("breaks", Value::array(brk));
  out.set("hits", Value::array(hit));
  return out;
}

}  // namespace blinky_scoring
