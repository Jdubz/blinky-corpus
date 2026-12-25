// Known-answer tests of the pattern lock score (pattern_lock.h, pattern_lock_score.h), its truth
// (track_grid.h, sections.h) and numpy's arithmetic (numeric.h). The cases are blinky-firmware's
// Python tests, ported: tests/tracker/test_pattern_lock.py, test_pattern_lock_bar_null.py,
// test_pattern_lock_exact_null.py, test_pattern_lock_unlabelled_repeats.py, and blinky-corpus's
// tests/test_track_grid.py. Every expected value is derived from how the case is built (the
// docstrings of those tests have the derivations), never read back from the scorer. Where the Python
// decides on 20 seeded draws, these cases take the exact chance level, so the derived values hold
// to a tighter tolerance; the draws themselves (SplitMix64) are checked to converge to it.
//
//   test_pattern_lock              the unit cases
//   test_pattern_lock <corpus/edm> also every complete review's truth, scored on its own anchors
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "../blinky_scoring/scoring.h"
#include "check.h"

namespace bs = blinky_scoring;
using bs::Cycle;
using bs::Span;
using std::vector;

namespace {

constexpr double STEP = 0.125, BAR = 2.0;
constexpr long long NB = 16, NBARS = 64;
constexpr double DUR = NBARS * BAR;
const vector<double> STARTS = bs::span_window_starts(DUR);

struct Pattern {
  vector<long long> K, S;
};
const Pattern P44{{0, 4, 8, 12}, {4, 12}};
const Pattern BRK{{0, 6, 10}, {4, 12}};

vector<long long> range(long long a, long long b) {
  vector<long long> out;
  for (long long i = a; i < b; ++i) out.push_back(i);
  return out;
}

std::pair<vector<double>, vector<double>> hits(const Pattern& p, const vector<long long>& bars) {
  vector<double> k, s;
  for (long long b : bars)
    for (long long x : p.K) k.push_back(static_cast<double>(b) * BAR + static_cast<double>(x) * STEP);
  for (long long b : bars)
    for (long long x : p.S) s.push_back(static_cast<double>(b) * BAR + static_cast<double>(x) * STEP);
  return {k, s};
}

bs::Anchors anchors(const Pattern& p, const vector<long long>& bars = range(0, NBARS)) {
  auto [k, s] = hits(p, bars);
  return bs::pattern_anchors(k, s);
}

using BinsFn = std::function<std::optional<vector<long long>>(long long)>;

// One bar cycle per bar: bins(b) the bar's predicted bins (nullopt: none).
vector<Cycle> cycles(const BinsFn& bins, const vector<long long>& bars = range(0, NBARS), long long nb = NB) {
  vector<Cycle> out;
  for (long long b : bars) {
    auto bb = bins(b);
    const double s = static_cast<double>(b) * BAR;
    out.push_back({s, BAR, bb ? bs::place(s, BAR, *bb, nb) : vector<double>{}, nb});
  }
  return out;
}
vector<Cycle> cycles(const vector<long long>& bins, const vector<long long>& bars = range(0, NBARS),
                     long long nb = NB) {
  return cycles([&](long long) { return std::optional<vector<long long>>(bins); }, bars, nb);
}

struct LockArgs {
  vector<double> starts = STARTS;
  double end = DUR;
  vector<double> boundaries;
  const vector<double>* weights = nullptr;
  const vector<double>* dontcare = nullptr;
  int h = 1;
};

// The deciding score: the exact rot-16ths chance level.
bs::PatternLock lock(const vector<Cycle>& cyc, const vector<double>& at, const LockArgs& a = {}) {
  return bs::pattern_lock(cyc, at, a.boundaries, a.starts, a.end, a.h, {}, a.weights, std::nullopt, bs::TAU_CAP_S,
                          a.dontcare, nullptr, STEP);
}

using PhaseFn = std::function<vector<double>(const vector<Cycle>&, bs::SplitMix64&)>;

// The chance level from seeded draws (the diagnostics' nulls).
bs::PatternLock lock_draws(const vector<Cycle>& cyc, const vector<double>& at, const PhaseFn& fn, int draws,
                           std::uint64_t seed = 0) {
  bs::SplitMix64 rng(seed);
  vector<vector<double>> ph;
  for (int i = 0; i < draws; ++i) ph.push_back(fn(cyc, rng));
  return bs::pattern_lock(cyc, at, {}, STARTS, DUR, 1, ph);
}

vector<double> finite(const vector<double>& v) {
  vector<double> out;
  for (double x : v)
    if (std::isfinite(x)) out.push_back(x);
  return out;
}

bool all_near(const vector<double>& v, double want, double tol) {
  for (double x : v)
    if (!(std::fabs(x - want) <= tol)) return false;
  return !v.empty();
}

double wmean(const vector<double>& v) {
  auto f = finite(v);
  double s = 0;
  for (double x : f) s += x;
  return f.empty() ? bs::kNaN : s / static_cast<double>(f.size());
}

// ---- numeric.h: numpy's arithmetic (known answers from numpy 2.2) ----------------------------------

void test_numpy_arithmetic() {
  // inputs built as Python builds them (mul: no fused multiply-add)
  vector<double> a;
  for (int i = 0; i < 300; ++i) a.push_back(bs::detail::mul(0.1, i) + bs::detail::mul(1e-3, i % 7));
  CHECK_EQ(bs::np_sum(a), 4485.897000000001);  // a plain loop gives 4485.897
  vector<double> b{1e16};
  for (int i = 0; i < 20; ++i) b.push_back(1.0);
  CHECK_EQ(bs::np_sum(b), 1.0000000000000016e+16);  // a plain loop: 1.000000000000002e+16
  CHECK_EQ(bs::np_sum({}), 0.0);
  vector<double> t;
  for (int i = 0; i < 150; ++i) t.push_back(bs::detail::mul(0.37, i) + bs::detail::mul(0.01, i % 5));
  const auto m = bs::np_mean_unit_phasor(t, 0.4689);
  CHECK_EQ(m.abs(), 0.010284652235145629);  // a plain complex mean: 0.01028465223514242
  CHECK_EQ(m.angle(), 2.0682654130156046);
  CHECK_EQ(bs::np_mod(-0.25, 2.0), 1.75);
  CHECK_EQ(bs::np_mod(5.0, -3.0), -1.0);
  CHECK(bs::np_mod(-4.0, 2.0) == 0.0 && !std::signbit(bs::np_mod(-4.0, 2.0)));
  CHECK_EQ(bs::np_rint(2.5), 2.0);
  CHECK_EQ(bs::np_rint(3.5), 4.0);
  CHECK(bs::np_rint(-0.5) == 0.0 && std::signbit(bs::np_rint(-0.5)));
  CHECK_EQ(bs::floor_div(-1, 16), -1LL);
  CHECK_EQ(bs::floor_mod(-1, 16), 15LL);
  CHECK_EQ(bs::np_median({3.0, 1.0, 2.0, 10.0}), 2.5);
  // SplitMix64's reference outputs for seed 0 (Vigna's splitmix64.c)
  bs::SplitMix64 r(0);
  CHECK_EQ(r.next(), 0xe220a8397b1dcdafULL);
  CHECK_EQ(r.next(), 0x6e789e6aa1b965f4ULL);
  CHECK_EQ(r.next(), 0x06c45d188009454fULL);
  std::set<long long> seen;
  for (int i = 0; i < 400; ++i) seen.insert(r.integers(0, 16));
  CHECK_EQ(seen.size(), 16u);
  CHECK(*seen.begin() == 0 && *seen.rbegin() == 15);
}

// ---- matching ----------------------------------------------------------------------------------

void test_pair_index() {
  // drum_errors_study's case: closest-first alone takes 10.000-10.015 and leaves 10.060 unmatched;
  // the maximum matching is two pairs.
  auto p = bs::pair_index({10.000, 10.060}, {9.960, 10.015}, 0.050);
  using Pair = std::pair<std::size_t, std::size_t>;
  CHECK((p == vector<Pair>{{0, 0}, {1, 1}}));
  // the tolerance is inclusive at both ends
  CHECK_EQ(bs::pair_index({1.0}, {1.0 + bs::PL_TOL}, bs::PL_TOL).size(), 1u);
  CHECK_EQ(bs::pair_index({1.0}, {1.0 - bs::PL_TOL}, bs::PL_TOL).size(), 1u);
  CHECK_EQ(bs::pair_index({1.0}, {1.0 + bs::PL_TOL + 1e-6}, bs::PL_TOL).size(), 0u);
  // closest first: the later ref takes the one prediction
  auto c = bs::pair_index({0.0, 0.03}, {0.02}, 0.05);
  CHECK(c.size() == 1 && c[0].first == 1);
}

// ---- deduplication -----------------------------------------------------------------------------

void test_dedup() {
  auto an = anchors(P44);
  CHECK_EQ(an.t.size(), static_cast<std::size_t>(4 * NBARS));
  auto r = lock(cycles({0, 4, 8, 12}), an.t);
  CHECK(all_near(finite(r.real.F_f), 1.0, 1e-12));
  auto [k, s] = hits(P44, range(0, NBARS));
  vector<double> raw = k;  // no deduplication: the snares on 4, 12 are extra anchors
  raw.insert(raw.end(), s.begin(), s.end());
  std::sort(raw.begin(), raw.end());
  auto rr = lock(cycles({0, 4, 8, 12}), raw);
  CHECK(all_near(finite(rr.real.R), 4.0 / 6, 1e-12));
  CHECK(all_near(finite(rr.real.F_f), 0.8, 1e-12));
  // a flam is one anchor, both classes
  auto f = bs::pattern_anchors({1.0}, {1.03});
  CHECK(f.t == vector<double>{1.0} && f.kick[0] && f.snare[0]);
  // three hits 40 ms apart make two anchors (no chaining)
  auto n = bs::pattern_anchors({0.0, 0.08}, {0.04});
  CHECK(n.t == (vector<double>{0.0, 0.08}));
  CHECK(n.kick == (vector<bool>{true, true}) && n.snare == (vector<bool>{true, false}));
  // 50 ms is the same event (inclusive)
  CHECK_EQ(bs::pattern_anchors({2.0}, {2.05}).t.size(), 1u);
}

// ---- (a) the table -----------------------------------------------------------------------------

struct Row {
  vector<long long> bins;
  Pattern pat;
  double F;
};

double expected_grid_null(double n_a, double n_p) { return 2 * n_a * n_p / (NB * (n_a + n_p)); }

void test_table() {
  const vector<long long> sixteenths = range(0, 16);
  const std::map<std::string, Row> table = {
      {"perfect on 4/4", {{0, 4, 8, 12}, P44, 1.0}},
      {"every 16th on 4/4", {sixteenths, P44, 0.4}},
      {"bass not on the accents on 4/4", {{0, 4, 6, 10, 12, 14}, P44, 0.6}},
      {"perfect on brk", {{0, 4, 6, 10, 12}, BRK, 1.0}},
      {"bass doubling the accents on brk", {{0, 4, 6, 10, 12, 14}, BRK, 10.0 / 11}},
      {"kicks only on brk", {{0, 6, 10}, BRK, 0.75}},
      {"every beat on brk", {{0, 4, 8, 12}, BRK, 2.0 / 3}},
      {"every 16th on brk", {sixteenths, BRK, 10.0 / 21}},
  };
  std::map<std::string, double> pl;
  for (const auto& [name, row] : table) {
    auto an = anchors(row.pat);
    auto r = lock(cycles(row.bins), an.t);
    std::set<long long> a(row.pat.K.begin(), row.pat.K.end());
    a.insert(row.pat.S.begin(), row.pat.S.end());
    const double exp0 = expected_grid_null(static_cast<double>(a.size()), static_cast<double>(row.bins.size()));
    auto F = finite(r.real.F_f);
    CHECK(F.size() == STARTS.size() && all_near(F, row.F, 1e-12));
    // the exact chance level: the derivation holds but for the windows at the span's end
    CHECK_NEAR(r.micro[0].F0, exp0, 0.005);
    CHECK_NEAR(r.micro[0].PL, row.F - exp0, 0.005);
    CHECK_NEAR(r.micro[1].PL, r.micro[0].PL, 1e-12);  // every window holds anchors
    CHECK_NEAR(wmean(r.PL_f), r.micro[0].PL, 0.01);
    CHECK_EQ(r.draws.size(), 1u);
    CHECK_EQ(r.draws[0].null, std::string("exact"));
    pl[name] = r.micro[0].PL;
  }
  // a dense grid can't win: every 16th is exactly at chance under rot-16ths
  for (const char* n : {"every 16th on 4/4", "every 16th on brk"}) {
    CHECK(std::fabs(pl[n]) <= 1e-12);
    for (const auto& [m, v] : pl)
      if (m.find("every 16th") == std::string::npos) CHECK(pl[n] < v);
  }
  for (const char* other : {"perfect on brk", "bass doubling the accents on brk", "kicks only on brk"})
    CHECK(pl["every beat on brk"] < pl[other]);
  // locking to a bass line that doubles the accents is a win; T3 against the kicks alone flips it
  CHECK(pl["bass doubling the accents on brk"] > pl["kicks only on brk"]);
  CHECK_NEAR(pl["perfect on 4/4"] - pl["bass not on the accents on 4/4"], 0.45, 0.01);
}

void test_dense_grid_pays_for_its_false_predictions() {
  // every 16th on 4/4, one 4 s window (two bars): 8 anchors matched and 24 false predictions
  auto an = anchors(P44, range(0, 4));
  auto [pred, span] = bs::horizon_predictions(cycles(range(0, 16), range(0, 4)), 1);
  auto w = bs::lock_windows(an.t, pred, span, {2.0});
  CHECK(w.F_f.size() == 1 && std::fabs(w.F_f[0] - 0.4) <= 1e-12);
  CHECK(w.m == vector<double>{8} && w.ua == vector<double>{0} && w.up == vector<double>{24});
}

void test_deciding_null_ignores_the_bins() {
  // every 16th as every bin of 16 and as every other bin of 32: rot-16ths moves either by whole 16ths,
  // so both are exactly at chance; the 32-bin grid's own bins would keep half its score at random
  auto an = anchors(P44);
  vector<long long> every_other;
  for (long long b = 0; b < 32; b += 2) every_other.push_back(b);
  for (const auto& cyc : {cycles(range(0, 16)), cycles(every_other, range(0, NBARS), 32)}) {
    auto r = lock(cyc, an.t);
    CHECK(std::fabs(r.micro[0].PL) <= 1e-12 && std::fabs(r.micro[1].PL) <= 1e-12);
  }
  // the diagnostics: whole-bin rotation puts every 16th at chance, per window; the continuous phase on
  // the 32-bin grid gets every 16th's continuous chance level (2 x 0.05 x 4 x 16 / 20 = 0.32)
  auto rb = lock_draws(cycles(range(0, 16)), an.t, bs::bin_phases, 20);
  CHECK(all_near(finite(rb.PL_f), 0.0, 1e-12));
  auto rc = lock_draws(cycles(every_other, range(0, NBARS), 32), an.t, bs::null_phases, 200);
  CHECK_NEAR(rc.micro[0].F0, 2 * 0.05 * 4 * 16 / 20.0, 0.03);
}

void test_a_shuffled_pattern_sits_at_chance() {
  // 5 uniform random bins of 16 in each cycle: PL 0 within 3 standard errors under rot-16ths, exactly
  // (the exact null's expectation) and from draws
  for (const Pattern* pat : {&P44, &BRK})
    for (std::uint64_t seed = 1; seed <= 3; ++seed) {
      bs::SplitMix64 rng(1000 + seed);
      vector<vector<long long>> per_bar;
      for (long long b = 0; b < NBARS; ++b) {
        vector<long long> all = range(0, 16), pick;
        for (int i = 0; i < 5; ++i) {
          auto j = static_cast<std::size_t>(rng.integers(0, static_cast<long long>(all.size())));
          pick.push_back(all[j]);
          all.erase(all.begin() + static_cast<long>(j));
        }
        std::sort(pick.begin(), pick.end());
        per_bar.push_back(pick);
      }
      auto cyc = cycles([&](long long b) {
        return std::optional<vector<long long>>(per_bar[static_cast<std::size_t>(b)]);
      });
      auto an = anchors(*pat);
      auto deciding = [](const vector<Cycle>& c, bs::SplitMix64& g) { return bs::deciding_phases(c, g, STEP); };
      auto r = lock_draws(cyc, an.t, deciding, 200);
      vector<double> d;
      for (const auto& x : r.draws) d.push_back(bs::micro_f(x));
      double mean = 0, var = 0;
      for (double x : d) mean += x;
      mean /= static_cast<double>(d.size());
      for (double x : d) var += (x - mean) * (x - mean);
      const double nd = static_cast<double>(d.size());
      const double se = std::sqrt(var / (nd - 1)) * std::sqrt(1 + 1.0 / nd);
      CHECK(std::fabs(r.micro[0].PL) <= 3 * se);
      auto ex = lock(cyc, an.t);
      CHECK(std::fabs(ex.micro[0].PL) <= 3 * se);
      CHECK_NEAR(ex.micro[0].F0, r.micro[0].F0, 3 * se / std::sqrt(200.0) + 0.002);
    }
}

void test_periods_and_rotation() {
  // a 2.05 s cycle of 125 ms 16ths: k in [0, 16), and a prediction that wraps lands 50 ms off the grid
  CHECK_NEAR(bs::wrap_remainder(2.05, STEP), 0.05, 1e-12);
  CHECK_EQ(bs::wrap_remainder(2.0, STEP), 0.0);
  CHECK_NEAR(bs::wrap_remainder(0.06, STEP), 0.065, 1e-12);
  vector<Cycle> cyc{{0.0, 2.05, {15 * STEP}, 16}};
  CHECK_NEAR(bs::rotate_cycles(cyc, {2 * STEP})[0].times[0], STEP - 0.05, 1e-12);
  bs::SplitMix64 rng(0);
  std::set<long long> ks;
  for (int i = 0; i < 400; ++i)
    ks.insert(static_cast<long long>(std::llround(bs::grid_phases(cyc, rng, STEP)[0] / STEP)));
  CHECK(ks.size() == 16 && *ks.begin() == 0 && *ks.rbegin() == 15);
  CHECK_THROWS(bs::grid_phases(cyc, rng, 0.0), "the 16th must be > 0 s");
  CHECK_THROWS(bs::rotate_cycles(cyc, {}), "0 phases for 1 cycles");
  CHECK_THROWS(bs::horizon_predictions(cyc, 0), "horizon must be >= 1, not 0");
}

void test_swing() {
  // a perfect 2-step predictor on a heavy swing (70 ms) matches only at even rotations; on a light
  // one (25 ms) at every rotation
  const vector<long long> two_step{0, 4, 7, 10, 12};
  for (double delta : {0.07, 0.025}) {
    auto swung = [&](long long step) { return static_cast<double>(step) * STEP + (step % 2 ? delta : 0.0); };
    vector<double> k, s;
    for (long long b = 0; b < NBARS; ++b) {
      for (long long x : {0LL, 7LL, 10LL}) k.push_back(static_cast<double>(b) * BAR + swung(x));
      for (long long x : {4LL, 12LL}) s.push_back(static_cast<double>(b) * BAR + swung(x));
    }
    auto an = bs::pattern_anchors(k, s);
    vector<Cycle> perfect;
    for (long long b = 0; b < NBARS; ++b) {
      Cycle c{static_cast<double>(b) * BAR, BAR, {}, NB};
      for (long long x : two_step) c.times.push_back(static_cast<double>(b) * BAR + swung(x));
      perfect.push_back(c);
    }
    for (long long r = 0; r < NB; ++r) {
      auto rot = bs::rotate_cycles(perfect, vector<double>(NBARS, static_cast<double>(r) * STEP));
      auto [pred, span] = bs::horizon_predictions(rot, 1);
      auto n = bs::lock_windows(an.t, pred, span, STARTS).n_matches;
      long long on_grid = 0;
      for (long long x : two_step)
        for (long long y : two_step) on_grid += (x + r) % NB == y ? 1 : 0;
      on_grid *= NBARS;
      CHECK_EQ(n, (r % 2 == 0 || delta == 0.025) ? on_grid : 0);
    }
  }
}

// ---- (b) re-lock -------------------------------------------------------------------------------

const vector<long long> BREAK_BARS = range(16, 24);
const double R_DUR = 40 * BAR, RET = 48.0;
const vector<double> R_STARTS = bs::span_window_starts(R_DUR);
const vector<long long> P{0, 4, 8, 12};

vector<long long> r_bars() {
  auto b = range(0, 16);
  auto c = range(24, 40);
  b.insert(b.end(), c.begin(), c.end());
  return b;
}
bool in_break(long long b) { return b >= 16 && b < 24; }
vector<long long> plus(const vector<long long>& v, long long d) {
  vector<long long> out;
  for (long long x : v) out.push_back(x + d);
  return out;
}

using Opt = std::optional<vector<long long>>;
const std::map<std::string, BinsFn> CASES = {
    {"holds", [](long long) { return Opt(P); }},
    {"abstains 2 cycles", [](long long b) { return in_break(b) || b == 24 || b == 25 ? Opt() : Opt(P); }},
    {"a 16th late for 3 cycles",
     [](long long b) { return in_break(b) ? Opt() : (b >= 24 && b <= 26 ? Opt(plus(P, 1)) : Opt(P)); }},
    {"never right again", [](long long b) { return b < 16 ? Opt(P) : (in_break(b) ? Opt() : Opt(plus(P, 2))); }},
    {"one chance match",
     [](long long b) { return in_break(b) || b == 25 ? Opt() : (b == 24 ? Opt(vector<long long>{4}) : Opt(P)); }},
    {"extra predictions",
     [](long long b) {
       if (in_break(b)) return Opt();
       if (b == 24 || b == 25) {
         auto v = P;
         auto e = plus(P, 2);
         v.insert(v.end(), e.begin(), e.end());
         return Opt(v);
       }
       return Opt(P);
     }},
};
struct Want {
  double tau;
  bool locked;
  std::optional<long long> before;
  bool entry_hit;
};
const std::map<std::string, Want> WANT = {{"holds", {0.0, true, 0, true}},
                                          {"abstains 2 cycles", {4.0, true, 8, false}},
                                          {"a 16th late for 3 cycles", {6.0, true, 12, false}},
                                          {"never right again", {30.0, false, std::nullopt, false}},
                                          {"one chance match", {4.0, true, 8, false}},
                                          {"extra predictions", {4.0, true, 8, true}}};

std::optional<bs::Relock> relock_of(const std::string& name, std::optional<vector<double>> boundaries = std::nullopt,
                                    double end = R_DUR) {
  auto an = anchors(P44, r_bars());
  auto k = hits(P44, r_bars()).first;
  LockArgs a;
  a.starts = R_STARTS;
  a.end = end;
  a.boundaries = boundaries ? *boundaries : bs::label_breaks(k);
  auto r = lock(cycles(CASES.at(name), range(0, 40)), an.t, a);
  std::optional<bs::Relock> found;
  int n = 0;
  for (const auto& x : r.relock)
    if (x && x->entry == RET) {
      found = x;
      ++n;
    }
  CHECK_EQ(n, 1);
  return found;
}

void test_label_breaks_and_boundaries() {
  auto k = hits(P44, r_bars()).first;
  CHECK(bs::label_breaks(k) == vector<double>{RET});  // the gap 31.5 -> 48 s
  CHECK(bs::label_breaks(k, 17.0).empty());
  CHECK(bs::label_breaks({20.0, 26.0}) == vector<double>{26.0});  // a gap of exactly G
  CHECK(bs::label_breaks({20.0, 25.99}).empty());
  CHECK(bs::label_breaks({1.0, 9.0}).empty());  // before warm-up
  auto b = bs::lock_boundaries({48.0, 90.0}, {{46.0, "drop"}, {60.0, std::nullopt}, {93.5, "breakdown"}});
  CHECK_EQ(b.size(), 4u);
  if (b.size() == 4) {
    CHECK(b[0].t == 46.0 && b[0].sources == (vector<std::string>{"label", "owner"}) && b[0].type == "drop");
    CHECK(b[1].t == 60.0 && b[1].sources == vector<std::string>{"owner"} && !b[1].type);
    CHECK(b[2].t == 90.0 && b[2].sources == vector<std::string>{"label"} && !b[2].type);
    CHECK(b[3].t == 93.5 && b[3].sources == vector<std::string>{"owner"} && b[3].type == "breakdown");
  }
  auto m = bs::lock_boundaries({10.0}, {{13.0, std::nullopt}});  // 3 s inclusive
  CHECK(m.size() == 1 && m[0].sources == (vector<std::string>{"label", "owner"}));
  // the nearest marker, a tie to the earlier
  auto t = bs::lock_boundaries({10.0}, {{11.0, "a"}, {9.0, "b"}});
  CHECK(t.size() == 2 && t[0].t == 9.0 && t[0].sources.size() == 2);
}

void test_relock() {
  for (const auto& [name, want] : WANT) {
    auto rec = relock_of(name);
    if (!rec) continue;
    CHECK_EQ(rec->entry, RET);
    CHECK_NEAR(rec->tau, want.tau, 1e-12);
    CHECK_EQ(rec->locked, want.locked);
    CHECK(rec->before == want.before);
    CHECK_EQ(rec->entry_hit, want.entry_hit);
    // from an owner marker: merged with the break, or alone 1 s before the first hit
    for (const auto& b :
         {bs::lock_boundaries({RET}, {{RET, "drop"}}), bs::lock_boundaries({}, {{RET - 1.0, "drop"}})}) {
      CHECK_EQ(b.size(), 1u);
      auto r2 = relock_of(name, vector<double>{b[0].t});
      if (r2) CHECK(r2->tau == rec->tau && r2->locked == rec->locked && r2->before == rec->before);
    }
  }
  auto e = relock_of("abstains 2 cycles", vector<double>{RET - 1.0});  // tau from the entry, not the marker
  if (e) CHECK_NEAR(e->tau, 4.0, 1e-12);
  auto nb = relock_of("never right again", vector<double>{RET, 60.0});  // capped at the next boundary
  if (nb) CHECK_NEAR(nb->tau, 12.0, 1e-12);
  auto ne = relock_of("never right again", std::nullopt, 70.0);  // at the end
  if (ne) CHECK_NEAR(ne->tau, 22.0, 1e-12);
}

vector<Cycle> break_case() {
  // 80 predictions at random times in the 16 s break, perfect outside it
  bs::SplitMix64 rng(7);
  vector<double> times;
  for (int i = 0; i < 80; ++i) times.push_back(rng.uniform(32.0, 48.0));
  std::sort(times.begin(), times.end());
  vector<Cycle> cyc;
  for (long long b = 0; b < 40; ++b) {
    const double t0 = static_cast<double>(b) * BAR;
    Cycle c{t0, BAR, {}, NB};
    if (in_break(b)) {
      for (double t : times)
        if (t >= t0 && t < t0 + BAR) c.times.push_back(t);
    } else {
      c.times = bs::place(t0, BAR, P, NB);
    }
    cyc.push_back(c);
  }
  return cyc;
}

void test_predictions_in_a_break() {
  auto an = anchors(P44, r_bars());
  auto k = hits(P44, r_bars()).first;
  LockArgs a;
  a.starts = R_STARTS;
  a.end = R_DUR;
  a.boundaries = bs::label_breaks(k);
  auto r = lock(break_case(), an.t, a);
  LockArgs a0 = a;
  a0.boundaries = {};
  auto perfect = lock(cycles(CASES.at("holds"), range(0, 40)), an.t, a0);
  int inside = 0, outside = 0;
  for (std::size_t i = 0; i < R_STARTS.size(); ++i) {
    const double w0 = R_STARTS[i];
    if (w0 >= 32.0 && w0 + bs::WIN_S <= 48.0) {
      ++inside;
      CHECK(std::isnan(r.real.F_u[i]) && r.real.F_f[i] == 0.0);
    } else if (w0 + bs::WIN_S <= 32.0 || w0 >= 48.0) {
      ++outside;
      CHECK(r.real.F_f[i] == perfect.real.F_f[i] && r.real.F_u[i] == perfect.real.F_u[i]);
    }
  }
  CHECK(inside == 13 && outside > 40);
  CHECK(!r.relock.empty() && r.relock[0] && r.relock[0]->tau == 0.0);
  CHECK(r.brk.first == 80 && r.brk.second == 16.0);
}

void test_drumless_predictions_are_charged() {
  // A predicts the pattern in the break's bars 18-21 (windows holding no anchor), B is silent there:
  // PL_f charges A, PL_u doesn't (derivation in test_pattern_lock.py)
  auto an = anchors(P44, r_bars());
  LockArgs a;
  a.starts = R_STARTS;
  a.end = R_DUR;
  auto A = lock(cycles([](long long b) { return !in_break(b) || (b >= 18 && b <= 21) ? Opt(P) : Opt(); }, range(0, 40)),
                an.t, a);
  auto B = lock(cycles([](long long b) { return in_break(b) ? Opt() : Opt(P); }, range(0, 40)), an.t, a);
  double two_s = 0, u = 0, u_anch = 0;
  for (std::size_t i = 0; i < R_STARTS.size(); ++i) {
    if (!A.real.scored[i]) continue;
    two_s += 2 * A.real.Mw[i];
    (A.real.anchored[i] ? u_anch : u) += A.real.up[i];
  }
  CHECK(u > 0 && u_anch == 0);
  auto got = bs::pair_micro(A, B);
  CHECK_NEAR(got.b_f, 0.75, 0.005);
  CHECK_NEAR(got.b_u, got.b_f, 1e-12);
  CHECK_NEAR(got.a_f, 0.75 * two_s / (two_s + u), 0.005);
  CHECK(got.a_f < got.b_f);
  CHECK_NEAR(got.a_u, got.b_u, 1e-12);
}

void test_micro_f() {
  // two scored windows (M 1 + 0, U_a 2 + 3, U_p 1 + 1) and one unscored
  bs::LockWindows rec;
  rec.scored = {true, true, false};
  rec.anchored = {true, true, false};
  rec.Mw = {1.0, 0.0, 0.0};
  rec.Uaw = {2.0, 3.0, 0.0};
  rec.up = {1, 1, 0};
  rec.F_f = rec.F_u = {2.0 / 5, 0.0, bs::kNaN};
  CHECK_NEAR(bs::micro_f(rec), 2.0 / 9, 1e-15);
  CHECK_NEAR(bs::micro_f(rec, nullptr, 'u'), 2.0 / 9, 1e-15);
  vector<bool> mask{true, false, true};
  CHECK_NEAR(bs::micro_f(rec, &mask), 0.4, 1e-15);
  bs::LockWindows rec2 = rec;
  rec2.anchored = {true, false, false};
  rec2.Uaw = {2.0, 0.0, 0.0};
  rec2.F_f = {0.4, 0.0, bs::kNaN};
  rec2.F_u = {0.4, bs::kNaN, bs::kNaN};
  CHECK_NEAR(bs::micro_f(rec2), 2.0 / 6, 1e-15);
  CHECK_NEAR(bs::micro_f(rec2, nullptr, 'u'), 0.4, 1e-15);
  bs::LockWindows none = rec;
  none.scored = {false, false, false};
  CHECK(std::isnan(bs::micro_f(none)));
  CHECK_THROWS_EXACT(bs::micro_f(rec, nullptr, 'x'), "reading must be 'f' or 'u', not 'x'");
  vector<bool> short_mask{true};
  CHECK_THROWS_EXACT(bs::micro_f(rec, &short_mask), "mask of (1,) for (3,) windows");
}

void test_entry_weighted_row() {
  // brk with an 8-bar break: w_E = 5 anchors a bar; in [48, 52) kicks only matches 6 of 10 (the
  // entry, weighted 5, among them): F_w = 20 / 24; missing only the entry costs what missing 5
  // ordinary anchors costs: 18 / 23
  auto an = anchors(BRK, r_bars());
  const double w_e = bs::anchors_per_bar(an.t, BAR / 4, 0.0);
  CHECK_EQ(w_e, 5.0);
  auto w = bs::entry_weights(an.t, {RET}, w_e);
  double tot = 0;
  for (double x : w) tot += x;
  CHECK_EQ(tot, static_cast<double>(an.t.size()) + 4);
  std::size_t i = 0;
  while (i < R_STARTS.size() && R_STARTS[i] != 48.0) ++i;
  auto f_at = [&](const BinsFn& fn) {
    LockArgs a;
    a.starts = R_STARTS;
    a.end = R_DUR;
    a.weights = &w;
    return lock(cycles(fn, range(0, 40)), an.t, a).real.F_f[i];
  };
  const vector<long long> full{0, 4, 6, 10, 12}, kicks{0, 6, 10}, no_entry{4, 6, 10, 12};
  CHECK_NEAR(f_at([&](long long b) { return in_break(b) ? Opt() : Opt(b >= 24 ? kicks : full); }), 20.0 / 24, 1e-12);
  const double ne = f_at([&](long long b) { return in_break(b) ? Opt() : Opt(b == 24 ? no_entry : full); });
  const double five = f_at([&](long long b) {
    return in_break(b) ? Opt() : Opt(b == 24 ? vector<long long>{0} : (b == 25 ? no_entry : full));
  });
  CHECK_NEAR(ne, 18.0 / 23, 1e-12);
  CHECK_NEAR(five, ne, 1e-12);
}

void test_an_always_empty_predictor_scores_zero() {
  auto an = anchors(P44);
  auto r = lock(cycles([](long long) { return Opt(vector<long long>{}); }), an.t);
  CHECK(finite(r.real.F_f).size() == STARTS.size() && all_near(finite(r.real.F_f), 0.0, 0.0));
  CHECK(all_near(finite(r.real.F_u), 0.0, 0.0));
  CHECK(finite(r.F0_f).size() == STARTS.size() && all_near(finite(r.F0_f), 0.0, 0.0));
  CHECK(all_near(finite(r.PL_f), 0.0, 0.0));
  CHECK(r.micro[0].PL == 0.0 && r.micro[1].PL == 0.0);
}

void test_horizons() {
  // kicks every 0.5 s, 1 s cycles with two beats, the period 4% long: prediction p of a cycle lands
  // ((h - 1) + p) x 0.04 s late, F 1, 0.5, 0 at h = 1, 2, 4
  vector<double> k;
  for (int i = 0; i < 120; ++i) k.push_back(0.5 * i);
  auto an = bs::pattern_anchors(k, {});
  vector<double> starts;
  for (double w = bs::PL_WARMUP_S; w < 60.0 - bs::WIN_S - 4.0; w += bs::HOP_S) starts.push_back(w);
  vector<Cycle> cyc, perfect;
  for (int i = 0; i < 60; ++i) {
    const double s = i;
    cyc.push_back({s, 1.04, bs::place(s, 1.04, {0, 1}, 2), 2});
    perfect.push_back({s, 1.0, {s, s + 0.5}, 2});
  }
  const std::map<int, double> want{{1, 1.0}, {2, 0.5}, {4, 0.0}};
  for (const auto& [h, f] : want) {
    auto r = bs::pattern_lock(cyc, an.t, {}, starts, 60.0, h, {});
    CHECK_NEAR(wmean(r.real.F_f), f, 1e-9);
    auto p = bs::pattern_lock(perfect, an.t, {}, starts, 60.0, h, {});
    CHECK(all_near(finite(p.real.F_f), 1.0, 1e-12));
    CHECK_EQ(r.has_relock, h == 1);
  }
}

void test_four_on_the_floor() {
  const double beat = BAR / 4;
  auto k44 = hits(P44, range(0, 60)).first;
  auto kbrk = hits(BRK, range(0, 60)).first;
  CHECK(bs::four_on_the_floor(k44, beat, 0.0) == std::make_pair(1.0, true));
  CHECK(bs::four_on_the_floor(kbrk, beat, 0.0) == std::make_pair(0.0, false));
  vector<double> thin;
  for (double t : k44) {
    const bool beat3 = std::llround(std::fmod(t, BAR) / STEP) == 8;
    if (!(static_cast<long long>(t / BAR) % 10 < 3 && beat3)) thin.push_back(t);
  }
  CHECK_EQ(k44.size() - thin.size(), 18u);
  auto [share, flag] = bs::four_on_the_floor(thin, beat, 0.0);
  CHECK_NEAR(share, 0.7, 1e-12);
  CHECK(!flag);
  CHECK(std::isnan(bs::four_on_the_floor({}, beat, 0.0).first));
}

void test_dontcare() {
  // brk with a ghost a 16th before each snare on 12: lit with the ghosts don't-care, neither a hit nor
  // false (F 1, unbroken runs); without, false (F 10 / 11)
  auto an = anchors(BRK);
  vector<double> ghosts;
  for (long long b = 0; b < NBARS; ++b) ghosts.push_back(static_cast<double>(b) * BAR + 11 * STEP);
  auto with_ghost = cycles({0, 4, 6, 10, 12, 11});
  LockArgs a;
  a.dontcare = &ghosts;
  auto r = lock(with_ghost, an.t, a);
  CHECK(all_near(finite(r.real.F_f), 1.0, 1e-12));
  CHECK(r.real.ignored.size() == static_cast<std::size_t>(NBARS) && r.real.unmatched.empty());
  const long long n = static_cast<long long>(an.t.size());
  CHECK(r.lock_share == std::make_pair(n, n));
  auto r0 = lock(with_ghost, an.t);
  CHECK(all_near(finite(r0.real.F_f), 10.0 / 11, 1e-12));
  CHECK_EQ(r0.real.unmatched.size(), static_cast<std::size_t>(NBARS));
  CHECK(r0.lock_share == std::make_pair(n - 1, n));  // a stray splits the runs; only the last is short
  auto skip = lock(cycles({0, 4, 6, 10, 12}), an.t, a);
  CHECK(all_near(finite(skip.real.F_f), 1.0, 1e-12));
  // a prediction 20 ms from a real hit and from a ghost 40 ms before it is the real hit's
  vector<double> dc{0.96};
  auto w = bs::lock_windows({1.00}, {0.98}, {0.0, 8.0}, {0.0}, nullptr, bs::PL_TOL, &dc);
  CHECK(w.n_matches == 1 && w.F_f == vector<double>{1.0} && w.ignored.empty());
}

// ---- cycles in report order --------------------------------------------------------------------

const double LATE = 0.060, BACK_S = 2 / 62.5;
const long long BACK_BAR = 20;

vector<Cycle> backward_cycles(bool last = false) {
  vector<Cycle> out;
  for (const auto& c : cycles(P, range(0, last ? BACK_BAR + 1 : NBARS))) {
    if (c.start != static_cast<double>(BACK_BAR) * BAR) {
      out.push_back(c);
      continue;
    }
    for (double s : {c.start + LATE, c.start + LATE - BACK_S}) out.push_back({s, BAR, bs::place(s, BAR, P, NB), NB});
  }
  return out;
}

void test_a_cycle_that_starts_before_its_predecessor_is_kept() {
  auto cyc = backward_cycles();
  CHECK(cyc[BACK_BAR + 1].start < cyc[BACK_BAR].start);
  auto an = anchors(P44);
  auto r = lock(cyc, an.t);
  vector<double> late;
  for (long long x : P) late.push_back(static_cast<double>(BACK_BAR) * BAR + LATE + static_cast<double>(x) * STEP);
  double m_tot = 0, up_tot = 0;
  for (std::size_t i = 0; i < STARTS.size(); ++i) {
    const double w0 = STARTS[i], f = r.real.F_f[i], m = r.real.m[i];
    if (!std::isfinite(f)) continue;
    double up = 0, n_an = 0;
    for (double t : late) up += (t >= w0 && t < w0 + bs::WIN_S) ? 1 : 0;
    for (double t : an.t) n_an += (t >= w0 && t < w0 + bs::WIN_S) ? 1 : 0;
    CHECK_EQ(m, n_an);
    CHECK_NEAR(f, 2 * m / (2 * m + up), 1e-12);
    m_tot += m;
    up_tot += up;
  }
  CHECK_EQ(up_tot, 16.0);
  CHECK_NEAR(r.micro[0].F, 2 * m_tot / (2 * m_tot + up_tot), 1e-12);
  CHECK_EQ(r.micro[1].F, r.micro[0].F);
  // the span runs from the first report's start to the last report's end, in report order
  auto cl = backward_cycles(true);
  auto [pred, span] = bs::horizon_predictions(cl, 1);
  CHECK(span == (Span{cl.front().start, cl.back().start + cl.back().period}));
  CHECK_NEAR(span.hi, static_cast<double>(BACK_BAR) * BAR + LATE - BACK_S + BAR, 1e-12);
  CHECK_EQ(pred.size(), 4 * cl.size());
}

// ---- the bar null ------------------------------------------------------------------------------

constexpr double BEAT = 0.5;

vector<double> bar_anchors() {
  vector<double> out;
  for (long long b = 0; b < NBARS; ++b)
    for (long long s : {0, 2, 4, 8, 12}) out.push_back(static_cast<double>(b) * BAR + static_cast<double>(s) * STEP);
  return out;
}

vector<Cycle> cycles_of(const vector<long long>& bins16, int beats) {
  const double per = beats * BEAT;
  const long long n16 = 4 * beats;
  vector<Cycle> out;
  for (long long b = 0; b < NBARS; ++b)
    for (long long j = 0; j < 4 / beats; ++j) {
      const double s = static_cast<double>(b) * BAR + static_cast<double>(j) * per;
      Cycle c{s, per, {}, n16};
      for (long long k : bins16)
        if (j * n16 <= k && k < (j + 1) * n16) c.times.push_back(s + static_cast<double>(k - j * n16) * STEP);
      out.push_back(c);
    }
  return out;
}

double pl_bar(const vector<Cycle>& cyc) {
  auto bars = bs::bar_cycles(cyc, 1, 0.0, BEAT);
  return bs::pattern_lock(cyc, bar_anchors(), {}, STARTS, DUR, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, nullptr,
                          &bars, BEAT / 4)
      .micro[0]
      .PL;
}

double pl_cycle(const vector<Cycle>& cyc) {
  return bs::pattern_lock(cyc, bar_anchors(), {}, STARTS, DUR, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, nullptr,
                          nullptr, BEAT / 4)
      .micro[0]
      .PL;
}

void test_bar_null() {
  const vector<long long> X{0, 4, 8, 12}, Y{0, 2, 4, 8};
  const double expected = 8.0 / 9 - 2 * (5 * 4 / 16.0) / 9;
  // bar_cycles regroups every prediction into its bar
  auto cyc = cycles_of(Y, 1);
  auto bars = bs::bar_cycles(cyc, 1, 0.0, BEAT);
  auto pred = bs::horizon_predictions(cyc, 1).first;
  CHECK_EQ(bars.size(), static_cast<std::size_t>(NBARS));
  vector<double> all;
  bool shape = true, inside = true;
  for (std::size_t i = 0; i < bars.size(); ++i) {
    shape = shape && bars[i].period == BAR && bars[i].nb == 16 &&
            std::fabs(bars[i].start - static_cast<double>(i) * BAR) < 1e-12;
    for (double t : bars[i].times) inside = inside && t >= bars[i].start && t < bars[i].start + bars[i].period;
    all.insert(all.end(), bars[i].times.begin(), bars[i].times.end());
  }
  std::sort(all.begin(), all.end());
  CHECK(shape && inside && all == pred);
  // the grid's origin and the horizon
  auto c4 = cycles_of(Y, 4);
  auto late = bs::bar_cycles(c4, 1, 0.5, BEAT);
  CHECK(std::fabs(late[0].start + 1.5) < 1e-12 && late.size() == static_cast<std::size_t>(NBARS + 1));
  auto two = bs::bar_cycles(c4, 2, 0.0, BEAT);
  CHECK(std::fabs(two[0].start - BAR) < 1e-12 && two[0].times.size() == Y.size());
  CHECK_THROWS(bs::bar_cycles(c4, 1, 0.0, 0.0), "the beat must be > 0 s");
  // beat- and bar-aware predictions score alike, on any cycle length
  CHECK_NEAR(pl_bar(cycles_of(X, 1)), expected, 0.005);
  CHECK_NEAR(pl_bar(cycles_of(Y, 1)), expected, 0.005);
  double lo = 1, hi = -1;
  for (int n : {1, 2, 4}) {
    double v = pl_bar(cycles_of(Y, n));
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  CHECK(hi - lo <= 0.005);
  // the per-cycle null's derived bias
  CHECK_NEAR(pl_cycle(cycles_of(X, 1)), expected, 0.005);
  CHECK_NEAR(pl_cycle(cycles_of(Y, 1)), 8.0 / 9 - 3.0 / 9, 0.005);
  CHECK_NEAR(pl_cycle(cycles_of(Y, 4)), expected, 0.005);
  // the real score is the same under either null
  auto a = bs::pattern_lock(cyc, bar_anchors(), {}, STARTS, DUR, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, nullptr,
                            &bars, BEAT / 4);
  auto b = bs::pattern_lock(cyc, bar_anchors(), {}, STARTS, DUR, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, nullptr,
                            nullptr, BEAT / 4);
  CHECK(a.micro[0].F == b.micro[0].F && std::fabs(a.micro[0].F - 8.0 / 9) <= 1e-12);
}

// ---- the exact chance level against brute force -----------------------------------------------------

struct Track {
  vector<Cycle> cyc;
  vector<double> at, dc;
};

double normal(bs::SplitMix64& rng, double sd) {  // Box-Muller
  const double u1 = 1.0 - rng.uniform01(), u2 = rng.uniform01();
  return sd * std::sqrt(-2 * std::log(u1)) * std::cos(2 * bs::kPi * u2);
}

Track exact_track(std::uint64_t seed, int n_cyc = 9, double period = 0.5, double jitter = 0.06, double overlap = 0.0) {
  bs::SplitMix64 rng(seed);
  Track tr;
  double s = 0.0;
  for (int i = 0; i < n_cyc; ++i) {
    const double p = period * (1 + rng.uniform(-0.08, 0.08));
    Cycle c{s, p, {}, 8};
    const long long n = rng.integers(1, 4);
    for (long long j = 0; j < n; ++j) c.times.push_back(s + rng.uniform(0, p));
    std::sort(c.times.begin(), c.times.end());
    tr.cyc.push_back(c);
    s += p - overlap + rng.uniform(-jitter, jitter);
  }
  const double end = tr.cyc.back().start + tr.cyc.back().period;
  for (double g = 0.0; g < end; g += 0.125) {
    const double x = g + normal(rng, 0.012);
    if (rng.uniform01() < 0.4) tr.at.push_back(x);
  }
  std::sort(tr.at.begin(), tr.at.end());
  tr.dc = {rng.uniform(0, end), rng.uniform(0, end)};
  std::sort(tr.dc.begin(), tr.dc.end());
  return tr;
}

struct Counts {
  vector<double> Mw, Uaw, up;
};

// The null's mean over every joint rotation: lock_windows on each.
Counts brute(const vector<Cycle>& groups, const vector<double>& at, const Span& span, const vector<double>& starts,
             double q, const vector<double>& dc) {
  vector<long long> ns;
  for (const auto& g : groups) ns.push_back(bs::sixteenths_in(g.period, q));
  Counts acc{vector<double>(starts.size()), vector<double>(starts.size()), vector<double>(starts.size())};
  vector<long long> ks(groups.size(), 0);
  long long combos = 0;
  while (true) {
    vector<double> ph;
    for (long long k : ks) ph.push_back(static_cast<double>(k) * q);
    auto rot = bs::rotate_cycles(groups, ph);
    vector<double> pred;
    for (const auto& g : rot) pred.insert(pred.end(), g.times.begin(), g.times.end());
    std::sort(pred.begin(), pred.end());
    auto w = bs::lock_windows(at, pred, span, starts, nullptr, bs::PL_TOL, &dc);
    for (std::size_t i = 0; i < starts.size(); ++i) {
      acc.Mw[i] += w.Mw[i];
      acc.Uaw[i] += w.Uaw[i];
      acc.up[i] += w.up[i];
    }
    ++combos;
    std::size_t d = 0;
    while (d < ks.size() && ++ks[d] == ns[d]) ks[d++] = 0;
    if (d == ks.size()) break;
  }
  for (std::size_t i = 0; i < starts.size(); ++i) {
    acc.Mw[i] /= static_cast<double>(combos);
    acc.Uaw[i] /= static_cast<double>(combos);
    acc.up[i] /= static_cast<double>(combos);
  }
  return acc;
}

bool same(const bs::LockWindows& a, const Counts& b, double tol = 1e-9) {
  for (std::size_t i = 0; i < b.Mw.size(); ++i)
    if (!(std::fabs(a.Mw[i] - b.Mw[i]) <= tol && std::fabs(a.Uaw[i] - b.Uaw[i]) <= tol &&
          std::fabs(a.up[i] - b.up[i]) <= tol))
      return false;
  return true;
}

void test_exact_null_equals_the_enumeration() {
  const double q = 0.25;
  const vector<double> st{0.0};
  for (std::uint64_t seed = 0; seed < 6; ++seed) {  // n = 2 per cycle: 2^9 joint rotations
    auto tr = exact_track(seed);
    Span span{0.0, tr.cyc.back().start + tr.cyc.back().period};
    auto ex = bs::expected_lock_windows(tr.cyc, tr.at, span, st, q, nullptr, bs::PL_TOL, &tr.dc);
    CHECK(same(ex, brute(tr.cyc, tr.at, span, st, q, tr.dc)));
    CHECK(ex.null == "exact" && ex.states == 0);
  }
  for (std::uint64_t seed = 0; seed < 4; ++seed) {  // overlapping (restated) cycles
    auto tr = exact_track(300 + seed, 13, 0.5, 0.06, 0.15);
    Span span{0.0, tr.cyc.back().start + tr.cyc.back().period};
    auto br = brute(tr.cyc, tr.at, span, st, q, tr.dc);
    CHECK(span.hi >= bs::WIN_S && br.Mw[0] > 0 && br.Uaw[0] > 0);
    CHECK(same(bs::expected_lock_windows(tr.cyc, tr.at, span, st, q, nullptr, bs::PL_TOL, &tr.dc), br));
  }
  for (std::uint64_t seed = 0; seed < 3; ++seed) {  // n = 4 per cycle: 4^4
    auto tr = exact_track(100 + seed, 4, 1.0, 0.1);
    Span span{0.0, tr.cyc.back().start + tr.cyc.back().period};
    CHECK(same(bs::expected_lock_windows(tr.cyc, tr.at, span, st, q, nullptr, bs::PL_TOL, &tr.dc),
               brute(tr.cyc, tr.at, span, st, q, tr.dc)));
  }
  for (std::uint64_t seed = 0; seed < 3; ++seed) {  // the bar null: 2 s bars, 16 rotations each
    auto tr = exact_track(200 + seed);
    Span span{0.0, tr.cyc.back().start + tr.cyc.back().period};
    vector<Cycle> bars;
    for (auto& b : bs::bar_cycles(tr.cyc, 1, 0.0, 0.5))
      if (!b.times.empty()) bars.push_back(b);
    CHECK(bars.size() <= 3);
    CHECK(same(bs::expected_lock_windows(bars, tr.at, span, st, 0.125, nullptr, bs::PL_TOL, &tr.dc),
               brute(bars, tr.at, span, st, 0.125, tr.dc)));
  }
  {  // one rotation per group: the real score, window by window
    auto tr = exact_track(7, 30);
    auto [pred, span] = bs::horizon_predictions(tr.cyc, 1);
    vector<double> starts;
    for (double s : bs::span_window_starts(span.hi))
      if (s >= span.lo) starts.push_back(s);
    auto real = bs::lock_windows(tr.at, pred, span, starts, nullptr, bs::PL_TOL, &tr.dc);
    auto ex = bs::expected_lock_windows(tr.cyc, tr.at, span, starts, 1e9, nullptr, bs::PL_TOL, &tr.dc);
    bool ok = !starts.empty();
    for (std::size_t i = 0; i < starts.size(); ++i)
      ok = ok && std::fabs(ex.Mw[i] - real.Mw[i]) <= 1e-9 && std::fabs(ex.Uaw[i] - real.Uaw[i]) <= 1e-9 &&
           std::fabs(ex.up[i] - real.up[i]) <= 1e-9;
    CHECK(ok);
  }
  {  // pattern_lock reads it at horizons 1 and 2
    auto tr = exact_track(11);
    for (int h : {1, 2}) {
      auto [pred, span] = bs::horizon_predictions(tr.cyc, h);
      vector<double> s;
      if (0.0 >= span.lo && bs::WIN_S <= span.hi) s.push_back(0.0);
      if (s.empty()) s.push_back(span.lo);
      auto res = bs::pattern_lock(tr.cyc, tr.at, {}, s, span.hi, h, {}, nullptr, std::nullopt, bs::TAU_CAP_S, &tr.dc,
                                  nullptr, q);
      auto br = brute(bs::null_groups(tr.cyc, h), tr.at, span, s, q, tr.dc);
      const double f0 = 2 * br.Mw[0] / (2 * br.Mw[0] + br.Uaw[0] + br.up[0]);
      CHECK_NEAR(res.micro[0].F0, f0, 1e-9);
    }
  }
  {  // the bar null through pattern_lock
    auto tr = exact_track(400, 12);
    vector<Cycle> bars;
    for (auto& b : bs::bar_cycles(tr.cyc, 1, 0.0, 0.5))
      if (!b.times.empty()) bars.push_back(b);
    auto [pred, span] = bs::horizon_predictions(tr.cyc, 1);
    auto res = bs::pattern_lock(tr.cyc, tr.at, {}, {0.0}, span.hi, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, &tr.dc,
                                &bars, 0.125);
    auto br = brute(bars, tr.at, span, {0.0}, 0.125, tr.dc);
    CHECK_NEAR(res.micro[0].F0, 2 * br.Mw[0] / (2 * br.Mw[0] + br.Uaw[0] + br.up[0]), 1e-9);
  }
}

void test_draws_and_the_sampled_null() {
  const double q = 0.25;
  {  // the draws converge to the exact chance level
    auto tr = exact_track(13);
    auto [pred, span] = bs::horizon_predictions(tr.cyc, 1);
    bs::SplitMix64 rng(0);
    vector<vector<double>> ph;
    for (int i = 0; i < 4000; ++i) ph.push_back(bs::grid_phases(tr.cyc, rng, q));
    auto mc = bs::pattern_lock(tr.cyc, tr.at, {}, {0.0}, span.hi, 1, ph, nullptr, std::nullopt, bs::TAU_CAP_S, &tr.dc);
    auto ex = bs::pattern_lock(tr.cyc, tr.at, {}, {0.0}, span.hi, 1, {}, nullptr, std::nullopt, bs::TAU_CAP_S, &tr.dc,
                               nullptr, q);
    CHECK(std::fabs(mc.micro[0].F0 - ex.micro[0].F0) < 0.01);
    CHECK_EQ(mc.relock_null.size(), 4000u);
  }
  for (std::uint64_t seed = 0; seed < 3; ++seed) {  // past the state bound: sampled, the same null
    auto tr = exact_track(500 + seed, 13, 0.5, 0.06, 0.15);
    Span span{0.0, tr.cyc.back().start + tr.cyc.back().period};
    const vector<double> st{0.0};
    auto br = brute(tr.cyc, tr.at, span, st, q, tr.dc);
    auto ex = bs::expected_lock_windows(tr.cyc, tr.at, span, st, q, nullptr, bs::PL_TOL, &tr.dc);
    auto sm = bs::expected_lock_windows(tr.cyc, tr.at, span, st, q, nullptr, bs::PL_TOL, &tr.dc, 4);
    CHECK(ex.null == "exact" && ex.states == 0 && same(ex, br));
    CHECK(sm.null == "sampled:4000" && sm.states > 4);
    CHECK(span.hi >= bs::WIN_S && br.Mw[0] > 0 && br.Uaw[0] > 0);
    CHECK(same(sm, br, 0.05));
    CHECK(!same(sm, br));
  }
  CHECK_THROWS(bs::expected_lock_windows({}, {}, {0, 1}, {}, 0.0), "the 16th must be > 0 s");
}

// ---- unlabelled repeats ------------------------------------------------------------------------

vector<double> repeats(const vector<double>& on, const vector<double>& lab) {
  return bs::unlabelled_repeats(on, lab, BEAT);
}

void test_unlabelled_repeats() {
  CHECK(repeats({10.3}, {}).empty());  // isolated
  for (double beats : {1.0, 2.0, 4.0}) {
    const double other = 10.3 + beats * BEAT;
    CHECK(repeats({10.3, other}, {}) == (vector<double>{10.3, other}));
  }
  CHECK(repeats({10.0, 10.5}, {}) == (vector<double>{10.0, 10.5}));
  CHECK(repeats({10.3, 10.3 + BEAT + 0.049}, {}).size() == 2);
  CHECK(repeats({10.3, 10.3 + BEAT + 0.051}, {}).empty());
  CHECK(repeats({10.3, 10.3 + 3 * BEAT}, {}).empty());       // 3 beats is not a lag
  CHECK(repeats({10.02, 10.5}, {10.0}) == vector<double>{10.5});  // near a labelled hit: the anchor's
  CHECK(repeats({12.0}, {10.0}) == vector<double>{12.0});    // a labelled hit is a repeat partner
  CHECK(repeats({}, {1.0, 2.0}).empty());
  CHECK_THROWS(bs::unlabelled_repeats({1.0}, {}, 0.0), "must be > 0 s");
  // through the match: a prediction on a repeat is neither a hit nor false
  const vector<double> kicks{10.0, 12.0};
  auto dc = bs::unlabelled_repeats({10.5, 11.0, 11.5, 11.27}, kicks, BEAT);
  CHECK(dc == (vector<double>{10.5, 11.0, 11.5}));
  const vector<double> pred{10.0, 10.5, 11.27, 12.0};
  auto w = bs::lock_windows(kicks, pred, {9.0, 14.0}, {9.0}, nullptr, bs::PL_TOL, &dc);
  CHECK(w.m == vector<double>{2} && w.ua == vector<double>{0} && w.up == vector<double>{1});
  CHECK(w.ignored == vector<double>{10.5});
  CHECK(bs::lock_windows(kicks, pred, {9.0, 14.0}, {9.0}).up == vector<double>{2});
}

void test_dontcare_events_and_consensus() {
  TempCorpus c;
  c.write("x.onsets_consensus.json", "{\"onsets\": [{\"time\": 10.5}, {\"time\": 11.0}, {\"time\": 20.3}]}");
  bs::DrumLabels labels;
  labels.kicks = {10.0};
  labels.minor_kicks = {30.0};
  auto [t, src] = bs::dontcare_events(labels, c.dir / "x.onsets_consensus.json", BEAT);
  CHECK(t == (vector<double>{10.5, 11.0, 30.0}));
  CHECK(src.find("unlabelled repeats") != std::string::npos && src.find("(2)") != std::string::npos);
  auto [t2, src2] = bs::dontcare_events(labels, std::nullopt, BEAT);
  CHECK(t2 == vector<double>{30.0} && src2.find("no onset consensus") != std::string::npos);
  CHECK_THROWS(bs::dontcare_events(labels, c.dir / "absent.json", BEAT), "absent.json");
  c.write("bad.json", "{\"count\": 3}");
  CHECK_THROWS_EXACT(bs::consensus_onsets(c.dir / "bad.json"), (c.dir / "bad.json").string() + ": no 'onsets' list");
}

// ---- the owner's section markers ------------------------------------------------------------------

void test_owner_markers() {
  for (bool reviewed : {true, false}) {
    TempCorpus c;
    c.write("t.mp3", "");
    c.write("drums_human/t.drums.json",
            std::string("{\"track\": \"t\", \"complete\": true, \"onsets\": [], \"sections\": [{\"time\": 5.0, "
                        "\"type\": \"drop\"}], \"sections_reviewed\": ") +
                (reviewed ? "true" : "false") + "}");
    c.write("section_seeds/t.json", "{\"seeds\": [{\"time\": 7.0, \"type\": \"breakdown\"}]}");
    auto m = bs::owner_markers(c.dir, "t");
    if (reviewed)
      CHECK(m && m->size() == 1 && (*m)[0] == (bs::SectionStart{5.0, std::string("drop")}));
    else
      CHECK(!m);
  }
  using bs::json::parse;
  CHECK_THROWS_EXACT(bs::reviewed_starts(parse("{\"sections_reviewed\": 1}"), "f"),
                     "f: sections_reviewed must be true or false, got 1");
  CHECK_THROWS_EXACT(bs::reviewed_starts(parse("{\"sections_reviewed\": true, \"sections\": {}}"), "f"),
                     "f: sections must be a list");
  CHECK_THROWS(bs::reviewed_starts(parse("{\"sections_reviewed\": true, \"sections\": [{\"time\": 1}]}"), "f"),
               "f: a section marker must be {time, type}");
  CHECK_THROWS_EXACT(
      bs::reviewed_starts(parse("{\"sections_reviewed\": true, \"sections\": [{\"time\": -1, \"type\": null}]}"), "f"),
      "f: a section marker's time must be a number >= 0, got -1");
  CHECK_THROWS_EXACT(
      bs::reviewed_starts(parse("{\"sections_reviewed\": true, \"sections\": [{\"time\": 1, \"type\": \"x\"}]}"), "f"),
      "f: unknown section type 'x'");
  CHECK_THROWS_EXACT(bs::reviewed_starts(parse("{\"sections_reviewed\": true, \"sections\": [{\"time\": 2, \"type\": "
                                               "null}, {\"time\": 2, \"type\": null}]}"),
                                         "f"),
                     "f: section markers must be sorted, one per time");
  auto none = bs::reviewed_starts(parse("{\"sections_reviewed\": true}"), "f");
  CHECK(none && none->empty());
  TempCorpus empty;
  CHECK_THROWS(bs::load_reviewed_sections(empty.dir), "no tracks (*.mp3)");
}

// ---- the track grid (blinky-corpus tests/test_track_grid.py) -------------------------------------------

constexpr double G_BPM = 128.0, G_BEAT = 60.0 / G_BPM, G_STEP = G_BEAT / 4, G_BAR = 4 * G_BEAT, G_ORIGIN = 0.25;
const Pattern G_FOUR{{0, 4, 8, 12}, {4, 12}};
const Pattern G_BREAK{{0, 6, 10}, {4, 12}};
const Pattern G_HALFTIME{{0, 2, 4, 12, 14}, {8}};
const Pattern G_TRAP{{0, 3, 10}, {3, 8, 13}};
const Pattern G_GROOVE{{0, 6, 10, 11}, {4, 12, 15}};

struct Extra {
  long long slot;
  char drum;
  long long every;
};

std::pair<vector<double>, vector<double>> grid_track(const Pattern& p, int n_bars = 48, double origin = G_ORIGIN,
                                                     double swing = 0.0, const vector<Extra>& extra = {},
                                                     const vector<std::pair<long long, char>>& lead = {}) {
  vector<double> k, s;
  auto put = [&](long long bar, long long slot, char drum) {
    (drum == 'k' ? k : s)
        .push_back(origin + static_cast<double>(bar) * G_BAR + static_cast<double>(slot) * G_STEP +
                   (slot % 2 ? swing : 0.0));
  };
  for (long long b = 0; b < n_bars; ++b) {
    for (long long x : p.K) put(b, x, 'k');
    for (long long x : p.S) put(b, x, 's');
    for (const auto& e : extra)
      if (b % e.every == 0) put(b, e.slot, e.drum);
  }
  for (const auto& [sl, d] : lead) put(-1, sl, d);
  std::sort(k.begin(), k.end());
  std::sort(s.begin(), s.end());
  return {k, s};
}

double bar_offset(double origin, double truth = G_ORIGIN, double bar = G_BAR) {
  double d = bs::np_mod(origin - truth, bar);
  return d > bar / 2 ? d - bar : d;
}

bs::TrackGrid grid(const vector<double>& k, const vector<double>& s) {
  return bs::track_grid(k, s, std::max(k.back(), s.back()) + 1.0);
}

void test_track_grid() {
  for (const Pattern* p : {&G_FOUR, &G_BREAK, &G_HALFTIME, &G_TRAP}) {
    auto [k, s] = grid_track(*p);
    for (long long off : {1, 2, 3, 5, 8, 15}) {  // bar 1 from a fit off by n 16ths
      auto b = bs::bar_phase(k, s, G_BEAT, G_ORIGIN + static_cast<double>(off) * G_STEP, k.back() + 1.0);
      CHECK_NEAR(bar_offset(b.origin), 0.0, 1e-9);
    }
    for (double start : {0.25, 0.25 + G_STEP, 0.25 + 3 * G_STEP, 1.3}) {  // end to end
      auto [k2, s2] = grid_track(*p, 48, start);
      auto g = grid(k2, s2);
      CHECK_NEAR(g.bpm, G_BPM, 0.01);
      CHECK_NEAR(bar_offset(g.origin_s, start), 0.0, 1e-3);
    }
  }
  {  // a kick and a snare together are one onset (edm-trap-electro's case)
    auto [k, s] = grid_track(G_TRAP, 48, G_ORIGIN, 0.0, {{7, 'k', 2}});
    CHECK_EQ(bs::beat_phase(k, s, G_STEP, G_ORIGIN + G_STEP), 3);
    CHECK_NEAR(bar_offset(grid(k, s).origin_s), 0.0, 1e-3);
  }
  {  // a halftime clap gets no beat of its own
    auto [k, s] = grid_track(G_HALFTIME);
    auto ki = bs::grid_detail::slot_indices(k, G_ORIGIN, G_STEP);
    auto si = bs::grid_detail::slot_indices(s, G_ORIGIN, G_STEP);
    for (long long c : {0, 4, 12}) CHECK(bs::downbeat_score(ki, si, c) == std::make_pair(48LL, false));
    CHECK_NEAR(bar_offset(grid(k, s).origin_s), 0.0, 1e-3);
  }
  {  // a backbeat counts where it is the snares' role; the half-bar tie goes to the kicks' entry
    auto [k, s] = grid_track(G_FOUR);
    auto ki = bs::grid_detail::slot_indices(k, G_ORIGIN, G_STEP);
    auto si = bs::grid_detail::slot_indices(s, G_ORIGIN, G_STEP);
    CHECK(bs::downbeat_score(ki, si, 0) == std::make_pair(48LL + 96, true));
    CHECK(bs::downbeat_score(ki, si, 4) == std::make_pair(48LL, false));
    CHECK(bs::downbeat_score(ki, si, 0) == bs::downbeat_score(ki, si, 8));
    for (long long off : {0, 8})
      CHECK_NEAR(
          bar_offset(bs::bar_phase(k, s, G_BEAT, G_ORIGIN + static_cast<double>(off) * G_STEP, k.back() + 1.0).origin),
          0.0, 1e-9);
    vector<double> drop;
    for (double t : k)
      if (t < G_ORIGIN + 16 * G_BAR || t >= G_ORIGIN + 24 * G_BAR) drop.push_back(t);
    CHECK_NEAR(bar_offset(bs::bar_phase(drop, s, G_BEAT, G_ORIGIN + 8 * G_STEP, k.back() + 1.0).origin), 0.0, 1e-9);
  }
  {  // the limit: four on the floor with a half-bar pickup reads half a bar off; a breakbeat doesn't
    const vector<std::pair<long long, char>> lead{{8, 'k'}, {12, 'k'}, {12, 's'}};
    auto [k, s] = grid_track(G_FOUR, 48, G_ORIGIN, 0.0, {}, lead);
    CHECK_NEAR(std::fabs(bar_offset(grid(k, s).origin_s)), G_BAR / 2, 1e-3);
    auto [k2, s2] = grid_track(G_BREAK, 48, G_ORIGIN, 0.0, {}, lead);
    CHECK_NEAR(bar_offset(grid(k2, s2).origin_s), 0.0, 1e-3);
  }
  for (double swing : {0.0, 0.020, 0.030, 2.0 / 3 * G_BEAT / 2 - G_STEP}) {  // swung 16ths keep the tempo
    auto [k, s] = grid_track(G_GROOVE, 48, G_ORIGIN, swing);
    auto g = grid(k, s);
    CHECK_NEAR(g.bpm, G_BPM, 0.01);
    CHECK_NEAR(bar_offset(g.origin_s), 0.0, 1e-3);
    if (swing >= 0.030) {
      vector<double> all = k;
      all.insert(all.end(), s.begin(), s.end());
      CHECK_NEAR(60 / bs::fit_grid(all).T, 1.5 * G_BPM, 0.05);
      CHECK_EQ(bs::meter(k, s).which, std::string("x2/3 tempo"));
    }
  }
  for (double bpm : {100.0, 140.0, 192.0}) {  // a straight track keeps its tempo
    const double beat = 60.0 / bpm;
    auto [k0, s0] = grid_track(G_BREAK);
    vector<double> k, s;
    for (double x : k0) k.push_back(G_ORIGIN + (x - G_ORIGIN) * beat / G_BEAT);
    for (double x : s0) s.push_back(G_ORIGIN + (x - G_ORIGIN) * beat / G_BEAT);
    auto m = bs::meter(k, s);
    CHECK_EQ(m.which, std::string("fit"));
    const double oct = std::log2(60 / m.T / bpm);
    CHECK_NEAR(oct, std::round(oct), 1e-4);
  }
  {  // bar_repeat
    auto [k, s] = grid_track(G_BREAK);
    CHECK_EQ(bs::bar_repeat(k, s, G_BEAT), 1.0);
    auto [k2, s2] = grid_track(G_BREAK, 48, G_ORIGIN, 0.0, {{14, 'k', 2}, {15, 's', 2}});
    CHECK_EQ(bs::bar_repeat(k2, s2, G_BEAT), 1.0);
    CHECK(bs::bar_repeat(k, s, G_BEAT * 2 / 3) < 0.2);
  }
  CHECK_THROWS_EXACT(bs::fit_grid({1.0, 2.0}), "only 2 kick/snare labels: too few to fit a grid");
  CHECK_EQ(bs::fold_beat(1.2), 0.6);
  CHECK_EQ(bs::fold_beat(0.25), 0.5);
}

// ---- score_cycles (score_run's composition) on a synthetic review --------------------------------------

void test_score_cycles() {
  TempCorpus c;
  const std::string mp3 = "audio";
  c.write("t.mp3", mp3);
  c.write("drums_adtof/t.kick_weighted.json", "{\"onsets\": []}");
  // 4/4 at 120 BPM from 0 s for 60 bars, a kick break at bars 20-27 (the snares go on), a minor hit and
  // a repeating unlabelled hat in the consensus
  std::string on = "[";
  std::vector<double> kicks, snares;
  for (long long b = 0; b < 60; ++b) {
    if (b < 20 || b >= 28)
      for (long long x : {0, 4, 8, 12}) kicks.push_back(static_cast<double>(b) * BAR + static_cast<double>(x) * STEP);
    for (long long x : {4, 12}) snares.push_back(static_cast<double>(b) * BAR + static_cast<double>(x) * STEP);
  }
  for (double k : kicks) on += "{\"time\": " + bs::json::repr(k) + ", \"type\": \"kick\"},";
  for (double s : snares) on += "{\"time\": " + bs::json::repr(s) + ", \"type\": \"snare\"},";
  on += "{\"time\": 30.875, \"type\": \"snare\", \"minor\": true}]";
  c.write("drums_human/t.drums.json", "{\"track\": \"t\", \"complete\": true, \"audio_sha256\": \"" +
                                          bs::sha256_hex(mp3) + "\", \"onsets\": " + on +
                                          ", \"sections_reviewed\": true, \"sections\": "
                                          "[{\"time\": 57.0, \"type\": \"drop\"}]}");
  c.write("t.onsets_consensus.json", "{\"onsets\": [{\"time\": 20.25}, {\"time\": 20.75}, {\"time\": 77.77}]}");
  const bs::Truth truth = bs::load_truth(c.dir, "t", 120.0);
  CHECK_EQ(truth.grid.beat_s, 0.5);
  CHECK_EQ(truth.q, 0.125);
  CHECK_EQ(truth.anchors.t.size(), 60u * 4 - 8u * 2);
  CHECK(truth.minor == (vector<double>{20.25, 20.75, 30.875}));
  CHECK_EQ(truth.bnd.size(), 1u);  // the label break at 56 s merged with the owner's drop at 57 s
  if (truth.bnd.size() == 1) CHECK(truth.bnd[0].t == 57.0 && truth.bnd[0].sources.size() == 2);
  // the perfect predictor: every anchor, on bar cycles
  vector<Cycle> perfect, empty;
  for (long long b = 0; b < 60; ++b) {
    const double s = static_cast<double>(b) * BAR;
    Cycle cy{s, BAR, {}, 16};
    for (double a : truth.anchors.t)
      if (a >= s && a < s + BAR) cy.times.push_back(a);
    perfect.push_back(cy);
    empty.push_back({s, BAR, {}, 16});
  }
  auto r = bs::score_cycles(perfect, truth, 10.0, 110.0);
  CHECK(!r.error);
  CHECK_EQ(r.windows, 97LL);
  CHECK(r.F[0] == 1.0 && r.F[1] == 1.0);
  CHECK(r.PL[0] > 0.6 && r.PL[0] == r.F[0] - r.F0[0]);
  CHECK_EQ(r.null, std::string("exact"));
  CHECK(r.relock.size() == 1 && r.relock[0] && r.relock[0]->t == 57.0 && r.relock[0]->tau == 0.0 &&
        r.relock[0]->locked);
  CHECK(r.lock_share.first == r.lock_share.second && r.lock_share.second > 0);
  auto e = bs::score_cycles(empty, truth, 10.0, 110.0);
  CHECK(e.F[0] == 0.0 && e.PL[0] == 0.0 && e.F0[0] == 0.0 && e.lock_share.first == 0);
  CHECK(e.relock.size() == 1 && e.relock[0] && !e.relock[0]->locked && e.relock[0]->tau == 30.0);
  auto none = bs::score_cycles({}, truth, 10.0, 110.0);
  CHECK(none.error && *none.error == "no cycles or no windows");
  auto d = bs::json::dump(r.as_dict());
  CHECK(d.find("\"F\": {\"f\": 1.0, \"u\": 1.0}") != std::string::npos);
  CHECK(d.find("\"relock_PL\": [{\"t\": 57.0, \"tau\": 0.0, \"locked\": true}]") != std::string::npos);
  CHECK(bs::json::dump(none.as_dict()) == "{\"cycles\": 0, \"windows\": 97, \"error\": \"no cycles or no windows\"}");
}

// ---- the corpus (optional): every complete review's truth, scored on its own anchors --------------------

void test_corpus(const fs::path& edm) {
  int n = 0;
  for (const auto& e : fs::directory_iterator(edm / bs::HUMAN_DIR)) {
    const std::string name = e.path().filename().string();
    const std::string suffix = ".drums.json";
    if (name.size() <= suffix.size() || name.substr(name.size() - suffix.size()) != suffix) continue;
    const auto doc = bs::json::parse_file(e.path());
    const auto* complete = doc.find("complete");
    if (!(complete && complete->is_true())) continue;
    const std::string stem = name.substr(0, name.size() - suffix.size());
    try {
      double last = 0;
      auto l = bs::load_drum_labels(e.path(), edm / (stem + ".onsets_consensus.json"));
      for (double t : l.kicks) last = std::max(last, t);
      const bs::Truth truth = bs::load_truth(edm, stem, last + 2.0);
      ++g_checks;
      if (!(truth.q > 0.075 && truth.q < 0.15 && truth.anchors.t.size() > 100)) {
        ++g_failures;
        std::cerr << stem << ": implausible truth (q " << truth.q << ")\n";
      }
      // bar cycles on the grid predicting every anchor: F 1, PL above 0, the exact null
      const double bar = 4 * truth.grid.beat_s;
      vector<Cycle> cyc;
      for (double s = truth.grid.origin_s - 10 * bar; s < last + bar; s += bar) {
        Cycle c{s, bar, {}, 16};
        for (double a : truth.anchors.t)
          if (a >= s && a < s + bar) c.times.push_back(a);
        cyc.push_back(c);
      }
      const double end = std::min(last, 70.0);
      auto r = bs::score_cycles(cyc, truth, 10.0, end);
      ++g_checks;
      if (r.error || !(r.F[0] == 1.0 && r.PL[0] > 0.3 && r.null == "exact")) {
        ++g_failures;
        std::cerr << stem << ": the perfect predictor scores F " << r.F[0] << ", PL " << r.PL[0] << " (" << r.null
                  << ")\n";
      }
      ++n;
    } catch (const std::exception& ex) {
      ++g_failures;
      std::cerr << stem << ": " << ex.what() << "\n";
    }
  }
  std::cout << "corpus: " << n << " complete reviews' truth loaded and scored\n";
  CHECK(n > 0);
}

}  // namespace

int main(int argc, char** argv) {
  test_numpy_arithmetic();
  test_pair_index();
  test_dedup();
  test_table();
  test_dense_grid_pays_for_its_false_predictions();
  test_deciding_null_ignores_the_bins();
  test_a_shuffled_pattern_sits_at_chance();
  test_periods_and_rotation();
  test_swing();
  test_label_breaks_and_boundaries();
  test_relock();
  test_predictions_in_a_break();
  test_drumless_predictions_are_charged();
  test_micro_f();
  test_entry_weighted_row();
  test_an_always_empty_predictor_scores_zero();
  test_horizons();
  test_four_on_the_floor();
  test_dontcare();
  test_a_cycle_that_starts_before_its_predecessor_is_kept();
  test_bar_null();
  test_exact_null_equals_the_enumeration();
  test_draws_and_the_sampled_null();
  test_unlabelled_repeats();
  test_dontcare_events_and_consensus();
  test_owner_markers();
  test_track_grid();
  test_score_cycles();
  if (argc > 1) test_corpus(argv[1]);
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
