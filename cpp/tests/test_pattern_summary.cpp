// pattern_summary.h against tracks whose pattern is known by construction. These check the code;
// they are never training data.
#include <algorithm>
#include <random>

#include "../blinky_scoring/drum_scoring.h"
#include "../blinky_scoring/labels.h"
#include "../blinky_scoring/pattern_summary.h"
#include "check.h"

namespace bs = blinky_scoring;
using Hits = std::vector<bs::SumHit>;

namespace {

struct Pos {
  double phase;
  int cls;
};

// `n` cycles of `pat` from `t0`, each hit moved by up to `jitter` s.
void add(Hits& h, const std::vector<Pos>& pat, double cycle, int n, double t0, std::mt19937& g, double jitter = 0.005) {
  std::uniform_real_distribution<double> u(-jitter, jitter);
  for (int k = 0; k < n; ++k)
    for (const auto& p : pat) h.push_back({t0 + k * cycle + p.phase + u(g), p.cls});
}

const std::vector<Pos> BREAKBEAT = {{0, 0}, {0.5, 1}, {0.875, 0}, {1.25, 0}, {1.5, 1}};  // 2 s

int count(const bs::PatternSummary& s, bs::Role r) {
  return static_cast<int>(std::count_if(s.hits.begin(), s.hits.end(), [&](const auto& x) { return x.role == r; }));
}

void test_known_pattern() {
  std::mt19937 g(1);
  Hits h;
  add(h, BREAKBEAT, 2.0, 30, 0.7, g);
  const auto s = bs::summarize_pattern(h);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK_EQ(s.positions.size(), 5u);
  CHECK_EQ(count(s, bs::Role::Core), 150);
  CHECK_EQ(s.sections.size(), 1u);
  CHECK_EQ(s.breaks.size(), 0u);
  CHECK_EQ(s.expected.size(), 150u);
}

void test_shortest_cycle_and_odd_cycle() {
  std::mt19937 g(2);
  Hits four;
  add(four, {{0, 0}}, 0.47, 200, 0, g);
  CHECK_NEAR(bs::summarize_pattern(four).cycle, 0.47, 0.001);  // not a multiple
  Hits odd;  // seven half-beats: no 4/4 assumed
  add(odd, {{0, 0}, {0.6, 1}, {0.75, 0}}, 1.05, 60, 0, g);
  const auto s = bs::summarize_pattern(odd);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 1.05, 0.001);
  Hits last;  // only the last snare of four differs: the long cycle is the pattern
  for (int b = 0; b < 160; ++b) {
    last.push_back({b * 0.5, 0});
    if (b % 2 == 1) last.push_back({b * 0.5 + (b % 8 == 7 ? 0.125 : 0.0), 1});
  }
  CHECK_NEAR(bs::summarize_pattern(last).cycle, 4.0, 0.001);
}

void test_mislabels_drop_out() {
  std::mt19937 g(3);
  std::uniform_real_distribution<double> u(0, 1);
  Hits clean, h;
  add(clean, BREAKBEAT, 2.0, 60, 0, g);
  for (const auto& x : clean)
    if (u(g) > 0.12) h.push_back(x);
  const std::size_t kept = h.size();
  for (int i = 0; i < 40; ++i) h.push_back({u(g) * 120, i % 2});
  const auto s = bs::summarize_pattern(h);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK(count(s, bs::Role::Core) >= static_cast<int>(kept));
  CHECK(count(s, bs::Role::Core) <= static_cast<int>(kept) + 12);  // a stray on a missed position
  CHECK(s.expected.size() >= 298 && s.expected.size() <= 300);  // the missed hits are still expected
                                                               // (one before the first hit isn't)
}

void test_sometimes() {
  std::mt19937 g(4);
  Hits h;
  add(h, {{0, 0}, {1.0, 1}}, 2.0, 40, 0, g);
  int n = 0;
  for (int k = 0; k < 40; ++k)
    if (k * 7 % 16 < 8) {
      h.push_back({k * 2.0 + 1.625, 0});
      ++n;
    }
  const auto s = bs::summarize_pattern(h);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK_EQ(count(s, bs::Role::Core), 80);
  CHECK_EQ(count(s, bs::Role::Sometimes), n);
  CHECK_EQ(s.expected.size(), 80u);  // only the core is expected
}

void test_fill_and_return() {
  std::mt19937 g(5);
  Hits h;
  add(h, BREAKBEAT, 2.0, 15, 0, g);
  for (int i = 0; i < 16; ++i) h.push_back({30.06 + i * 0.12, 1});  // a snare roll for one cycle
  add(h, BREAKBEAT, 2.0, 15, 32, g);
  const auto s = bs::summarize_pattern(h);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK_EQ(s.breaks.size(), 1u);
  if (s.breaks.size() == 1) {
    CHECK(s.breaks[0].returned);
    CHECK_NEAR(s.breaks[0].start, 30.0, 0.1);
    CHECK_NEAR(s.breaks[0].end, 32.0, 0.05);
  }
}

void test_new_pattern_is_not_a_fill() {
  std::mt19937 g(6);
  Hits h;
  add(h, BREAKBEAT, 2.0, 20, 0, g);
  add(h, {{0.25, 0}, {0.75, 1}, {1.0, 0}, {1.75, 1}}, 2.0, 20, 40, g);
  const auto s = bs::summarize_pattern(h);
  CHECK_EQ(s.sections.size(), 2u);
  CHECK_EQ(s.breaks.size(), 0u);
  if (s.sections.size() == 2) {
    CHECK(s.sections[0].pattern != s.sections[1].pattern);
    CHECK_NEAR(s.sections[1].start, 40.0, 0.3);
  }
}

void test_random_is_unclear() {
  std::mt19937 g(7);
  std::uniform_real_distribution<double> u(0, 1);
  for (int k = 0; k < 20; ++k) {
    Hits h, grid;
    for (int i = 0; i < 200; ++i) h.push_back({u(g) * 100, u(g) < 0.6 ? 0 : 1});
    const auto s = bs::summarize_pattern(h);
    CHECK(!s.clear);
    CHECK(s.bits_per_hit <= 0);
    for (int i = 0; i < 800; ++i)  // random 16ths: a grid, but no pattern on it
      if (u(g) < 0.3) grid.push_back({i * 0.125, u(g) < 0.6 ? 0 : 1});
    CHECK(!bs::summarize_pattern(grid).clear);
  }
  CHECK(!bs::summarize_pattern({}).clear);
  CHECK(!bs::summarize_pattern({{1, 0}, {2, 0}, {3, 0}}).clear);
}

void test_long_track_and_order() {
  std::mt19937 g(8);
  Hits h;
  const double P = 1.8727;  // off the search's bins: 300 cycles must still line up
  add(h, BREAKBEAT, P, 300, 0.3, g, 0.008);
  auto s = bs::summarize_pattern(h);
  CHECK_NEAR(s.cycle, P, 0.0002);
  CHECK_EQ(count(s, bs::Role::Core), 1500);
  std::shuffle(h.begin(), h.end(), g);
  const auto r = bs::summarize_pattern(h);
  CHECK(bs::json::dump(bs::summary_json(r)) == bs::json::dump(bs::summary_json(s)));
}

void test_corpus(const fs::path& edm) {
  int n = 0;
  for (const auto& e : fs::directory_iterator(edm / "drums_human")) {
    const std::string name = e.path().filename().string(), stem = name.substr(0, name.find('.'));
    const auto lab = bs::load_drum_labels(e.path(), edm / (stem + ".onsets_consensus.json"));
    Hits h;
    for (double t : lab.kicks) h.push_back({t, 0});
    for (double t : lab.snares) h.push_back({t, 1});
    const auto s = bs::summarize_pattern(h);
    CHECK_EQ(s.hits.size(), h.size());
    ++n;
  }
  CHECK(n > 0);
}

}  // namespace

int main(int argc, char** argv) {
  test_known_pattern();
  test_shortest_cycle_and_odd_cycle();
  test_mislabels_drop_out();
  test_sometimes();
  test_fill_and_return();
  test_new_pattern_is_not_a_fill();
  test_random_is_unclear();
  test_long_track_and_order();
  if (argc > 1) test_corpus(argv[1]);
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
