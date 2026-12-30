// pattern_summary.h against tracks whose pattern is known by construction. These check the code;
// they are never training data.
#include <algorithm>
#include <random>

#include "../blinky_scoring/drum_onsets.h"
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

int count(const bs::PatternSummary& s, double from, double to = 1.0) {  // hits with a rate in [from, to]
  return static_cast<int>(std::count_if(s.hits.begin(), s.hits.end(), [&](const auto& x) { return x.rate >= from && x.rate <= to; }));
}

void test_known_pattern() {
  std::mt19937 g(1);
  Hits h;
  add(h, BREAKBEAT, 2.0, 30, 0.7, g);
  const auto s = bs::summarize_pattern(h);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK_EQ(s.positions.size(), 5u);
  CHECK_EQ(count(s, 0.75), 150);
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
  CHECK(count(s, 0.75) >= static_cast<int>(kept));
  CHECK(count(s, 0.75) <= static_cast<int>(kept) + 12);  // a stray on a missed position
  const auto likely = std::count_if(s.expected.begin(), s.expected.end(), [](const auto& e) { return e.rate > 0.5; });
  CHECK(likely >= 298 && likely <= 300);  // missed hits are still expected (one before the first hit isn't)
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
  CHECK_EQ(count(s, 0.75), 80);
  CHECK_EQ(count(s, 0.25, 0.74), n);
  double due = 0;  // each expected hit carries its rate: the sum is the hits themselves
  for (const auto& e : s.expected) due += e.rate;
  CHECK_NEAR(due, 80 + n, 0.6);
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
  CHECK_EQ(count(s, 0.75), 1500);
  std::shuffle(h.begin(), h.end(), g);
  const auto r = bs::summarize_pattern(h);
  CHECK(bs::json::dump(bs::summary_json(r)) == bs::json::dump(bs::summary_json(s)));
}

// The hits' classes cost bits with or without a pattern: three classes on one cycle save at least what
// each saves alone.
void test_classes_are_paid_for_on_both_sides() {
  std::mt19937 g(10);
  std::uniform_real_distribution<double> u(0, 1);
  Hits all;
  double alone = 0;
  for (int c = 0; c < 3; ++c) {
    Hits h;
    for (int k = 0; k < 50; ++k)
      for (int i = 0; i < 4; ++i)
        if (u(g) < 0.85) h.push_back({k * 2.0 + i * 0.5 + (i == c ? 0.125 : 0.0) + 0.01 * u(g), c});
    const auto s = bs::summarize_pattern(h);
    CHECK_NEAR(s.cycle, 2.0, 0.001);
    alone += s.bits_per_hit * static_cast<double>(h.size());
    all.insert(all.end(), h.begin(), h.end());
  }
  const auto s = bs::summarize_pattern(all);
  CHECK_NEAR(s.cycle, 2.0, 0.001);
  CHECK(s.bits_per_hit * static_cast<double>(all.size()) >= alone);
}

// Low thumps and high noise bursts at known times, over faint noise.
void test_drum_onsets() {
  std::mt19937 g(9);
  std::normal_distribution<float> noise(0, 1);
  bs::Wav w;
  w.rate = 44100;
  w.mono.resize(44100 * 20);
  for (float& x : w.mono) x = 1e-4f * noise(g);
  std::vector<double> low, high;
  for (int i = 0; i < 36; ++i) low.push_back(0.5 + i * 0.5);
  for (int i = 0; i < 36; ++i) high.push_back(0.75 + i * 0.5);
  for (double t : low)
    for (int i = 0; i < 8000; ++i)
      w.mono[static_cast<std::size_t>(t * 44100) + static_cast<std::size_t>(i)] +=
          0.6f * static_cast<float>(std::exp(-i / 2500.0) * std::sin(2 * 3.14159265 * 60 * i / 44100.0));
  auto of = [](const std::vector<bs::SumHit>& h, int cls) {
    std::vector<double> t;
    for (const auto& x : h)
      if (x.cls == cls) t.push_back(x.t);
    return t;
  };
  const auto thumps = bs::drum_onsets(w);
  CHECK_EQ(of(thumps, 0).size(), low.size());
  CHECK_EQ(bs::match_count(of(thumps, 0), low, 0.020), 36);
  float before = 0;
  for (double t : high)
    for (int i = 0; i < 2000; ++i) {  // noise, high-passed twice by its own difference
      const float n = noise(g), d = n - before;
      before = n;
      w.mono[static_cast<std::size_t>(t * 44100) + static_cast<std::size_t>(i)] += 0.1f * static_cast<float>(std::exp(-i / 500.0)) * d;
    }
  const auto h = bs::drum_onsets(w);
  CHECK_EQ(of(h, 0).size(), low.size());
  CHECK_EQ(bs::match_count(of(h, 0), low, 0.020), 36);
  CHECK_EQ(bs::match_count(of(h, 2), high, 0.020), 36);
  CHECK(of(h, 2).size() <= 38);
  for (const auto& x : h)
    if (x.cls == 0) CHECK(x.strength > 0.5 && x.strength < 1.5);
  const auto s = bs::summarize_pattern(h);
  CHECK(s.clear);
  CHECK_NEAR(s.cycle, 0.5, 0.001);
  w.rate = 48000;
  CHECK_THROWS(bs::drum_onsets(w), "44100");
  // A range with nothing in it has no hits, however its noise is shaped.
  bs::Wav thump;
  thump.rate = 44100;
  thump.mono.assign(44100 * 10, 0.0f);
  for (int k = 0; k < 18; ++k)
    for (int i = 0; i < 20000; ++i)
      thump.mono[static_cast<std::size_t>(22050 * k + 4000 + i)] +=
          0.6f * static_cast<float>(std::min(1.0, i / 400.0) * std::exp(-i / 2500.0) * std::sin(2 * 3.14159265 * 60 * i / 44100.0));
  for (float& x : thump.mono) x += 1e-5f * noise(g);
  CHECK_EQ(of(bs::drum_onsets(thump), 2).size(), 0u);
}

void test_wav() {
  const fs::path p = fs::temp_directory_path() / "blinky_pattern_summary_test.wav";
  auto u32 = [](std::uint32_t v) { return std::string(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [](std::uint16_t v) { return std::string(reinterpret_cast<const char*>(&v), 2); };
  auto put = [&](std::uint16_t bits) {
    const std::string fmt = "fmt " + u32(16) + u16(1) + u16(2) + u32(44100) + u32(176400) + u16(4) + u16(bits);
    const std::string data = "LIST" + u32(3) + "abc" + std::string(1, 0) + "data" + u32(8) + u16(16384) + u16(0) + u16(0x8000) + u16(0x8000);
    std::ofstream(p, std::ios::binary) << "RIFF" + u32(static_cast<std::uint32_t>(4 + fmt.size() + data.size())) + "WAVE" + fmt + data;
  };
  put(16);
  const auto w = bs::read_wav(p);
  CHECK_EQ(w.rate, 44100);
  CHECK_EQ(w.mono.size(), 2u);
  CHECK_NEAR(w.mono[0], 0.25, 1e-6);
  CHECK_NEAR(w.mono[1], -1.0, 1e-6);
  put(24);
  CHECK_THROWS(bs::read_wav(p), "16-bit");
  fs::remove(p);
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
  test_classes_are_paid_for_on_both_sides();
  test_drum_onsets();
  test_wav();
  if (argc > 1) test_corpus(argv[1]);
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
