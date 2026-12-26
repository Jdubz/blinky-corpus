// Known-answer tests of the C++ scorer (cpp/blinky_scoring/). Every case is built by hand; the
// must-fail mutants (mutant.h, run by cpp/check.sh) check that the cases catch each defect.
//
//   test_scoring              the unit cases
//   test_scoring <corpus/edm> also parse every JSON file there and load every track's drum labels
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <vector>

#include <unistd.h>

#include "../blinky_scoring/scoring.h"
#include "check.h"

namespace bs = blinky_scoring;
namespace fs = std::filesystem;
using bs::json::Value;

// A deterministic jitter in [-amp, amp] (no RNG: the cases are fixed).
static double jitter(int i, double amp) { return ((i * 37 % 11) - 5) / 5.0 * amp; }

static std::vector<bs::Detection> at(const std::vector<double>& times, double lag_s,
                                     double jitter_s = 0.0) {
  std::vector<bs::Detection> out;
  for (std::size_t i = 0; i < times.size(); ++i)
    out.emplace_back(times[i] + lag_s + jitter(static_cast<int>(i), jitter_s), 1.0);
  return out;
}

// test_lag.py's groove: four-on-the-floor kicks, snares on 2 and 4, every fourth bar a fill.
static void groove(std::vector<double>& kicks, std::vector<double>& snares, int bars = 16) {
  const double beat = 60.0 / 128.0;
  for (int b = 0; b < bars; ++b) {
    double t0 = 1.0 + b * 4 * beat;
    for (int i = 0; i < 4; ++i) kicks.push_back(t0 + i * beat);
    if (b % 4 == 3) {
      kicks.push_back(t0 + 2.5 * beat);
      kicks.push_back(t0 + 3.5 * beat);
      snares.push_back(t0 + beat);
    } else {
      snares.push_back(t0 + beat);
      snares.push_back(t0 + 3 * beat);
    }
  }
  std::sort(kicks.begin(), kicks.end());
  std::sort(snares.begin(), snares.end());
}

static std::vector<double> merged(std::vector<double> a, const std::vector<double>& b) {
  a.insert(a.end(), b.begin(), b.end());
  std::sort(a.begin(), a.end());
  return a;
}

// ---- json.h ---------------------------------------------------------------------------------

static void test_json_reads_what_python_reads() {
  Value v = bs::json::parse(
      " {\"a\": [1, -2.5e1, 0.125, \"x\\u00e9\\ud83d\\ude00\\n\\\"\\\\\\/\"], \"b\": null,"
      " \"c\": true, \"d\": false, \"e\": {}, \"f\": [], \"a\": 7} ");
  CHECK(v.is_object());
  CHECK_EQ(v.size(), 6u);
  CHECK_EQ(v.keys()[0], std::string("a"));  // a duplicate keeps the first position, last value
  CHECK(v.at("a").is_int());
  CHECK_EQ(v.at("a").as_number(), 7.0);
  CHECK(v.at("b").is_null());
  CHECK(v.at("c").is_true());
  CHECK(!v.at("d").is_true() && v.at("d").is_bool());
  CHECK(v.at("e").is_object() && v.at("e").size() == 0);
  CHECK(v.at("f").is_array() && v.at("f").size() == 0);
  Value w = bs::json::parse("[1, -2.5e1, 0.125, \"x\\u00e9\\ud83d\\ude00\\n\\\"\\\\\\/\"]");
  CHECK(w.as_array()[0].is_int());
  CHECK(!w.as_array()[1].is_int());
  CHECK_EQ(w.as_array()[1].as_number(), -25.0);
  CHECK_EQ(w.as_array()[3].as_string(), std::string("x\xc3\xa9\xf0\x9f\x98\x80\n\"\\/"));
  // json.dumps' text: separators, ensure_ascii, repr floats, ints as ints.
  CHECK_EQ(bs::json::dump(w), std::string("[1, -25.0, 0.125, \"x\\u00e9\\ud83d\\ude00\\n\\\"\\\\/\"]"));
  CHECK_EQ(bs::json::dump(v.at("e")), std::string("{}"));
  CHECK(v.at("a").truthy());
  CHECK(!Value::number(0.0).truthy() && !Value("").truthy() && Value("x").truthy());
  CHECK_THROWS(v.at("zz"), "KeyError: 'zz'");
}

static void test_json_refuses_malformed_input() {
  const char* bad[] = {"",          "{",          "[1,]",         "{\"a\":1,}",    "[1] [2]",
                       "NaN",       "Infinity",   "-Infinity",    "01",            "1.",
                       ".5",        "-",          "1e",           "+1",            "\"abc",
                       "\"a\tb\"",  "\"\\x\"",    "\"\\ud800\"",  "\"\\udc00\"",   "\"\\u12\"",
                       "tru",       "nul",        "{a: 1}",       "{\"a\" 1}",     "[1 2]",
                       "\xef\xbb\xbf{}", "1e999", "'a'"};
  for (const char* s : bad) {
    bool threw = false;
    try {
      bs::json::parse(s);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    ++g_checks;
    if (!threw) {
      ++g_failures;
      std::cerr << "json accepted malformed input: " << s << "\n";
    }
  }
  std::string deep(600, '[');
  deep += std::string(600, ']');
  CHECK_THROWS(bs::json::parse(deep), "nesting too deep");
  CHECK_THROWS(bs::json::parse_file("/nonexistent/x.json"),
               "[Errno 2] No such file or directory: '/nonexistent/x.json'");
}

static void test_python_float_formatting() {
  CHECK_EQ(bs::json::repr(1.0), std::string("1.0"));
  CHECK_EQ(bs::json::repr(0.0001), std::string("0.0001"));
  CHECK_EQ(bs::json::repr(0.00001), std::string("1e-05"));
  CHECK_EQ(bs::json::repr(123.4), std::string("123.4"));
  CHECK_EQ(bs::json::repr(1e16), std::string("1e+16"));
  CHECK_EQ(bs::json::repr(1e15), std::string("1000000000000000.0"));
  CHECK_EQ(bs::json::repr(0.1 + 0.2), std::string("0.30000000000000004"));
  CHECK_EQ(bs::json::repr(-0.0), std::string("-0.0"));
  CHECK_EQ(bs::json::repr(2.5e-7), std::string("2.5e-07"));
  // round(x, n): the exact binary value, half to even.
  CHECK_EQ(bs::json::py_round(0.125, 2), 0.12);
  CHECK_EQ(bs::json::py_round(0.375, 2), 0.38);
  CHECK_EQ(bs::json::py_round(2.675, 2), 2.67);  // 2.675 is 2.67499999... in binary
  CHECK_EQ(bs::json::py_round(2.0 / 3.0, 4), 0.6667);
  CHECK(is_nan(bs::json::py_round(bs::kNaN, 4)));
  CHECK_EQ(bs::json::format_fixed(2.5, 0), std::string("2"));
  CHECK_EQ(bs::json::format_fixed(3.5, 0), std::string("4"));
  CHECK_EQ(bs::json::format_fixed(-50.0, 0), std::string("-50"));
}

// ---- sha256.h -------------------------------------------------------------------------------

static void test_sha256_nist_vectors() {
  // FIPS 180-2 appendix B / NIST CSRC examples.
  CHECK_EQ(bs::sha256_hex(""),
           std::string("e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));
  CHECK_EQ(bs::sha256_hex("abc"),
           std::string("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));
  CHECK_EQ(bs::sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
           std::string("248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
  CHECK_EQ(bs::sha256_hex("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjk"
                          "lmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
           std::string("cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"));
  CHECK_EQ(bs::sha256_hex(std::string(1000000, 'a')),
           std::string("cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"));
  // Incremental updates in odd chunks, across block boundaries, give the same digest.
  std::string msg(1000, 'x');
  for (std::size_t i = 0; i < msg.size(); ++i) msg[i] = static_cast<char>(i * 7 + 3);
  bs::Sha256 h;
  for (std::size_t i = 0; i < msg.size(); i += 61) h.update(std::string_view(msg).substr(i, 61));
  CHECK_EQ(h.hexdigest(), bs::sha256_hex(msg));
}

// ---- onset_scoring.h ------------------------------------------------------------------------

static std::vector<bs::GtHit> hits_at(const std::vector<double>& times, double strength = 1.0) {
  std::vector<bs::GtHit> out;
  for (double t : times) out.push_back({t, strength, true});
  return out;
}

static void test_estimate_audio_latency() {
  auto hits = hits_at({1.0, 2.0, 3.0, 4.0});
  // A planted 20 ms latency.
  std::vector<bs::OnsetDetection> det{{1020, 1}, {2020, 1}, {3020, 1}, {4020, 1}};
  auto lat = bs::estimate_audio_latency(det, hits, 10000);
  CHECK(lat.has_value());
  CHECK_EQ(*lat, 20.0);
  // Fewer than 3 offsets: none.
  CHECK(!bs::estimate_audio_latency({{1020, 1}, {2020, 1}}, hits, 10000).has_value());
  // Offsets of 350 ms or more are dropped.
  CHECK(!bs::estimate_audio_latency({{1400, 1}, {2400, 1}, {3020, 1}}, hits, 10000).has_value());
  // Hits after the audio's end aren't expected; a hit that isn't expected is ignored.
  std::vector<bs::GtHit> h2 = hits;
  h2[0].expect_trigger = false;
  CHECK(!bs::estimate_audio_latency({{1020, 1}, {2020, 1}, {3020, 1}}, hits, 2500).has_value());
  // 1020's nearest is now 2000 (-980: dropped); 1990 and 2010 remain: 2 < 3.
  CHECK(!bs::estimate_audio_latency({{1020, 1}, {1990, 1}, {2010, 1}}, h2, 10000).has_value());
  CHECK(bs::estimate_audio_latency({{1020, 1}, {1990, 1}, {2010, 1}}, hits, 10000).has_value());
  // A tie in count goes to the bucket nearer 0, and between -30 and +30 to the one seen first.
  CHECK_EQ(*bs::estimate_audio_latency({{970, 1}, {1970, 1}, {3030, 1}, {4030, 1}}, hits, 10000),
           -30.0);
  CHECK_EQ(*bs::estimate_audio_latency({{960, 1}, {1960, 1}, {3010, 1}, {4010, 1}}, hits, 10000),
           10.0);
  // The peak's neighbours (one bucket either side) are averaged: 10, 20, 20 -> 50/3.
  CHECK_NEAR(*bs::estimate_audio_latency({{1010, 1}, {2020, 1}, {3020, 1}}, hits, 10000),
             50.0 / 3.0, 1e-12);
  // With 5 strong detections (> 0.5), the weak ones are left out.
  std::vector<bs::OnsetDetection> mixed{{1020, 0.9}, {2020, 0.9}, {3020, 0.9}, {4020, 0.9},
                                        {5020, 0.9}, {1100, 0.5}, {2100, 0.2}, {3100, 0.4}};
  CHECK_EQ(*bs::estimate_audio_latency(mixed, hits_at({1, 2, 3, 4, 5}), 10000), 20.0);
}

static void test_match_events_f1() {
  // Nearest, not first: 1.0 takes 1.0, and 1.09 finds nothing left within 0.1.
  auto r = bs::match_events_f1({1.0, 1.09}, {0.92, 1.0}, 0.1);
  CHECK_EQ(r.tp, 1);
  CHECK_EQ(r.precision, 0.5);
  CHECK_EQ(r.recall, 0.5);
  CHECK_EQ(r.f1, 0.5);
  // The tolerance is inclusive (dyadic values, so the distance is exact).
  CHECK_EQ(bs::match_events_f1({1.25}, {1.0}, 0.25).tp, 1);
  CHECK_EQ(bs::match_events_f1({0.75}, {1.0}, 0.25).tp, 1);
  CHECK_EQ(bs::match_events_f1({1.25}, {1.0}, 0.125).tp, 0);
  // Empty lists score 0, not NaN.
  auto e = bs::match_events_f1({}, {1.0}, 0.1);
  CHECK(e.precision == 0.0 && e.recall == 0.0 && e.f1 == 0.0 && e.tp == 0);
  auto e2 = bs::match_events_f1({1.0}, {}, 0.1);
  CHECK(e2.precision == 0.0 && e2.recall == 0.0 && e2.f1 == 0.0);
  // One-to-one.
  CHECK_EQ(bs::match_events_f1({1.0, 1.01, 1.02}, {1.0}, 0.1).tp, 1);
}

static void test_dedup_strong_onsets() {
  std::vector<bs::GtHit> h{{1.3, 0.6, true}, {1.0, 1.0, true}, {1.05, 1.0, true}, {1.2, 0.5, true},
                           {1.5, 0.9, true}};
  auto ref = bs::dedup_strong_onsets(h);
  // strong (>= 0.6): 1.0, 1.05, 1.3, 1.5; 1.05 is within 70 ms of 1.0.
  CHECK_EQ(ref.size(), 3u);
  CHECK(ref.size() == 3 && ref[0] == 1.0 && ref[1] == 1.3 && ref[2] == 1.5);
  CHECK_EQ(bs::PLAUSIBLE_LATENCY_MIN, -50.0);
  CHECK_EQ(bs::PLAUSIBLE_LATENCY_MAX, 300.0);
  CHECK_EQ(bs::ONSET_TOLERANCE_SEC, 0.10);
  CHECK_EQ(bs::MIN_ONSET_STRENGTH, 0.6);
  CHECK_EQ(bs::ONSET_DEDUP_SEC, 0.070);
}

// ---- drum_scoring.h: matching ---------------------------------------------------------------

static void test_match_count() {
  // Exactly +-tol matches (dyadic values: the arithmetic is exact).
  CHECK_EQ(bs::match_count({1.25}, {1.0}, 0.25), 1);
  CHECK_EQ(bs::match_count({0.75}, {1.0}, 0.25), 1);
  CHECK_EQ(bs::match_count({1.375}, {1.0}, 0.25), 0);
  // One-to-one and maximal: two detections, one label; two labels, one detection.
  CHECK_EQ(bs::match_count({1.0, 1.01}, {1.0}, 0.05), 1);
  CHECK_EQ(bs::match_count({1.0}, {0.98, 1.02}, 0.05), 1);
  // A detection too late for one label is kept for the next.
  CHECK_EQ(bs::match_count({2.0}, {1.0, 2.0}, 0.1), 1);
  CHECK_EQ(bs::match_count({1.04, 2.0}, {1.0, 1.08, 2.0}, 0.05), 2);
  CHECK_EQ(bs::match_count({}, {1.0}, 0.05), 0);
  CHECK(bs::near({1.0, 2.0}, 2.25, 0.25) && bs::near({1.0, 2.0}, 0.75, 0.25));
  CHECK(!bs::near({1.0, 2.0}, 1.5, 0.25) && !bs::near({}, 1.0, 1.0));
}

static void test_match_dont_care() {
  auto m = bs::match_dont_care({1.0, 2.0, 3.0}, {1.0}, {2.0}, 0.05);
  CHECK(m.tp == 1 && m.on_minor == 1 && m.fp == 1 && m.fn == 0 && m.n_minor == 1);
  CHECK_EQ(m.precision(), 0.5);
  CHECK_EQ(m.recall(), 1.0);
  CHECK_EQ(m.minor_rate(), 1.0);
  // The truth is matched first: a minor hit beside a real one never takes its detection.
  auto t = bs::match_dont_care({1.02}, {1.04}, {1.0}, 0.05);
  CHECK(t.tp == 1 && t.on_minor == 0 && t.fp == 0);
  // An undetected minor hit is no miss; empty don't-care set is match_count.
  auto u = bs::match_dont_care({1.0}, {1.0}, {5.0}, 0.05);
  CHECK(u.fn == 0 && u.on_minor == 0 && u.minor_rate() == 0.0);
  auto n = bs::match_dont_care({1.0, 3.0}, {1.0, 2.0}, {}, 0.05);
  CHECK(n.tp == 1 && n.fp == 1 && n.fn == 1 && is_nan(n.minor_rate()));
  CHECK(is_nan(bs::match_dont_care({}, {}, {}, 0.05).precision()));
}

static void test_drum_hits() {
  // A kick and a snare in unison are one hit at the first's time; two kicks never merge.
  auto h = bs::drum_hits({1.0, 3.0, 3.02}, {1.01, 5.0});
  CHECK(h.size() == 4 && h[0] == 1.0 && h[1] == 3.0 && h[2] == 3.02 && h[3] == 5.0);
  // kick, snare, kick within 30 ms: the first two are one hit, the third its own.
  auto k = bs::drum_hits({1.0, 1.02}, {1.01});
  CHECK(k.size() == 2 && k[0] == 1.0 && k[1] == 1.02);
  // Over 30 ms apart: two hits.
  CHECK_EQ(bs::drum_hits({1.0}, {1.04}).size(), 2u);
  // At the same time: one hit.
  CHECK_EQ(bs::drum_hits({2.0}, {2.0}).size(), 1u);
}

// ---- labels.h: DrumLabels -------------------------------------------------------------------

static void test_window() {
  bs::DrumLabels l;
  l.kicks = {1.0, 2.0, 3.0};
  l.snares = {2.0, 4.0};
  l.hats = {0.5, 2.5};
  l.minor_snares = {2.5, 3.0};
  l.minor_kicks = {1.5};
  l.source = "x";
  l.dropped = 4;
  auto w = l.window(2.0, 3.0, 0.5);
  CHECK(w.kicks.size() == 1 && w.kicks[0] == 1.5);  // 2.0 in, 3.0 out (end exclusive)
  CHECK(w.snares.size() == 1 && w.snares[0] == 1.5);
  CHECK(w.hats.size() == 1 && w.hats[0] == 2.0);
  CHECK(w.minor_snares.size() == 1 && w.minor_snares[0] == 2.0);
  CHECK(w.minor_kicks.empty());
  CHECK_EQ(w.source, std::string("x"));
  CHECK_EQ(w.dropped, 0);
  auto m = l.minor();
  CHECK(m.size() == 3 && m[0] == 1.5 && m[1] == 2.5 && m[2] == 3.0);
}

// ---- lag.h ----------------------------------------------------------------------------------

static void test_mcnemar() {
  CHECK_EQ(bs::mcnemar_p(0, 0), 1.0);
  CHECK_EQ(bs::mcnemar_p(5, 0), 2.0 / 32);
  CHECK_EQ(bs::mcnemar_p(0, 6), 2.0 / 64);
  CHECK_EQ(bs::mcnemar_p(3, 1), 0.625);  // 2 * (1 + 4) / 16
  CHECK_EQ(bs::mcnemar_p(10, 10), 1.0);
  CHECK_EQ(bs::mcnemar_p(1000, 1000), 1.0);
  CHECK(bs::mcnemar_p(1300, 1000) < 1e-9);
  CHECK(bs::mcnemar_p(1300, 1000) > 0.0);
  // 2 * (1 + 20 + 190) / 2^20 exactly.
  CHECK_EQ(bs::mcnemar_p(18, 2), 2.0 * 211 / 1048576.0);
}

static void test_acoustic_search() {
  CHECK_EQ(bs::acoustic_search("alsa").prior_ms, 220.0);
  CHECK_EQ(bs::acoustic_search("ffplay").prior_ms, 270.0);
  CHECK(bs::acoustic_search("alsa").lo_ms == 100.0 && bs::acoustic_search("alsa").hi_ms == 700.0);
  CHECK_THROWS_EXACT(bs::acoustic_search("pulse"),
                     "unknown audio player 'pulse': expected one of ['alsa', 'ffplay']");
  CHECK(bs::SIMULATED.lo_ms == -50.0 && bs::SIMULATED.hi_ms == 300.0 && bs::SIMULATED.prior_ms == 0.0);
}

static void test_lag_search_finds_the_planted_lag() {
  std::vector<double> kicks, snares;
  groove(kicks, snares);
  auto ref = merged(kicks, snares);
  // Simulated: 100 ms, no alias in -50..300.
  auto d = at(ref, 0.100, 0.004);
  auto e = bs::estimate_lag(d, ref, 32.0, bs::SIMULATED, 0.05);
  CHECK_EQ(e.source, std::string(bs::ESTIMATED));
  CHECK(!e.ambiguous && !e.note);
  CHECK_NEAR(e.lag_ms, 100.0, 2.0);
  CHECK_EQ(e.matches, static_cast<long long>(ref.size()));
  // The box: 300 ms (over half the label spacing) in the ffplay window.
  auto d3 = at(ref, 0.300, 0.004);
  auto e3 = bs::estimate_lag(d3, ref, 32.0, bs::ACOUSTIC_FFPLAY, 0.05);
  CHECK(e3.source == bs::ESTIMATED && !e3.ambiguous);
  CHECK_NEAR(e3.lag_ms, 300.0, 2.0);
  CHECK(e3.runner_up_matches && *e3.runner_up_matches < e3.matches);
  // The lag is removed from the detections: a perfect detector (one detection per drum hit)
  // scores perfectly.
  bs::DrumLabels l;
  l.kicks = kicks;
  l.snares = snares;
  auto s = bs::score_drums(at(bs::drum_hits(kicks, snares), 0.100, 0.004), l, 32.0);
  CHECK_EQ(s.kick_r50, 1.0);
  CHECK_EQ(s.snare_r50, 1.0);
  CHECK_EQ(s.on_drum, 1.0);
  CHECK_EQ(s.drum_f, 1.0);
  CHECK(s.lag_estimated);
  CHECK_NEAR(*s.lag_ms, 100.0, 2.0);
}

static void test_periodic_ties_go_to_the_prior() {
  // Kicks every 0.25 s: true lag 400 ms, aliases at 150 and 650 match one label fewer.
  std::vector<double> kicks;
  for (int i = 0; i < 120; ++i) kicks.push_back(1.0 + 0.25 * i);
  auto d = at(kicks, 0.400, 0.004);
  for (double prior : {150.0, 400.0, 650.0}) {
    auto e = bs::estimate_lag(d, kicks, 32.0, {100.0, 700.0, prior}, 0.05);
    CHECK(e.ambiguous);
    CHECK_NEAR(e.lag_ms, prior, 20.0);
    CHECK(e.runner_up_ms && std::fabs(*e.runner_up_ms - e.lag_ms) >= 200);
    CHECK(e.note && e.note->find("McNemar p >= 0.05") != std::string::npos);
  }
}

static void test_fallback_when_too_few_detections() {
  std::vector<double> kicks, snares;
  groove(kicks, snares);
  auto ref = merged(kicks, snares);
  auto e = bs::estimate_lag({{5.0, 1.0}}, ref, 32.0, bs::ACOUSTIC_FFPLAY, 0.05, std::nullopt, 123.0);
  CHECK_EQ(e.source, std::string(bs::FALLBACK));
  CHECK_EQ(e.lag_ms, 123.0);
  CHECK_EQ(e.matches, 0);
  CHECK(e.note && *e.note == "fewer than 3 detections match a label at any lag in 100..700 ms; "
                             "scored at the fallback 123 ms");
  // Two matches are not enough either.
  auto two = bs::estimate_lag(at({kicks[0], kicks[1]}, 0.0), ref, 32.0, bs::SIMULATED, 0.05);
  CHECK_EQ(two.source, std::string(bs::FALLBACK));
}

static void test_measured_lag_is_used_and_cross_checked() {
  std::vector<double> kicks, snares;
  groove(kicks, snares);
  auto ref = merged(kicks, snares);
  auto d = at(ref, 0.100, 0.004);
  auto e = bs::estimate_lag(d, ref, 32.0, bs::SIMULATED, 0.05, 100.0);
  CHECK_EQ(e.source, std::string(bs::MEASURED));
  CHECK_EQ(e.lag_ms, 100.0);
  CHECK(!e.note && e.check_ms);
  CHECK_NEAR(*e.check_ms, 100.0, 2.0);
  CHECK(e.search.lo_ms == 0.0 && e.search.hi_ms == 200.0 && e.search.prior_ms == 100.0);
  auto bad = bs::estimate_lag(d, ref, 32.0, bs::SIMULATED, 0.05, 30.0);
  CHECK_EQ(bad.lag_ms, 30.0);
  CHECK(bad.note && *bad.note == "the music's lag (100 ms) disagrees with the measured one");
  auto none = bs::estimate_lag({}, ref, 32.0, bs::SIMULATED, 0.05, 30.0);
  CHECK(none.note && *none.note == "the music gave no lag near the measured one to check it against");
  CHECK(!none.check_ms && none.matches == 0);
  CHECK(!none.check_width_ms && !none.check_ambiguous && !none.check_runner_up_ms);
  // Estimated and fallback lags have no check, so nothing about its pin.
  auto est = bs::estimate_lag(d, ref, 32.0, bs::SIMULATED, 0.05);
  CHECK(!est.check_width_ms && !est.check_ambiguous && !est.check_runner_up_ms);
}

// How tightly the music pins the measured lag's check (lag.h's header: the bootstrap width).
static void test_check_width_pinned_vs_plateau() {
  std::vector<double> kicks, snares;
  groove(kicks, snares, 32);
  auto ref = merged(kicks, snares);
  // Pinned: one detection per label, 100 ms late, within +-4 ms. Every resample's check is ~100.
  auto pinned = bs::estimate_lag(at(ref, 0.100, 0.004), ref, 62.0, bs::SIMULATED, 0.05, 100.0);
  CHECK(pinned.check_ms && pinned.check_width_ms);
  CHECK_NEAR(*pinned.check_ms, 100.0, 2.0);
  CHECK(*pinned.check_width_ms <= 5.0);
  CHECK(pinned.check_ambiguous && !*pinned.check_ambiguous);
  // A plateau: the detections spread evenly over the match tolerance (-40, -20, 0, +20, +40 ms
  // around 100 ms, in turn), so every lag in the plateau matches as well and the refinement's
  // histogram has five equal modes. Each resample tips it to one of them.
  std::vector<bs::Detection> spread;
  for (std::size_t i = 0; i < ref.size(); ++i)
    spread.emplace_back(ref[i] + 0.100 + 0.020 * (static_cast<double>(i % 5) - 2.0), 1.0);
  auto flat = bs::estimate_lag(spread, ref, 62.0, bs::SIMULATED, 0.05, 100.0);
  CHECK(flat.check_ms && flat.check_width_ms);
  CHECK(*flat.check_width_ms >= 60.0);
  CHECK(flat.check_ambiguous && !*flat.check_ambiguous);  // one wide peak: no runner-up to tie
  // The same run every time: the bootstrap's seed is fixed.
  auto again = bs::estimate_lag(spread, ref, 62.0, bs::SIMULATED, 0.05, 100.0);
  CHECK(again.check_width_ms && *again.check_width_ms == *flat.check_width_ms);
  // Three detections on labels: a check, but most resamples repeat one and fall under
  // MIN_MATCHES, so the interval is unbounded (null), never the few resamples that had a check.
  auto three = bs::estimate_lag(at({ref[3], ref[20], ref[40]}, 0.100), ref, 62.0, bs::SIMULATED,
                                0.05, 100.0);
  CHECK(three.check_ms && !three.check_width_ms);
  // The keys: after lagCheckMs, in CPP_ONLY_LAG_KEYS' order.
  Value d = pinned.as_dict();
  const auto& keys = d.keys();
  auto at_key = std::find(keys.begin(), keys.end(), std::string("lagCheckMs"));
  CHECK(at_key != keys.end() && keys.end() - at_key >= 4);
  if (at_key != keys.end() && keys.end() - at_key >= 4)
    for (std::size_t i = 0; i < 3; ++i)
      CHECK_EQ(*(at_key + 1 + i), std::string(bs::CPP_ONLY_LAG_KEYS[i]));
  CHECK(d.at("lagCheckWidthMs").is_number() && d.at("lagCheckAmbiguous").is_bool() &&
        !d.at("lagCheckAmbiguous").is_true() && d.at("lagCheckRunnerUpMs").is_null());
  CHECK(three.as_dict().at("lagCheckWidthMs").is_null());
}

// The check's own ambiguity: labels every 100 ms, so in the +-100 ms check window the lags 100 ms
// either side of the measured one match as well (a tolerance of 20 ms keeps the peaks apart).
static void test_check_ambiguity_is_carried_through() {
  std::vector<double> ref;
  for (int i = 0; i < 200; ++i) ref.push_back(1.0 + 0.1 * i);
  auto e = bs::estimate_lag(at(ref, 0.100, 0.002), ref, 22.0, bs::SIMULATED, 0.02, 100.0);
  CHECK(e.check_ms && e.check_ambiguous && *e.check_ambiguous);
  CHECK_NEAR(*e.check_ms, 100.0, 3.0);  // the tie goes to the measured lag (the check's prior)
  // A tied peak's plateau centre: 190 (its plateau 180..200 ends at the window's edge) or 10.
  CHECK(e.check_runner_up_ms && std::fabs(std::fabs(*e.check_runner_up_ms - 100.0) - 90.0) <= 10.0);
  // The bootstrap can't see this (every resample's tie goes to the prior the same way): the rule
  // reads the ambiguity besides the width.
  CHECK(e.check_width_ms && *e.check_width_ms <= 5.0);
  CHECK(!e.ambiguous && !e.runner_up_ms);  // the measured lag itself is not in question
  Value d = e.as_dict();
  CHECK(d.at("lagCheckAmbiguous").is_true());
  CHECK_EQ(d.at("lagCheckRunnerUpMs").as_number(), *e.check_runner_up_ms);
}

// ---- drum_scoring.h: score_drums --------------------------------------------------------------

static void test_no_detections_score_zero_not_missing() {
  bs::DrumLabels l;
  l.kicks = {1.0, 2.0};
  l.snares = {1.5};
  auto s = bs::score_drums({}, l, 10.0, std::nullopt, 50.0);
  CHECK(s.on_drum == 0.0 && s.drum_f == 0.0 && s.kick_r50 == 0.0 && s.snare_r50 == 0.0);
  CHECK(is_nan(s.lone_hat));
  CHECK(!s.lag_estimated);
  CHECK_EQ(*s.lag_ms, 50.0);
  // The whole as_dict, key order and text as json.dumps writes it.
  CHECK_EQ(s.to_json(),
           std::string(
               "{\"kickR50\": 0.0, \"kickR30\": 0.0, \"snareR50\": 0.0, \"onDrum\": 0.0, \"drumF\": 0.0, "
               "\"loneHat\": null, \"detPerSec\": 0.0, \"lagMs\": 50.0, \"kicks\": 2, \"snares\": 1, "
               "\"detections\": 0, \"lagEstimated\": false, \"provisional\": [\"snare_r50\"], "
               "\"lagSource\": \"fallback\", \"lagWindowMs\": [-50.0, 300.0], \"lagPriorMs\": 0.0, "
               "\"lagMatches\": 0, \"lagRunnerUpMs\": null, \"lagRunnerUpMatches\": null, "
               "\"lagAmbiguous\": false, \"lagCheckMs\": null, \"lagCheckWidthMs\": null, "
               "\"lagCheckAmbiguous\": null, \"lagCheckRunnerUpMs\": null, "
               "\"lagNote\": \"fewer than 3 detections match a label at any lag in -50..300 ms; "
               "scored at the fallback 50 ms\"}"));
}

static void test_empty_labels_are_nan() {
  auto s = bs::score_drums({{1.0, 1.0}, {2.0, 1.0}}, bs::DrumLabels{}, 10.0);
  CHECK(is_nan(s.kick_r50) && is_nan(s.kick_r30) && is_nan(s.snare_r50) && is_nan(s.lone_hat));
  CHECK_EQ(s.drum_f, 0.0);   // r is NaN: p + r > 0 is false, as in the Python
  CHECK_EQ(s.on_drum, 0.0);  // no drums: every detection is off-drum
  CHECK_EQ(s.det_per_s, 0.2);
  Value d = s.as_dict();
  CHECK(d.at("kickR50").is_null() && d.at("loneHat").is_null());
  CHECK(!d.contains("minorHits"));
  // A zero-length run: det_per_s is NaN (null).
  CHECK(is_nan(bs::score_drums({}, bs::DrumLabels{}, 0.0).det_per_s));
}

static void test_kick_and_snare_in_unison_are_one_hit() {
  bs::DrumLabels l;
  for (int i = 0; i < 8; ++i) {
    l.kicks.push_back(1.0 + i);
    l.snares.push_back(1.0 + i);
  }
  auto s = bs::score_drums(at(l.kicks, 0.0), l, 10.0);
  CHECK_EQ(s.kick_r50, 1.0);
  CHECK_EQ(s.snare_r50, 1.0);
  CHECK_EQ(s.drum_f, 1.0);
  CHECK_EQ(s.on_drum, 1.0);
}

static void test_partial_detector_and_rounding() {
  bs::DrumLabels l;
  l.kicks = {1.0, 2.0, 3.0};
  l.snares = {1.5, 2.5};
  l.hats = {1.25, 2.25, 2.75};
  // Kicks 1 and 2 (one 40 ms late: in at 50, out at 30), snare 1.5, a hat at 2.25, a stray at 4.0.
  std::vector<bs::Detection> d{{1.0, 1}, {2.04, 1}, {1.5, 1}, {2.25, 1}, {4.0, 1}};
  auto s = bs::score_drums(d, l, 10.0, 0.0);
  CHECK_NEAR(s.kick_r50, 2.0 / 3.0, 1e-15);
  CHECK_NEAR(s.kick_r30, 1.0 / 3.0, 1e-15);
  CHECK_EQ(s.snare_r50, 0.5);
  CHECK_EQ(s.on_drum, 0.6);
  CHECK_NEAR(s.drum_f, 2 * 0.6 * 0.6 / 1.2, 1e-15);  // p = 3/5, r = 3/5
  CHECK_NEAR(s.lone_hat, 1.0 / 3.0, 1e-15);
  CHECK_EQ(s.det_per_s, 0.5);
  Value dd = s.as_dict();
  CHECK_EQ(dd.at("kickR50").as_number(), 0.6667);
  CHECK_EQ(dd.at("kickR30").as_number(), 0.3333);
  CHECK_EQ(dd.at("lagSource").as_string(), std::string("measured"));
  CHECK_EQ(dd.at("detections").as_number(), 5.0);
}

static void test_minor_hits_are_dont_care() {
  bs::DrumLabels l;
  l.kicks = {1.0, 2.0, 3.0, 4.0, 5.0};
  l.minor_snares = {1.5, 2.5};
  l.hats = {2.5, 3.5};
  // Every kick, and both minor snares.
  std::vector<bs::Detection> d{{1.0, 1}, {1.5, 1}, {2.0, 1}, {2.5, 1}, {3.0, 1}, {4.0, 1}, {5.0, 1}};
  auto s = bs::score_drums(d, l, 10.0);
  CHECK_EQ(*s.lag_ms, 0.0);
  CHECK_EQ(s.drum_f, 1.0);   // the detections on minor hits are neither TP nor FP
  CHECK_EQ(s.on_drum, 1.0);  // nor in on_drum's denominator
  CHECK_EQ(s.n_minor, 2);
  CHECK_EQ(s.n_on_minor, 2);
  CHECK_EQ(s.minor_r50, 1.0);
  CHECK_EQ(s.lone_hat, 0.0);  // the hat at 2.5 is on a minor hit: not lone; 3.5 is, and unfired
  Value dd = s.as_dict();
  CHECK(dd.contains("minorHits") && dd.at("minorHits").as_number() == 2.0);
  CHECK(dd.at("onMinor").as_number() == 2.0 && dd.at("minorR50").as_number() == 1.0);
  CHECK_EQ(dd.keys().back(), std::string("minorR50"));
  // A detection off every label and every minor hit is still a false positive.
  d.emplace_back(6.5, 1);
  auto s2 = bs::score_drums(d, l, 10.0);
  CHECK_NEAR(s2.on_drum, 5.0 / 6.0, 1e-15);
  CHECK_NEAR(s2.drum_f, 2 * (5.0 / 6.0) / (5.0 / 6.0 + 1.0), 1e-15);
}

static void test_drum_pick_truth() {
  // matched_ests: the detection each matched label took, beside matched_refs.
  std::vector<std::size_t> refs, ests;
  CHECK_EQ(bs::detail::match_sorted({0.5, 1.0, 1.9, 3.0}, {1.0, 2.0, 4.0}, 0.125, &refs, &ests), 2);
  CHECK(refs == (std::vector<std::size_t>{0, 1}) && ests == (std::vector<std::size_t>{1, 2}));

  // Given out of time order, at a 250 ms lag: the statuses come back in the given order (not time order).
  bs::DrumLabels l;
  l.kicks = {1.0, 2.0, 3.0};
  l.snares = {2.0, 4.0};  // the snare at 2.0 is in unison with the kick: one hit
  l.minor_snares = {5.0};
  const std::vector<bs::Detection> d{{1.25, 1}, {4.25, 1}, {5.25, 1}, {6.25, 1}, {2.25, 1}, {2.26, 1}};
  const auto s = bs::score_drums(d, l, 10.0, 250.0);
  const auto t = bs::drum_pick_truth(d, l, *s.lag_ms);
  const std::vector<bs::PickTruth> want{bs::PICK_DRUM,  bs::PICK_DRUM, bs::PICK_MINOR,
                                        bs::PICK_FALSE, bs::PICK_DRUM, bs::PICK_FALSE};
  CHECK(t == want);
  // Its DRUM count is drum F's true positives: 3 of 5 counted detections (one on the minor hit).
  long long tp = 0, minor = 0;
  for (auto x : t) tp += x == bs::PICK_DRUM, minor += x == bs::PICK_MINOR;
  CHECK_EQ(tp, 3);
  CHECK_EQ(minor, s.n_on_minor);
  const double p = 3.0 / 5.0, r = 3.0 / 4.0;
  CHECK_NEAR(s.drum_f, 2 * p * r / (p + r), 1e-15);
  // The lag is the caller's: at 0 ms nothing is within 50 ms of a hit.
  for (auto x : bs::drum_pick_truth(d, l, 0.0)) CHECK(x == bs::PICK_FALSE);
  CHECK(bs::drum_pick_truth({}, l, 0.0).empty());

  // Across many detection sets, the DRUM count equals drum F's true positives (drum F recomputed
  // from the statuses is score_drums' own, bit for bit).
  std::vector<double> kicks, snares;
  groove(kicks, snares, 8);
  bs::DrumLabels g;
  g.kicks = kicks;
  g.snares = snares;
  const auto hits = bs::drum_hits(kicks, snares);
  for (int k = 0; k < 40; ++k) {
    std::vector<bs::Detection> det;
    for (std::size_t i = 0; i < hits.size(); ++i)
      if ((i * 7 + k) % 5) det.emplace_back(hits[i] + 0.2 + jitter(static_cast<int>(i) + k, 0.06), 1.0);
    for (int i = 0; i < 10 + k; ++i) det.emplace_back(1.0 + i * 0.37 + k * 0.011, 1.0);
    const auto sc = bs::score_drums(det, g, 40.0, 200.0);
    const auto st = bs::drum_pick_truth(det, g, *sc.lag_ms);
    long long n = 0;
    for (auto x : st) n += x == bs::PICK_DRUM;
    const double pp = static_cast<double>(n) / static_cast<double>(det.size());
    const double rr = static_cast<double>(n) / static_cast<double>(hits.size());
    CHECK_EQ(n, bs::match_count([&] {
               std::vector<double> e;
               for (const auto& x : det) e.push_back(x.first - 0.2);
               std::sort(e.begin(), e.end());
               return e;
             }(), hits, bs::DRUM_TOL_SEC));
    CHECK_EQ(sc.drum_f, (pp + rr) > 0 ? 2 * pp * rr / (pp + rr) : 0.0);
  }
}

static void test_ambiguous_runs_are_scored_and_flagged() {
  std::vector<double> kicks;
  for (int i = 0; i < 60; ++i) kicks.push_back(1.0 + 0.5 * i);
  bs::DrumLabels l;
  l.kicks = kicks;
  auto s = bs::score_drums(at(kicks, 0.250, 0.005), l, 32.0, std::nullopt, 0.0, {100.0, 900.0, 270.0});
  Value dd = s.as_dict();
  CHECK(dd.at("lagAmbiguous").is_true());
  CHECK_NEAR(dd.at("lagMs").as_number(), 250.0, 10.0);
  CHECK_EQ(dd.at("lagPriorMs").as_number(), 270.0);
  CHECK(!dd.at("lagRunnerUpMs").is_null());
  CHECK_EQ(s.kick_r50, 1.0);
}

// ---- labels.h: loading ----------------------------------------------------------------------


static const char* kMp3 = "not really an mp3";

static std::string human_json(const std::string& track, const std::string& sha, bool complete,
                              const std::string& onsets) {
  return "{\"schema\": 1, \"track\": \"" + track + "\", \"audio_sha256\": \"" + sha +
         "\", \"complete\": " + (complete ? "true" : "false") + ", \"onsets\": " + onsets + "}";
}

static void test_label_precedence_and_kinds() {
  TempCorpus c;
  const std::string sha = bs::sha256_hex(kMp3);
  c.write("t.mp3", kMp3);
  c.write("t.onsets_consensus.json",
          "{\"onsets\": [{\"time\": 1.0, \"strength\": 1.0, \"systems\": 5},"
          " {\"time\": 2.0, \"strength\": 0.4, \"systems\": 1},"
          " {\"time\": 3.0, \"strength\": 0.6, \"systems\": 2}]}");
  // Legacy only.
  c.write("kick_weighted/t.kick_weighted.json",
          "{\"onsets\": [{\"time\": 1.05, \"type\": \"kick\"}, {\"time\": 2.0, \"type\": \"snare\"},"
          " {\"time\": 3.07, \"type\": \"hihat\"}, {\"time\": 4.0, \"type\": \"kick\"},"
          " {\"time\": 0.95, \"type\": \"snare\"}]}");
  CHECK_EQ(bs::drum_label_path(c.dir, "t"), c.dir / "kick_weighted" / "t.kick_weighted.json");
  auto legacy = bs::load_drum_labels(bs::drum_label_path(c.dir, "t"), c.dir / "t.onsets_consensus.json");
  // Kept: within 70 ms of a consensus onset backed by >= 2 systems (1.0, 3.0); 2.0 has 1 system.
  CHECK(legacy.kicks.size() == 1 && legacy.kicks[0] == 1.05);
  CHECK(legacy.snares.size() == 1 && legacy.snares[0] == 0.95);
  CHECK(legacy.hats.size() == 1 && legacy.hats[0] == 3.07);
  CHECK_EQ(legacy.dropped, 2);
  CHECK_EQ(legacy.source, (c.dir / "kick_weighted" / "t.kick_weighted.json").string());

  // ADTOF beats legacy, used as is (no cleaning).
  c.write("drums_adtof/t.kick_weighted.json",
          "{\"onsets\": [{\"time\": 9.0, \"type\": \"kick\"}, {\"time\": 1.0, \"type\": \"kick\"},"
          " {\"time\": 2.0, \"type\": \"snare\"}, {\"time\": 2.5, \"type\": \"hihat\"},"
          " {\"time\": 0.5, \"type\": \"hihat\"}, {\"time\": 7.0, \"type\": \"tom\"}]}");
  CHECK_EQ(bs::drum_label_path(c.dir, "t"), c.dir / "drums_adtof" / "t.kick_weighted.json");
  auto adtof = bs::load_drum_labels(bs::drum_label_path(c.dir, "t"), c.dir / "t.onsets_consensus.json");
  CHECK(adtof.kicks.size() == 2 && adtof.kicks[0] == 1.0 && adtof.kicks[1] == 9.0);
  CHECK(adtof.snares.size() == 1 && adtof.hats.size() == 2 && adtof.hats[0] == 0.5);
  CHECK_EQ(adtof.dropped, 0);

  // An incomplete human file is skipped by the precedence, a complete one wins.
  const std::string onsets =
      "[{\"time\": 3.0, \"type\": \"kick\"}, {\"time\": 1.0, \"type\": \"kick\"},"
      " {\"time\": 2.0, \"type\": \"snare\"}, {\"time\": 2.5, \"type\": \"snare\", \"minor\": true},"
      " {\"time\": 0.5, \"type\": \"kick\", \"minor\": true}, {\"time\": 4.0, \"type\": \"snare\", \"minor\": false},"
      " {\"time\": 5.0, \"type\": \"snare\", \"minor\": 1}]";
  c.write("drums_human/t.drums.json", human_json("t", sha, false, onsets));
  CHECK_EQ(bs::drum_label_path(c.dir, "t"), c.dir / "drums_adtof" / "t.kick_weighted.json");
  c.write("drums_human/t.drums.json", human_json("t", sha, true, onsets));
  const fs::path hp = c.dir / "drums_human" / "t.drums.json";
  CHECK_EQ(bs::drum_label_path(c.dir, "t"), hp);
  auto human = bs::load_drum_labels(hp, c.dir / "t.onsets_consensus.json");
  CHECK(human.kicks.size() == 2 && human.kicks[0] == 1.0 && human.kicks[1] == 3.0);
  // "minor": false and "minor": 1 aren't minor (only the JSON true is).
  CHECK(human.snares.size() == 3 && human.snares[0] == 2.0 && human.snares[1] == 4.0);
  CHECK(human.minor_snares.size() == 1 && human.minor_snares[0] == 2.5);
  CHECK(human.minor_kicks.size() == 1 && human.minor_kicks[0] == 0.5);
  // Hats from the ADTOF file.
  CHECK(human.hats.size() == 2 && human.hats[0] == 0.5 && human.hats[1] == 2.5);
  CHECK_EQ(human.source, hp.string());
}

static void test_label_refusals() {
  TempCorpus c;
  const std::string sha = bs::sha256_hex(kMp3);
  const std::string ok_onsets = "[{\"time\": 1.0, \"type\": \"kick\"}]";
  const fs::path hp = c.dir / "drums_human" / "t.drums.json";
  const fs::path cons = c.dir / "t.onsets_consensus.json";
  c.write("t.mp3", kMp3);
  c.write("drums_adtof/t.kick_weighted.json", "{\"onsets\": []}");
  const std::string w = hp.string();

  c.write("drums_human/t.drums.json", human_json("t", sha, false, ok_onsets));
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons), w + ": human drum labels are not marked complete");
  c.write("drums_human/t.drums.json", "{\"complete\": 1, \"track\": \"t\"}");  // 1 is not true
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons), w + ": human drum labels are not marked complete");

  c.write("drums_human/t.drums.json", human_json("other", sha, true, ok_onsets));
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons), w + ": track is 'other', not 't'");
  c.write("drums_human/t.drums.json", "{\"complete\": true, \"onsets\": []}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons), w + ": track is None, not 't'");

  c.write("drums_human/t.drums.json", human_json("t", std::string(64, '0'), true, ok_onsets));
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons),
                     w + ": audio_sha256 doesn't match " + (c.dir / "t.mp3").string() +
                         ": the labels are for other audio");
  c.write("t.mp3", "other audio");
  c.write("drums_human/t.drums.json", human_json("t", sha, true, ok_onsets));
  CHECK_THROWS(bs::load_drum_labels(hp, cons), "the labels are for other audio");
  c.write("t.mp3", kMp3);
  CHECK_EQ(bs::load_drum_labels(hp, cons).kicks.size(), 1u);

  fs::remove(c.dir / "t.mp3");
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons),
                     w + ": no audio " + (c.dir / "t.mp3").string() +
                         " to check its audio_sha256 against");
  c.write("t.mp3", kMp3);

  c.write("drums_human/t.drums.json",
          "{\"complete\": true, \"track\": \"t\", \"audio_sha256\": \"" + sha + "\"}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons), w + ": human drum labels have no 'onsets'");

  // A human file's hats need the ADTOF file.
  c.write("drums_human/t.drums.json", human_json("t", sha, true, ok_onsets));
  fs::remove(c.dir / "drums_adtof" / "t.kick_weighted.json");
  CHECK_THROWS_EXACT(bs::load_drum_labels(hp, cons),
                     "[Errno 2] No such file or directory: '" +
                         (c.dir / "drums_adtof" / "t.kick_weighted.json").string() + "'");

  // ADTOF: skipped, no onsets.
  const fs::path ap = c.dir / "drums_adtof" / "t.kick_weighted.json";
  c.write("drums_adtof/t.kick_weighted.json", "{\"skipped\": \"demucs failed\", \"onsets\": []}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(ap, cons),
                     ap.string() + ": drum labels marked skipped (separation failed upstream)");
  c.write("drums_adtof/t.kick_weighted.json", "{\"skipped\": false}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(ap, cons), ap.string() + ": ADTOF drum labels have no 'onsets'");

  // Legacy: skipped, and no consensus support.
  const fs::path lp = c.dir / "kick_weighted" / "t.kick_weighted.json";
  c.write("kick_weighted/t.kick_weighted.json", "{\"skipped\": true}");
  CHECK_THROWS(bs::load_drum_labels(lp, cons), "drum labels marked skipped");
  c.write("kick_weighted/t.kick_weighted.json", "{\"onsets\": [{\"time\": 1.0, \"type\": \"kick\"}]}");
  c.write("t.onsets_consensus.json", "{\"onsets\": [{\"time\": 1.0, \"strength\": 1.0, \"systems\": 1},"
                                     " {\"time\": 2.0, \"strength\": 1.0}]}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(lp, cons), "no consensus onsets backed by >= 2 systems");
  c.write("t.onsets_consensus.json", "{\"count\": 0}");
  CHECK_THROWS_EXACT(bs::load_drum_labels(lp, cons), "no consensus onsets backed by >= 2 systems");
  CHECK_THROWS(bs::load_consensus_onsets(cons), "onset labels have no 'onsets'");
  // A missing legacy file (the precedence's last resort) and a malformed one throw.
  fs::remove(lp);
  CHECK_THROWS(bs::load_drum_labels(lp, cons), "No such file or directory");
  c.write("kick_weighted/t.kick_weighted.json", "{\"onsets\": [}");
  CHECK_THROWS(bs::load_drum_labels(lp, cons), "JSON:");
}

static void test_consensus_onsets_feed_the_onset_scorer() {
  TempCorpus c;
  c.write("t.onsets_consensus.json",
          "{\"onsets\": [{\"time\": 1.0, \"strength\": 1.0, \"systems\": 5},"
          " {\"time\": 1.05, \"strength\": 0.8, \"systems\": 4}, {\"time\": 2.0, \"strength\": 0.4},"
          " {\"time\": 3.0, \"strength\": 0.6}, {\"time\": 4.0, \"strength\": 1.0}]}");
  auto hits = bs::load_consensus_onsets(c.dir / "t.onsets_consensus.json");
  CHECK_EQ(hits.size(), 5u);
  CHECK(hits.size() == 5 && hits[2].strength == 0.4 && hits[2].expect_trigger);
  auto ref = bs::dedup_strong_onsets(hits);
  CHECK(ref.size() == 3 && ref[0] == 1.0 && ref[1] == 3.0 && ref[2] == 4.0);
}

// ---- run_scoring.h --------------------------------------------------------------------------

// This file's directory (cpp/tests/), as compiled: check.sh passes an absolute path.
static const fs::path kTests = fs::absolute(fs::path(__FILE__)).parent_path();
static const fs::path kGolden = kTests / "golden" / "run";

// tests/golden/run/: a one-track corpus (t: onsets every 0.5 s with weak and near-duplicate ones,
// ADTOF drums, a tempo, a repetition map), two runs' requests built by hand (a measured lag; a
// searched one whose latency estimate is implausible), and the answers the Python reference gave
// for them (blinky_scoring's score_device_run + format_score_summary, blinky_time's tempo.py and
// repetition.py), as text: every key, its order and every digit. The C++-only lag keys aside.
static void test_run_matches_the_python_reference() {
  Value reqs = bs::json::parse_file(kGolden / "requests.json");
  std::ifstream f(kGolden / "expected.json");
  std::vector<std::string> expected;
  for (std::string line; std::getline(f, line);)
    if (!line.empty()) expected.push_back(line);
  CHECK_EQ(reqs.size(), expected.size());
  for (std::size_t i = 0; i < reqs.size() && i < expected.size(); ++i) {
    bs::RunRequest r = bs::parse_run_request(
        reqs.as_array()[i], bs::acoustic_search(reqs.as_array()[i].at("lag_search").as_string()));
    r.context.corpus = kGolden;
    Value out = bs::score_run(r.capture, r.context);
    Value drums = Value::object();
    const Value& d = out.at("drums");
    for (std::size_t k = 0; k < d.keys().size(); ++k) {
      bool cpp_only = false;
      for (const char* c : bs::CPP_ONLY_LAG_KEYS) cpp_only = cpp_only || d.keys()[k] == c;
      if (!cpp_only) drums.set(d.keys()[k], d.values()[k]);
    }
    out.set("drums", drums);
    CHECK_EQ(bs::json::dump(out), expected[i]);
  }
}

static void test_run_request_refusals() {
  Value ok = bs::json::parse_file(kGolden / "requests.json").as_array()[0];
  auto with = [&](const char* key, const std::string& json) {
    Value r = ok;
    r.set(key, bs::json::parse(json));
    return r;
  };
  CHECK_THROWS(bs::parse_run_request(with("extra", "1"), bs::SIMULATED), "unknown key 'extra'");
  CHECK_THROWS(bs::parse_run_request(with("transients", "[[1]]"), bs::SIMULATED),
               "each transient must be [ts_ms, strength]");
  CHECK_THROWS(bs::parse_run_request(with("music_states", "[[1, 1, 0.5, null, null, null, null]]"),
                                     bs::SIMULATED),
               "a bool");
  CHECK_THROWS(bs::parse_run_request(with("signal_frames", "[[1, 0.5, 0.1]]"), bs::SIMULATED),
               "one value per signal_names");
  CHECK_THROWS(bs::parse_run_request(with("seek_s", "\"2\""), bs::SIMULATED), "'seek_s' must be a number");
  // A track without onset labels is refused, never scored as empty.
  bs::RunRequest r = bs::parse_run_request(with("stem", "\"nope\""), bs::SIMULATED);
  r.context.corpus = kGolden;
  CHECK_THROWS(bs::score_run(r.capture, r.context), "no onset labels for track 'nope'");
}

// Python's sum() of floats is compensated (CPython 3.12 on): the run scorer's means match it.
static void test_py_sum_is_pythons() {
  CHECK_EQ(bs::detail::py_sum({1e16, 1.0, -1e16}), 1.0);  // a plain loop: 0.0
  CHECK_EQ(bs::detail::py_sum({0.1, 0.2, 0.3}), 0.6);      // a plain loop: 0.6000000000000001
  CHECK_EQ(bs::detail::py_sum({}), 0.0);
  CHECK_EQ(bs::detail::mean_of({0.1, 0.2, 0.3, 0.4}), 0.25);
}

static void test_onset_labels_and_the_human_overlay() {
  TempCorpus c;
  c.write("t.onsets_consensus.json",
          "{\"onsets\": [{\"time\": 1.0, \"strength\": 0.9}, {\"time\": 2.0},"
          " {\"time\": 3.0, \"strength\": 0.5}, {\"time\": 4.0, \"strength\": 1.0}]}");
  const fs::path cons = c.dir / "t.onsets_consensus.json";
  const fs::path human = bs::human_edits_path(c.dir, "t");
  auto plain = bs::load_onset_labels(cons, human);  // no overlay: as they are, strength 1 by default
  CHECK(plain.size() == 4 && plain[1].time == 2.0 && plain[1].strength == 1.0);
  // Index 0 moved past index 1 and re-weighted, 2 removed, a created label at 0.5.
  c.write("t.onsets_human.json",
          "{\"source_count\": 4, \"edits\": {\"0\": {\"time\": 2.5, \"strength\": 0.3, \"edited\": true},"
          " \"2\": {\"removed\": true}, \"3\": {\"edited\": true}},"
          " \"created\": [{\"time\": 0.5, \"strength\": 0.7}]}");
  auto m = bs::load_onset_labels(cons, human);
  CHECK_EQ(m.size(), 4u);
  CHECK(m.size() == 4 && m[0].time == 0.5 && m[0].strength == 0.7 && m[1].time == 2.0 &&
        m[2].time == 2.5 && m[2].strength == 0.3 && m[3].time == 4.0);
  // The overlay's indices are stale once the auto list changed length: refused.
  c.write("t.onsets_human.json", "{\"source_count\": 5, \"edits\": {}}");
  CHECK_THROWS(bs::load_onset_labels(cons, human), "edits doc references 5 auto onsets");
  c.write("t.onsets_human.json", "{\"edits\": {}, \"created\": [{\"time\": 1.0}]}");
  CHECK_THROWS(bs::load_onset_labels(cons, human), "created[0] missing required field 'strength'");
  c.write("t.onsets_human.json", "{\"edits\": {}, \"created\": [{\"time\": -1.0, \"strength\": 1}]}");
  CHECK_THROWS(bs::load_onset_labels(cons, human), "created[0].time is negative");

  // The segment played: seek <= t < seek + segment, re-timed.
  std::vector<bs::OnsetLabel> on{{1.0, 1}, {2.0, 1}, {3.0, 1}, {4.0, 1}};
  auto seg = bs::segment_onsets(on, 2.0, 2.0);
  CHECK(seg.size() == 2 && seg[0].time == 0.0 && seg[1].time == 1.0);
  CHECK_THROWS(bs::segment_onsets(on, -1.0, 2.0), "negative seek");
}

// The PLP's autocorrelation is searched within +-10% of the firmware's period (at least one lag):
// a pulse that repeats every 10 stream samples (20 Hz) under a reported period of 34.375 frames
// (11 samples) still scores its exact repeat, 1.
static void test_plp_autocorr_searches_around_the_period() {
  bs::RunCapture cap;
  cap.duration_ms = 10000;
  for (int i = 0; i < 200; ++i)
    cap.music_states.push_back({i * 50.0, true, 0.5, (i % 10) / 10.0, 34.375, std::nullopt, std::nullopt});
  Value out = bs::score_device_run(cap, 0.0, {}, std::nullopt, 0.0, bs::SIMULATED);
  CHECK_EQ(out.at("plp").at("autoCorr").as_number(), 1.0);
  CHECK(out.at("drums").is_null());  // no drum labels: no drum score (absent, not zero)
}

static void test_tempo() {
  // Accuracy 2: half, double and triple time are as right as the tempo itself.
  CHECK_EQ(bs::octave_error(120.0, 60.0), 0.0);
  CHECK_EQ(bs::octave_error(40.0, 120.0), 0.0);
  CHECK_NEAR(bs::octave_error(126.0, 120.0), 0.05, 1e-12);
  std::vector<bs::RunMusicState> st;
  CHECK_EQ(bs::json::dump(bs::tempo_score(st, std::nullopt)),
           std::string("{\"bpm\": null, \"why\": \"no ground-truth tempo for this track\"}"));
  // The first half of the states with a period is the lock-in, left out: 30 states, 15 kept
  // (fewer than 20), then 50 (25 kept: 31.25 frames is 120 BPM, against a 60 BPM reference).
  for (int i = 0; i < 30; ++i) st.push_back({i * 50.0, true, 1.0, std::nullopt, 31.25, std::nullopt, std::nullopt});
  CHECK_EQ(bs::json::dump(bs::tempo_score(st, 60.0)),
           std::string("{\"bpm\": null, \"why\": \"15 frames with a period (< 20)\"}"));
  for (int i = 30; i < 50; ++i) st.push_back({i * 50.0, true, 1.0, std::nullopt, 31.25, std::nullopt, std::nullopt});
  st.push_back({2600.0, true, 1.0, std::nullopt, 0.0, std::nullopt, std::nullopt});  // no period
  CHECK_EQ(bs::json::dump(bs::tempo_score(st, 60.0)),
           std::string("{\"bpm\": 120.0, \"gtBpm\": 60.0, \"err\": 0.0, \"acc2\": true, \"frames\": 25}"));
}

// repS against blinky-firmware consistency.py's own results (tests/golden/repetition/, the corpus's
// Python test's goldens: scripts/repetition_golden.py), to its 1e-9.
static void test_consistency_matches_consistency_py() {
  const fs::path dir = kTests.parent_path().parent_path() / "tests" / "golden" / "repetition";
  int files = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() != ".json") continue;
    ++files;
    Value g = bs::json::parse_file(e.path());
    bs::Repetition rep{g.at("lag_s").as_number(), g.at("frame_s").as_number(),
                       static_cast<long long>(g.at("n_frames").as_number()), {}};
    for (const auto& r : g.at("regions").as_array())
      rep.regions.emplace_back(static_cast<long long>(r.as_array()[0].as_number()),
                               static_cast<long long>(r.as_array()[1].as_number()));
    for (const auto& c : g.at("cases").as_array()) {
      std::vector<double> t, st;
      for (const auto& x : c.at("times").as_array()) t.push_back(x.as_number());
      for (const auto& x : c.at("strengths").as_array()) st.push_back(x.as_number());
      bs::Consistency got = bs::consistency(t, st, rep, c.at("t_start").as_number(), c.at("t_end").as_number());
      const Value& want = c.at("result");
      CHECK_EQ(got.n, static_cast<long long>(want.at("n").as_number()));
      auto same = [&](const std::optional<double>& x, const char* k) {
        const Value& w = want.at(k);
        if (w.is_null()) CHECK(!x);
        else CHECK(x && std::fabs(*x - w.as_number()) <= 1e-9);
      };
      same(got.rep, "rep");
      same(got.rep_s, "rep_s");
      same(got.coverage, "coverage");
      CHECK_NEAR(got.lag_s, want.at("lag_s").as_number(), 1e-9);
    }
  }
  CHECK(files >= 2);
  // A 2 s loop played 12 times: the same hits every repeat score 1; strengths that alternate per
  // bar cost repS, not rep.
  bs::Repetition loop{2.0, 0.008, 3000, {{0, 2750}}};
  std::vector<double> times, ones, alt;
  const double bar[] = {0.0, 0.5, 0.75, 1.0, 1.5};
  for (int n = 0; n < 12; ++n)
    for (double h : bar) times.push_back(n * 2.0 + h);
  for (std::size_t k = 0; k < times.size(); ++k) {
    ones.push_back(1.0);
    alt.push_back((k / 5) % 2 ? 0.5 : 1.0);
  }
  bs::Consistency same = bs::consistency(times, ones, loop, 2.0, 24.0);
  CHECK(same.rep && same.rep_s && std::fabs(*same.rep - 1.0) < 1e-12 && std::fabs(*same.rep_s - 1.0) < 1e-12);
  bs::Consistency soft = bs::consistency(times, alt, loop, 2.0, 24.0);
  CHECK(soft.rep && soft.rep_s && std::fabs(*soft.rep - 1.0) < 1e-12 && *soft.rep_s < 0.7);
}

static void test_repetition_refusals_and_absence() {
  TempCorpus c;
  c.write("r.json", "{\"schema\": 2, \"lag_s\": 1, \"frame_s\": 0.05, \"n_frames\": 10, \"regions\": []}");
  CHECK_THROWS(bs::load_repetition(c.dir / "r.json"), "schema 2, expected 1");
  c.write("r.json", "{\"schema\": 1, \"lag_s\": 0, \"frame_s\": 0.05, \"n_frames\": 10, \"regions\": []}");
  CHECK_THROWS(bs::load_repetition(c.dir / "r.json"), "bad lag_s/frame_s/n_frames");
  c.write("r.json",
          "{\"schema\": 1, \"lag_s\": 1, \"frame_s\": 0.05, \"n_frames\": 10, \"regions\": [[4, 6], [5, 8]]}");
  CHECK_THROWS(bs::load_repetition(c.dir / "r.json"), "region [5, 8) out of order");
  std::vector<bs::RunTransient> tr;
  CHECK_EQ(bs::json::dump(bs::repetition_score(tr, 0, std::nullopt, 0, 1000, 10.0)),
           std::string("{\"repS\": null, \"why\": \"no repetition map for this track\"}"));
  bs::Repetition rep{1.0, 0.05, 100, {{0, 50}}};
  CHECK_EQ(bs::json::dump(bs::repetition_score(tr, 0, rep, 0, 1000, std::nullopt)),
           std::string("{\"repS\": null, \"why\": \"no lag for the run\"}"));
  // Too few detections in repeated audio: no rep or repS, the count and the coverage still (50 of
  // the 81 frames in [0, 5 - 1]).
  tr.push_back({100.0, 1.0});
  CHECK_EQ(bs::json::dump(bs::repetition_score(tr, 0, rep, 0, 5000, 0.0)),
           std::string("{\"repS\": null, \"rep\": null, \"coverage\": 0.6173, \"n\": 1, \"lagS\": 1.0,"
                       " \"why\": \"1 detections in repeated audio (too few to score)\"}"));
}

// ---- the corpus itself (optional) -----------------------------------------------------------

static void test_corpus(const fs::path& edm) {
  int files = 0, tracks = 0;
  for (const auto& e : fs::recursive_directory_iterator(edm)) {
    if (!e.is_regular_file() || e.path().extension() != ".json") continue;
    try {
      bs::json::parse_file(e.path());
      ++files;
    } catch (const std::exception& ex) {
      ++g_failures;
      std::cerr << "corpus JSON doesn't parse: " << ex.what() << "\n";
    }
  }
  for (const auto& e : fs::directory_iterator(edm)) {
    if (e.path().extension() != ".mp3") continue;
    const std::string stem = e.path().stem().string();
    try {
      auto l = bs::load_drum_labels(bs::drum_label_path(edm, stem),
                                    edm / (stem + ".onsets_consensus.json"));
      auto hits = bs::load_consensus_onsets(edm / (stem + ".onsets_consensus.json"));
      ++g_checks;
      if (l.kicks.empty() || l.snares.empty() || hits.empty()) {
        ++g_failures;
        std::cerr << stem << ": empty labels\n";
      }
      ++tracks;
    } catch (const std::exception& ex) {
      ++g_failures;
      std::cerr << stem << ": " << ex.what() << "\n";
    }
  }
  std::cout << "corpus: " << files << " JSON files parsed, " << tracks << " tracks' labels loaded\n";
  CHECK(files > 0 && tracks > 0);
}

int main(int argc, char** argv) {
  test_json_reads_what_python_reads();
  test_json_refuses_malformed_input();
  test_python_float_formatting();
  test_sha256_nist_vectors();
  test_estimate_audio_latency();
  test_match_events_f1();
  test_dedup_strong_onsets();
  test_match_count();
  test_match_dont_care();
  test_drum_hits();
  test_window();
  test_mcnemar();
  test_acoustic_search();
  test_lag_search_finds_the_planted_lag();
  test_periodic_ties_go_to_the_prior();
  test_fallback_when_too_few_detections();
  test_measured_lag_is_used_and_cross_checked();
  test_check_width_pinned_vs_plateau();
  test_check_ambiguity_is_carried_through();
  test_no_detections_score_zero_not_missing();
  test_empty_labels_are_nan();
  test_kick_and_snare_in_unison_are_one_hit();
  test_partial_detector_and_rounding();
  test_minor_hits_are_dont_care();
  test_drum_pick_truth();
  test_ambiguous_runs_are_scored_and_flagged();
  test_label_precedence_and_kinds();
  test_label_refusals();
  test_consensus_onsets_feed_the_onset_scorer();
  test_run_matches_the_python_reference();
  test_run_request_refusals();
  test_py_sum_is_pythons();
  test_onset_labels_and_the_human_overlay();
  test_plp_autocorr_searches_around_the_period();
  test_tempo();
  test_consistency_matches_consistency_py();
  test_repetition_refusals_and_absence();
  if (argc > 1) test_corpus(argv[1]);
  std::printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
