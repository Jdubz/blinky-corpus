// blinky_pattern_lock: one run's pattern lock score against a complete review (blinky-firmware's
// chip_pattern_lock.score_run composition: pattern_lock_score.h's score_cycles).
//
// Reads one JSON request on stdin and writes the score's JSON and a newline on stdout:
//
//   {"corpus": "<dir with the tracks, e.g. corpus/edm>", "stem": "<track>",
//    "track_s": <the track's length s>,       the grid's duration (track_grid)
//    "cycles": [[start_s, period_s, [predicted t_s, ...]], ...],
//                                             the run's cycles in report order, on the labels'
//                                             clock; an optional 4th item is the cycle's bins
//    "t_from": <s>,                           scored from here (score_run's seek + warm-up)
//    "end": <s>,                              to here (the run's end on the labels' clock)
//    "round": true | false}                   optional, default true: F, PL, F0 as score_run
//                                             rounds them (4 decimals); false: full precision
//
// Output: {"cycles", "windows", "F": {"f", "u"}, "PL": {"f", "u"}, "F0": {"f", "u"},
//          "lock_share_PL": [anchors in a lock, anchors], "relock_PL": [null | {"t", "tau", "locked"}],
//          "null": "exact" | "sampled:<draws>", "null_states"}; NaN is null. With no cycles or no
// windows it is score_run's error row: {"cycles", "windows", "error": "no cycles or no windows"}.
//
// Any other error (malformed request, unknown key, a track that isn't a complete review) exits 1 with
// the message on stderr.
#include <cstdio>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "../blinky_scoring/pattern_lock_score.h"

namespace bs = blinky_scoring;
using bs::json::Value;

namespace {

double number(const Value& req, const char* key) {
  const Value* v = req.find(key);
  if (!v) throw std::runtime_error(std::string("request: missing '") + key + "'");
  if (!v->is_number()) throw std::runtime_error(std::string("request: '") + key + "' must be a number");
  return v->as_number();
}

std::string string(const Value& req, const char* key) {
  const Value* v = req.find(key);
  if (!v || !v->is_string()) throw std::runtime_error(std::string("request: '") + key + "' must be a string");
  return v->as_string();
}

std::vector<bs::Cycle> cycles(const Value& req) {
  const Value* v = req.find("cycles");
  if (!v || !v->is_array()) throw std::runtime_error("request: 'cycles' must be a list");
  const char* shape = "request: each cycle must be [start_s, period_s, [t_s, ...]] (optionally a 4th item, its bins)";
  std::vector<bs::Cycle> out;
  for (const auto& c : v->as_array()) {
    if (!c.is_array() || (c.size() != 3 && c.size() != 4)) throw std::runtime_error(shape);
    const auto& a = c.as_array();
    if (!a[0].is_number() || !a[1].is_number() || !a[2].is_array()) throw std::runtime_error(shape);
    bs::Cycle cy{a[0].as_number(), a[1].as_number(), {}, 0};
    if (!(cy.period > 0)) throw std::runtime_error("request: a cycle's period must be > 0 s");
    for (const auto& t : a[2].as_array()) {
      if (!t.is_number()) throw std::runtime_error(shape);
      cy.times.push_back(t.as_number());
    }
    if (a.size() == 4) {
      if (!a[3].is_int()) throw std::runtime_error(shape);
      cy.nb = static_cast<long long>(a[3].as_number());
    }
    out.push_back(std::move(cy));
  }
  return out;
}

std::string run(const std::string& input) {
  const Value req = bs::json::parse(input);
  if (!req.is_object()) throw std::runtime_error("request: not a JSON object");
  static const char* known[] = {"corpus", "stem", "track_s", "cycles", "t_from", "end", "round"};
  for (const auto& k : req.keys()) {
    bool ok = false;
    for (const char* kk : known) ok = ok || k == kk;
    if (!ok) throw std::runtime_error("request: unknown key '" + k + "'");
  }
  bool round_4 = true;
  if (const Value* r = req.find("round")) {
    if (!r->is_bool()) throw std::runtime_error("request: 'round' must be true or false");
    round_4 = r->as_bool();
  }
  const auto cyc = cycles(req);
  const bs::Truth truth = bs::load_truth(string(req, "corpus"), string(req, "stem"), number(req, "track_s"));
  const bs::RunScore s = bs::score_cycles(cyc, truth, number(req, "t_from"), number(req, "end"));
  return bs::json::dump(s.as_dict(round_4));
}

}  // namespace

int main() {
  try {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::cout << run(input) << "\n";
    std::cout.flush();
    return std::cout ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "blinky_pattern_lock: %s\n", e.what());
    return 1;
  }
}
