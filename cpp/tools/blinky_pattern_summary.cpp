// blinky_pattern_summary: tracks reduced to the pattern that repeats (docs/PATTERN_SUMMARY.md).
//
//   blinky_pattern_summary summarize <labels.json | drums.wav>...
//                                        one JSON line per file: {"track", ...summary}
//   blinky_pattern_summary compare <edm dir> [<dir of the separated drums, <track>.wav>]
//                                        the checks on the complete human reviews
//
// A .wav is a separated drum recording: its hits are found from the sound (drum_onsets.h).
// A label file has {"onsets": [{"time", "type"}]}; kicks and snares are read, anything else ignored.
// A malformed or skipped file stops the run with exit 1: nothing is left out quietly.
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "../blinky_scoring/drum_onsets.h"
#include "../blinky_scoring/drum_scoring.h"
#include "../blinky_scoring/labels.h"
#include "../blinky_scoring/numeric.h"
#include "../blinky_scoring/pattern_summary.h"

namespace bs = blinky_scoring;
namespace fs = std::filesystem;

namespace {

std::vector<bs::SumHit> hits_of(const std::vector<double>& kicks, const std::vector<double>& snares) {
  std::vector<bs::SumHit> h;
  for (double t : kicks) h.push_back({t, 0});
  for (double t : snares) h.push_back({t, 1});
  return h;
}

std::vector<bs::SumHit> read_hits(const fs::path& path) {
  const bs::json::Value d = bs::json::parse_file(path);
  if (!d.is_object()) throw std::runtime_error(path.string() + ": not a JSON object");
  if (const auto* s = d.find("skipped"); s && s->truthy())
    throw std::runtime_error(path.string() + ": marked skipped");
  const auto* on = d.find("onsets");
  if (!on || !on->is_array()) throw std::runtime_error(path.string() + ": no 'onsets' list");
  std::vector<double> k, s;
  for (const auto& o : on->as_array()) {
    const std::string& type = o.at("type").as_string();
    if (type == "kick") k.push_back(o.at("time").as_number());
    if (type == "snare") s.push_back(o.at("time").as_number());
  }
  return hits_of(k, s);
}

std::string stem_of(const fs::path& p) {
  const std::string n = p.filename().string();
  return n.substr(0, n.find('.'));
}

struct Hit {
  double t, rate;
};

// A summary's expected hits of the classes in `mask`, hits within SAME_HIT_SEC as one (the likelier).
std::vector<Hit> expected(const bs::PatternSummary& s, int mask) {
  std::vector<Hit> out;
  if (!s.clear) return out;
  for (const auto& e : s.expected) {
    if (!(mask & (1 << e.cls))) continue;
    if (!out.empty() && e.t - out.back().t <= bs::SAME_HIT_SEC)
      out.back().rate = std::max(out.back().rate, e.rate);
    else
      out.push_back({e.t, e.rate});
  }
  return out;
}

double total(const std::vector<Hit>& h) {
  double s = 0;
  for (const auto& x : h) s += x.rate;
  return s;
}

// The rate `a` and `b` (moved by `shift`) share, one-to-one within DRUM_TOL_SEC, closest first.
double shared(const std::vector<Hit>& a, const std::vector<Hit>& b, double shift = 0) {
  struct Pair {
    double d;
    std::size_t i, j;
  };
  std::vector<Pair> pairs;
  std::size_t from = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    while (from < b.size() && b[from].t + shift < a[i].t - bs::DRUM_TOL_SEC) ++from;
    for (std::size_t j = from; j < b.size() && b[j].t + shift <= a[i].t + bs::DRUM_TOL_SEC; ++j)
      pairs.push_back({std::fabs(b[j].t + shift - a[i].t), i, j});
  }
  std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return x.d < y.d; });
  std::vector<char> ua(a.size(), 0), ub(b.size(), 0);
  double s = 0;
  for (const auto& p : pairs)
    if (!ua[p.i] && !ub[p.j]) {
      ua[p.i] = ub[p.j] = 1;
      s += std::min(a[p.i].rate, b[p.j].rate);
    }
  return s;
}

// The two checks of docs/PATTERN_SUMMARY.md: machine labels ("labels"), or hits from the separated
// drums' audio ("audio"), against the complete reviews.
int compare(const fs::path& edm, const fs::path* stems) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(edm / bs::HUMAN_DIR))
    if (e.path().extension() == ".json") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::vector<double> scores;
  int at_80 = 0;
  std::printf("%-26s %6s %6s %6s %6s  %-15s %-11s %-9s %s\n", "track", "score", "found", "chance", "extra",
              "cycle h / m", "covered h/m", "clear h/m", "hits h / low,mid,high");
  for (const auto& path : files) {
    const std::string stem = stem_of(path);
    const bs::DrumLabels lab = bs::load_drum_labels(path, edm / (stem + ".onsets_consensus.json"));
    std::vector<double> kicks = lab.kicks, snares = lab.snares;
    kicks.insert(kicks.end(), lab.minor_kicks.begin(), lab.minor_kicks.end());
    snares.insert(snares.end(), lab.minor_snares.begin(), lab.minor_snares.end());
    const auto hh = hits_of(kicks, snares);
    const auto mh = stems ? bs::drum_onsets(bs::read_wav(*stems / (stem + ".wav")))
                          : read_hits(edm / "drums_adtof_stem" / (stem + ".kick_weighted.json"));
    const auto h = bs::summarize_pattern(hh), m = bs::summarize_pattern(mh);
    if (!h.clear) throw std::runtime_error(stem + ": the review itself has no clear pattern");
    const auto he = expected(h, 3), me = expected(m, 3);  // classes 0 and 1: kick, snare; low, mid
    const double both = shared(he, me), found = both / total(he);
    double chance = 0;
    for (int i = 0; i < 20; ++i) chance += shared(he, me, h.cycle * (i + 0.5) / 20) / total(he) / 20;
    const double score = stems ? (found - chance) / (1 - chance) : 2 * both / (total(he) + total(me));
    int n[3] = {0, 0, 0};
    for (const auto& x : mh) ++n[x.cls];
    scores.push_back(score);
    at_80 += score >= 0.80;
    std::printf("%-26s %6.3f %6.3f %6.3f %6.3f  %6.3f / %6.3f %5.2f / %4.2f %3d / %-3d %5zu / %d,%d,%d\n",
                stem.c_str(), score, found, chance, me.empty() ? 0.0 : 1 - both / total(me), h.cycle, m.cycle,
                h.covered, m.covered, h.clear, m.clear, hh.size(), n[0], n[1], n[2]);
  }
  if (scores.empty()) throw std::runtime_error("no complete reviews");
  const double med = bs::np_median(scores);
  std::printf("%s: %zu tracks, median %.3f, %d at 0.80 or more -> %s\n", stems ? "audio" : "labels", scores.size(),
              med, at_80, med >= 0.90 && at_80 >= 15 ? "PASS" : "FAIL");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "compare" && argc == 3) return compare(argv[2], nullptr);
    if (mode == "compare" && argc == 4) {
      const fs::path stems = argv[3];
      return compare(argv[2], &stems);
    }
    if (mode != "summarize" || argc < 3)
      throw std::runtime_error("usage: summarize <labels.json | drums.wav>... | compare <edm dir> [<drums dir>]");
    for (int i = 2; i < argc; ++i) {
      bs::json::Value v = bs::json::Value::object();
      v.set("track", bs::json::Value(stem_of(argv[i])));
      const auto s = bs::summary_json(bs::summarize_pattern(
          fs::path(argv[i]).extension() == ".wav" ? bs::drum_onsets(bs::read_wav(argv[i])) : read_hits(argv[i])));
      for (const auto& k : s.keys()) v.set(k, s.at(k));
      std::printf("%s\n", bs::json::dump(v).c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "blinky_pattern_summary: %s\n", e.what());
    return 1;
  }
}
