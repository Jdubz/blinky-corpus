// blinky_pattern_summary: tracks reduced to the pattern that repeats (docs/PATTERN_SUMMARY.md).
//
//   blinky_pattern_summary summarize <labels.json>...   one JSON line per file: {"track", ...summary}
//   blinky_pattern_summary compare <edm dir>            the check on the complete human reviews
//
// A label file has {"onsets": [{"time", "type"}]}; kicks and snares are read, anything else ignored.
// A malformed or skipped file stops the run with exit 1: nothing is left out quietly.
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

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

std::vector<double> drum_times(const std::vector<bs::SumHit>& h) {
  std::vector<double> k, s;
  for (const auto& x : h) (x.cls == 0 ? k : s).push_back(x.t);
  return bs::drum_hits(k, s);
}

struct Prf {
  double p, r, f;
};
Prf score(const std::vector<double>& est, const std::vector<double>& ref) {
  if (est.empty() || ref.empty()) return {0, 0, 0};
  const auto m = static_cast<double>(bs::match_count(est, ref, bs::DRUM_TOL_SEC));
  return {m / static_cast<double>(est.size()), m / static_cast<double>(ref.size()),
          2 * m / static_cast<double>(est.size() + ref.size())};
}

int compare(const fs::path& edm) {
  std::vector<fs::path> files;
  for (const auto& e : fs::directory_iterator(edm / bs::HUMAN_DIR))
    if (e.path().extension() == ".json") files.push_back(e.path());
  std::sort(files.begin(), files.end());
  std::vector<double> fs_, raws, chances;
  int at_80 = 0;
  std::printf("%-26s %5s %5s %5s %6s %6s  %-13s %-13s %-11s %s\n", "track", "F", "prec", "rec", "raw F",
              "chance", "cycle h / m", "covered h/m", "breaks h/m", "clear h/m");
  for (const auto& path : files) {
    const std::string stem = stem_of(path);
    const bs::DrumLabels lab = bs::load_drum_labels(path, edm / (stem + ".onsets_consensus.json"));
    const auto mh = read_hits(edm / "drums_adtof_stem" / (stem + ".kick_weighted.json"));
    std::vector<double> kicks = lab.kicks, snares = lab.snares;
    kicks.insert(kicks.end(), lab.minor_kicks.begin(), lab.minor_kicks.end());
    snares.insert(snares.end(), lab.minor_snares.begin(), lab.minor_snares.end());
    const auto hh = hits_of(kicks, snares);
    const auto h = bs::summarize_pattern(hh), m = bs::summarize_pattern(mh);
    if (!h.clear && !m.clear) {
      std::printf("%-26s neither side finds a clear pattern: left out\n", stem.c_str());
      continue;
    }
    const auto he = h.clear ? drum_times(h.expected) : std::vector<double>{};
    const auto me = m.clear ? drum_times(m.expected) : std::vector<double>{};
    const Prf s = score(me, he);
    double chance = 0;
    for (int i = 0; i < 20; ++i) {
      auto moved = me;
      for (double& t : moved) t += h.cycle * (i + 0.5) / 20;
      chance += score(moved, he).f / 20;
    }
    const double raw = score(drum_times(mh), drum_times(hh)).f;
    fs_.push_back(s.f);
    raws.push_back(raw);
    chances.push_back(chance);
    at_80 += s.f >= 0.80;
    std::printf("%-26s %5.3f %5.3f %5.3f %6.3f %6.3f  %5.3f / %5.3f %5.2f / %4.2f %4zu / %-4zu %d / %d\n",
                stem.c_str(), s.f, s.p, s.r, raw, chance, h.cycle, m.cycle, h.covered, m.covered,
                h.breaks.size(), m.breaks.size(), h.clear, m.clear);
  }
  if (fs_.empty()) throw std::runtime_error("no complete reviews with a clear pattern");
  const double med = bs::np_median(fs_);
  std::printf("%zu tracks: median F %.3f (raw labels %.3f, chance %.3f); %d at 0.80 or more -> %s\n", fs_.size(),
              med, bs::np_median(raws), bs::np_median(chances), at_80, med >= 0.90 && at_80 >= 15 ? "PASS" : "FAIL");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "compare" && argc == 3) return compare(argv[2]);
    if (mode != "summarize" || argc < 3)
      throw std::runtime_error("usage: summarize <labels.json>... | compare <edm dir>");
    for (int i = 2; i < argc; ++i) {
      bs::json::Value v = bs::json::Value::object();
      v.set("track", bs::json::Value(stem_of(argv[i])));
      const auto s = bs::summary_json(bs::summarize_pattern(read_hits(argv[i])));
      for (const auto& k : s.keys()) v.set(k, s.at(k));
      std::printf("%s\n", bs::json::dump(v).c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "blinky_pattern_summary: %s\n", e.what());
    return 1;
  }
}
