// Drum labels (blinky_scoring/types.py DrumLabels, drum_scoring.py's loading): which labels a track
// has, best first (drum_label_path), and loading any of the three kinds (load_drum_labels), with the
// human file's checks. Same semantics and error messages as the Python (its ValueErrors are
// std::runtime_errors here; a missing file throws Python's FileNotFoundError text).
#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"
#include "mutant.h"
#include "sha256.h"

namespace blinky_scoring {

inline constexpr double CLEAN_TOLERANCE_SEC = 0.070;
inline constexpr int CLEAN_MIN_SYSTEMS = 2;

inline constexpr const char* HUMAN_DIR = "drums_human";
inline constexpr const char* ADTOF_DIR = "drums_adtof";
inline constexpr const char* LEGACY_DIR = "kick_weighted";

// Kick/snare/hat times in seconds. `kicks` and `snares` are the truth; the owner's minor hits
// (`"minor": true` in a human file) are `minor_kicks`/`minor_snares`, a don't-care set (empty
// unless the human file flags some).
struct DrumLabels {
  std::vector<double> kicks;
  std::vector<double> snares;
  std::vector<double> hats;
  std::string source;
  long long dropped = 0;
  std::vector<double> minor_kicks;
  std::vector<double> minor_snares;

  // Every minor hit (kick and snare), sorted: the don't-care set for kick + snare scoring.
  std::vector<double> minor() const {
    std::vector<double> out = minor_kicks;
    out.insert(out.end(), minor_snares.begin(), minor_snares.end());
    std::stable_sort(out.begin(), out.end());
    return out;
  }

  // Labels with start <= t < end, re-timed by `shift` (a segment's seek offset). As the Python's,
  // the result keeps `source` and the minor hits, and `dropped` is 0.
  DrumLabels window(double start, double end, double shift = 0.0) const {
    auto cut = [&](const std::vector<double>& xs) {
      std::vector<double> out;
      for (double x : xs) {
        bool in = BS_MUTANT(7) ? (start < x && x <= end) : (start <= x && x < end);
        if (in) out.push_back(x - shift);
      }
      return out;
    };
    DrumLabels w;
    w.kicks = cut(kicks);
    w.snares = cut(snares);
    w.hats = cut(hats);
    w.source = source;
    w.minor_kicks = cut(minor_kicks);
    w.minor_snares = cut(minor_snares);
    return w;
  }
};

namespace detail {

inline std::filesystem::path human_path(const std::filesystem::path& corpus_dir,
                                        const std::string& stem) {
  return corpus_dir / HUMAN_DIR / (stem + ".drums.json");
}

inline std::filesystem::path adtof_path(const std::filesystem::path& corpus_dir,
                                        const std::string& stem) {
  return corpus_dir / ADTOF_DIR / (stem + ".kick_weighted.json");
}

inline bool is_file(const std::filesystem::path& p) {
  std::error_code ec;
  return std::filesystem::is_regular_file(p, ec);
}

inline const json::Value& need_object(const json::Value& v, const std::filesystem::path& path) {
  if (!v.is_object()) throw std::runtime_error(path.string() + ": not a JSON object");
  return v;
}

// d.get(key, []) as a list of onsets.
inline const std::vector<json::Value>& onsets_or_empty(const json::Value& data,
                                                       const std::filesystem::path& path) {
  static const std::vector<json::Value> kEmpty;
  const json::Value* o = data.find("onsets");
  if (!o) return kEmpty;
  if (!o->is_array()) throw std::runtime_error(path.string() + ": 'onsets' is not a list");
  return o->as_array();
}

inline bool type_is(const json::Value& onset, const char* kind) {
  const json::Value& t = onset.at("type");
  return t.is_string() && t.as_string() == kind;
}

inline bool human_complete(const std::filesystem::path& path) {
  if (!is_file(path)) return false;
  json::Value data = json::parse_file(path);
  const json::Value* c = need_object(data, path).find("complete");
  return c && c->is_true();
}

}  // namespace detail

// The kept `kick_weighted` onsets: an onset is kept only if a consensus onset backed by >=
// CLEAN_MIN_SYSTEMS systems lies within CLEAN_TOLERANCE_SEC. Throws when no consensus onset has that
// support.
inline std::vector<json::Value> clean_kick_weighted(const json::Value& kw,
                                                    const json::Value& consensus) {
  std::vector<double> supported;
  for (const auto& o : detail::onsets_or_empty(consensus, "consensus")) {
    const json::Value* sys = o.find("systems");
    double systems = sys ? sys->as_py_number() : 1;
    if (systems >= (BS_MUTANT(16) ? 1 : CLEAN_MIN_SYSTEMS)) supported.push_back(o.at("time").as_py_number());
  }
  std::stable_sort(supported.begin(), supported.end());
  if (supported.empty())
    throw std::runtime_error("no consensus onsets backed by >= " +
                             std::to_string(CLEAN_MIN_SYSTEMS) + " systems");
  std::vector<json::Value> kept;
  for (const auto& o : detail::onsets_or_empty(kw, "kick_weighted")) {
    double t = o.at("time").as_py_number();
    auto i = static_cast<long long>(std::lower_bound(supported.begin(), supported.end(), t) -
                                    supported.begin());
    bool any = false;
    double best = 0.0;
    for (long long j : {i - 1, i}) {
      if (j < 0 || j >= static_cast<long long>(supported.size())) continue;
      double d = std::fabs(supported[static_cast<std::size_t>(j)] - t);
      if (!any || d < best) best = d;
      any = true;
    }
    if (any && best <= CLEAN_TOLERANCE_SEC) kept.push_back(o);
  }
  return kept;
}

// The best drum labels for a track: complete human ground truth, else ADTOF, else the legacy
// band-generator file (which may not exist; loading it then throws).
inline std::filesystem::path drum_label_path(const std::filesystem::path& corpus_dir,
                                             const std::string& stem) {
  std::filesystem::path human = detail::human_path(corpus_dir, stem);
  if (detail::human_complete(human)) return human;
  std::filesystem::path adtof = detail::adtof_path(corpus_dir, stem);
  if (detail::is_file(adtof)) return adtof;
  return corpus_dir / LEGACY_DIR / (stem + ".kick_weighted.json");
}

// Loads the labels at `kw_path` (any of the three kinds drum_label_path returns), kind by its
// directory. A human file must be complete, for its own track (`track`), for this mp3
// (`audio_sha256`), and have `onsets`; its hats come from the track's ADTOF file, which must exist.
// An ADTOF or legacy file marked `skipped` throws; ADTOF must have `onsets`; legacy is cleaned
// against the consensus at `consensus_path` (clean_kick_weighted).
inline DrumLabels load_drum_labels(const std::filesystem::path& kw_path,
                                   const std::filesystem::path& consensus_path) {
  using json::Value;
  const Value data = json::parse_file(kw_path);
  detail::need_object(data, kw_path);
  const std::string where = kw_path.string();
  const std::string kind_dir = kw_path.parent_path().filename().string();

  auto times = [](const std::vector<Value>& onsets, const char* kind) {
    std::vector<double> out;
    for (const auto& o : onsets)
      if (detail::type_is(o, kind)) out.push_back(o.at("time").as_py_number());
    std::stable_sort(out.begin(), out.end());
    return out;
  };

  if (kind_dir == HUMAN_DIR) {
    const Value* complete = data.find("complete");
    if (!(complete && complete->is_true()))
      throw std::runtime_error(where + ": human drum labels are not marked complete");
    const std::filesystem::path corpus_dir = kw_path.parent_path().parent_path();
    std::string stem = kw_path.filename().string();
    const std::string suffix = ".drums.json";
    if (stem.size() >= suffix.size() &&
        stem.compare(stem.size() - suffix.size(), suffix.size(), suffix) == 0)
      stem.resize(stem.size() - suffix.size());
    const Value* track = data.find("track");
    if (!(track && track->is_string() && track->as_string() == stem)) {
      Value stem_v(stem);
      throw std::runtime_error(where + ": track is " + json::py_repr(track) + ", not " +
                               json::py_repr(&stem_v));
    }
    // The times are for one mp3: refuse them for any other recording.
    const std::filesystem::path audio = corpus_dir / (stem + ".mp3");
    if (!detail::is_file(audio))
      throw std::runtime_error(where + ": no audio " + audio.string() +
                               " to check its audio_sha256 against");
    if (!BS_MUTANT(6)) {
      const Value* sha = data.find("audio_sha256");
      if (!(sha && sha->is_string() && sha->as_string() == sha256_file_hex(audio)))
        throw std::runtime_error(where + ": audio_sha256 doesn't match " + audio.string() +
                                 ": the labels are for other audio");
    }
    const Value* onsets_v = data.find("onsets");
    if (!onsets_v)  // malformed, never empty truth
      throw std::runtime_error(where + ": human drum labels have no 'onsets'");
    if (!onsets_v->is_array()) throw std::runtime_error(where + ": 'onsets' is not a list");
    const auto& onsets = onsets_v->as_array();

    auto human = [&](const char* kind, bool minor) {
      std::vector<double> out;
      for (const auto& o : onsets) {
        if (!detail::type_is(o, kind)) continue;
        const Value* m = o.find("minor");
        bool is_minor = BS_MUTANT(12) ? false : (m && m->is_true());
        if (is_minor == minor) out.push_back(o.at("time").as_py_number());
      }
      std::stable_sort(out.begin(), out.end());
      return out;
    };

    // Hats aren't curated: the ADTOF file's (lone_hat). It must exist (CI checks every track).
    const std::filesystem::path adtof = detail::adtof_path(corpus_dir, stem);
    const Value adtof_data = json::parse_file(adtof);
    detail::need_object(adtof_data, adtof);
    DrumLabels out;
    out.hats = times(detail::onsets_or_empty(adtof_data, adtof), "hihat");
    out.kicks = human("kick", false);
    out.snares = human("snare", false);
    out.source = where;
    out.minor_kicks = human("kick", true);
    out.minor_snares = human("snare", true);
    return out;
  }

  const Value* skipped = data.find("skipped");
  if (skipped && skipped->truthy())
    throw std::runtime_error(where + ": drum labels marked skipped (separation failed upstream)");
  std::vector<Value> kept;
  if (kind_dir == ADTOF_DIR) {
    const Value* onsets_v = data.find("onsets");
    if (!onsets_v) throw std::runtime_error(where + ": ADTOF drum labels have no 'onsets'");
    if (!onsets_v->is_array()) throw std::runtime_error(where + ": 'onsets' is not a list");
    kept = onsets_v->as_array();
  } else {
    const Value consensus = json::parse_file(consensus_path);
    detail::need_object(consensus, consensus_path);
    kept = clean_kick_weighted(data, consensus);
  }
  DrumLabels out;
  out.kicks = times(kept, "kick");
  out.snares = times(kept, "snare");
  out.hats = times(kept, "hihat");
  out.source = where;
  out.dropped = static_cast<long long>(detail::onsets_or_empty(data, kw_path).size()) -
                static_cast<long long>(kept.size());
  return out;
}

}  // namespace blinky_scoring
