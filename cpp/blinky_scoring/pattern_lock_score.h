// One run's pattern lock score, composed as blinky-firmware tests/tracker/chip_pattern_lock.py
// composes it (Truth, score_run): a complete review's truth (anchors, boundaries, the music's 16th,
// the don't-care set) and the run's cycles on the label clock, scored at horizon 1 against the exact
// rot-16ths chance level. The test box's chip measurement and the C++ studies call this
// (cpp/tools/blinky_pattern_lock.cpp is its CLI).
#pragma once

#include <algorithm>
#include <array>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "labels.h"
#include "pattern_lock.h"
#include "sections.h"
#include "track_grid.h"

namespace blinky_scoring {

// confidence_study.consensus_onsets: a track's offline onset consensus (<stem>.onsets_consensus.json),
// sorted times. A missing or malformed file throws.
inline std::vector<double> consensus_onsets(const std::filesystem::path& path) {
  const json::Value data = json::parse_file(path);
  if (!data.is_object()) throw std::runtime_error(path.string() + ": not a JSON object");
  const json::Value* on = data.find("onsets");
  if (!on || !on->is_array()) throw std::runtime_error(path.string() + ": no 'onsets' list");
  std::vector<double> out;
  for (const auto& o : on->as_array()) out.push_back(o.at("time").as_py_number());
  std::sort(out.begin(), out.end());
  return out;
}

// confidence_study.dontcare_events: the owner's minor hits and the unlabelled repeats of the onset
// consensus (against every labelled kick, snare and minor hit), sorted, with the source string every
// study prints. No consensus path: minor hits only.
inline std::pair<std::vector<double>, std::string> dontcare_events(
    const DrumLabels& labels, const std::optional<std::filesystem::path>& consensus_path, double beat_s) {
  const std::vector<double> minor = minor_hits(labels);
  const std::string msrc = "load_drum_labels minor_kicks + minor_snares (" + std::to_string(minor.size()) + ")";
  if (!consensus_path) return {minor, msrc + "; no onset consensus for this input: no unlabelled repeats"};
  std::vector<double> labelled = labels.kicks;
  labelled.insert(labelled.end(), labels.snares.begin(), labels.snares.end());
  labelled.insert(labelled.end(), minor.begin(), minor.end());
  const std::vector<double> rep = unlabelled_repeats(consensus_onsets(*consensus_path), labelled, beat_s);
  std::vector<double> t = minor;
  t.insert(t.end(), rep.begin(), rep.end());
  std::sort(t.begin(), t.end());
  return {t, msrc + "; unlabelled repeats of the onset consensus at 1/2/4 beats (" + std::to_string(rep.size()) +
                 ")"};
}

// chip_pattern_lock.Truth: a complete review's anchors, boundaries, 16th and don't-care set.
struct Truth {
  std::string stem;
  std::vector<double> kicks;
  std::vector<double> snares;
  Anchors anchors;
  std::vector<Boundary> bnd;
  TrackGrid grid;
  double q;                    // the music's 16th: grid.beat_s / 4
  std::vector<double> minor;   // the don't-care set (minor hits + unlabelled repeats)
  std::string minor_src;
};

// Loads the truth of `stem` from the corpus's edm directory: the complete human review (load_drum_labels'
// checks), the owner's reviewed section markers, the grid on [0, track_s), the onset consensus.
inline Truth load_truth(const std::filesystem::path& corpus, const std::string& stem, double track_s) {
  const auto consensus = corpus / (stem + ".onsets_consensus.json");
  const DrumLabels labels = load_drum_labels(corpus / HUMAN_DIR / (stem + ".drums.json"), consensus);
  Truth t{stem, labels.kicks, labels.snares, pattern_anchors(labels.kicks, labels.snares), {}, {}, 0.0, {}, {}};
  std::sort(t.kicks.begin(), t.kicks.end());
  std::sort(t.snares.begin(), t.snares.end());
  std::vector<OwnerMarker> owner;
  if (auto m = owner_markers(corpus, stem))
    for (const auto& s : *m) owner.push_back({s.time, s.type});
  t.bnd = lock_boundaries(label_breaks(labels.kicks), owner);
  t.grid = track_grid(labels.kicks, labels.snares, track_s);
  t.q = t.grid.beat_s / 4;
  auto dc = dontcare_events(labels, consensus, t.grid.beat_s);
  t.minor = std::move(dc.first);
  t.minor_src = std::move(dc.second);
  return t;
}

struct RelockRow {
  double t;    // the boundary
  double tau;
  bool locked;
};

// score_run's pattern lock keys for one run.
struct RunScore {
  std::optional<std::string> error;  // score_run's error row ("no cycles or no windows")
  long long cycles = 0;
  long long windows = 0;
  std::array<double, 2> F{kNaN, kNaN};  // per reading 'f', 'u'
  std::array<double, 2> PL{kNaN, kNaN};
  std::array<double, 2> F0{kNaN, kNaN};
  bool has_null = false;
  std::pair<long long, long long> lock_share{0, 0};
  std::vector<std::optional<RelockRow>> relock;
  std::string null;  // "exact", or "sampled:<draws>"
  std::size_t null_states = 0;

  // score_run's JSON: F, PL, F0 ({"f", "u"}, round(x, 4) as PS.num, null for NaN; full precision
  // with round_4 false), lock_share_PL, relock_PL, and the run's cycle and window counts and its null.
  json::Value as_dict(bool round_4 = true) const {
    using json::Value;
    Value out = Value::object();
    out.set("cycles", Value::integer(cycles));
    out.set("windows", Value::integer(windows));
    if (error) {
      out.set("error", Value(*error));
      return out;
    }
    auto num = [&](double x) {
      if (!std::isfinite(x)) return Value();
      return Value::number(round_4 ? json::py_round(x, 4) : x);
    };
    auto per = [&](const std::array<double, 2>& v) {
      Value o = Value::object();
      o.set("f", num(v[0]));
      o.set("u", num(v[1]));
      return o;
    };
    out.set("F", per(F));
    out.set("PL", has_null ? per(PL) : Value());
    out.set("F0", has_null ? per(F0) : Value());
    out.set("lock_share_PL", Value::array({Value::integer(lock_share.first), Value::integer(lock_share.second)}));
    Value rl = Value::array();
    for (const auto& r : relock) {
      if (!r) {
        rl.push_back(Value());
        continue;
      }
      Value o = Value::object();
      o.set("t", Value::number(r->t));
      o.set("tau", Value::number(r->tau));
      o.set("locked", Value(r->locked));
      rl.push_back(o);
    }
    out.set("relock_PL", rl);
    if (has_null) {
      out.set("null", Value(null));
      out.set("null_states", Value::integer(static_cast<long long>(null_states)));
    }
    return out;
  }
};

// chip_pattern_lock.score_run's composition: the run's cycles (label clock) scored from t_from to end
// at horizon 1: the windows span_window_starts(end) at or after t_from, the boundaries at or after
// t_from, the don't-care set, and the exact rot-16ths chance level at the truth's 16th (null false:
// no chance level, F only, as score_run's lag search).
inline RunScore score_cycles(const std::vector<Cycle>& cycles, const Truth& truth, double t_from, double end,
                             bool null = true) {
  RunScore out;
  out.cycles = static_cast<long long>(cycles.size());
  std::vector<double> starts;
  for (double w : span_window_starts(end))
    if (w >= t_from) starts.push_back(w);
  out.windows = static_cast<long long>(starts.size());
  std::vector<double> bt;
  for (const auto& b : truth.bnd)
    if (b.t >= t_from) bt.push_back(b.t);
  const std::vector<double>* dc = truth.minor.empty() ? nullptr : &truth.minor;
  if (cycles.empty() || starts.empty()) {
    out.error = "no cycles or no windows";
    return out;
  }
  const PatternLock res = pattern_lock(cycles, truth.anchors.t, bt, starts, end, 1, {}, nullptr, std::nullopt,
                                       TAU_CAP_S, dc, nullptr,
                                       null ? std::optional<double>(truth.q) : std::nullopt);
  out.F = {micro_f(res.real, nullptr, 'f'), micro_f(res.real, nullptr, 'u')};
  if (null) {
    out.has_null = true;
    out.PL = {res.micro[0].PL, res.micro[1].PL};
    out.F0 = {res.micro[0].F0, res.micro[1].F0};
    out.null = res.draws.front().null;
    out.null_states = res.draws.front().states;
  }
  out.lock_share = res.lock_share;
  std::sort(bt.begin(), bt.end());
  for (std::size_t i = 0; i < res.relock.size(); ++i) {
    if (!res.relock[i]) {
      out.relock.push_back(std::nullopt);
      continue;
    }
    out.relock.push_back(RelockRow{bt[i], res.relock[i]->tau, res.relock[i]->locked});
  }
  return out;
}

}  // namespace blinky_scoring
