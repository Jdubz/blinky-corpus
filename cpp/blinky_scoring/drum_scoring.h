// Drum-hit scoring, the primary metric (blinky_scoring/drum_scoring.py; its docstring has the
// rationale): kick and snare recall at +-50/+-30 ms, the share of detections on a kick or snare,
// drum F (a kick and a snare in unison one hit), lone-hat firing, and the owner's minor hits as a
// don't-care set, after removing the run's constant lag (lag.h).
//
// Same semantics as the Python, operation for operation: NaN where it returns NaN (no labels of a
// kind; std::numeric_limits<double>::quiet_NaN(), so compile without -ffast-math), nullopt for None.
#pragma once

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "labels.h"
#include "lag.h"
#include "mutant.h"
#include "onset_scoring.h"

namespace blinky_scoring {

inline constexpr double DRUM_TOL_SEC = 0.050;
inline constexpr double TIGHT_TOL_SEC = 0.030;
inline constexpr double LONE_HAT_SEC = 0.050;
inline constexpr double SAME_HIT_SEC = 0.030;  // a kick and a snare this close are one drum hit

struct DrumScore {
  double kick_r50;
  double kick_r30;
  double snare_r50;
  double on_drum;
  double drum_f;
  double lone_hat;
  double det_per_s;
  std::optional<double> lag_ms;
  long long n_kicks;
  long long n_snares;
  long long n_detections;
  // False when the caller's fallback lag was used (lag->source == FALLBACK). Still scored: a
  // silent detector scores 0.
  bool lag_estimated = true;
  std::vector<std::string> provisional{"snare_r50"};
  std::optional<LagEstimate> lag;  // where lag_ms came from, and the evidence for it
  // The owner's minor hits (don't-care): how many, and how many got a detection. Diagnostic only;
  // minor_r50 is NaN without any.
  long long n_minor = 0;
  long long n_on_minor = 0;
  double minor_r50 = kNaN;

  // DrumScore.as_dict(): the same keys, order and rounding (round(x, 4); NaN is null).
  json::Value as_dict() const {
    using json::Value;
    auto r = [](double x) { return std::isnan(x) ? Value() : Value::number(json::py_round(x, 4)); };
    Value out = Value::object();
    out.set("kickR50", r(kick_r50));
    out.set("kickR30", r(kick_r30));
    out.set("snareR50", r(snare_r50));
    out.set("onDrum", r(on_drum));
    out.set("drumF", r(drum_f));
    out.set("loneHat", r(lone_hat));
    out.set("detPerSec", r(det_per_s));
    out.set("lagMs", (!lag_ms || std::isnan(*lag_ms)) ? Value()
                                                     : Value::number(json::py_round(*lag_ms, 1)));
    out.set("kicks", Value::integer(n_kicks));
    out.set("snares", Value::integer(n_snares));
    out.set("detections", Value::integer(n_detections));
    out.set("lagEstimated", Value(lag_estimated));
    Value prov = Value::array();
    for (const auto& p : provisional) prov.push_back(Value(p));
    out.set("provisional", prov);
    if (lag) {
      Value ld = lag->as_dict();
      for (std::size_t i = 0; i < ld.keys().size(); ++i)
        if (ld.keys()[i] != "lagMs") out.set(ld.keys()[i], ld.values()[i]);
    }
    if (n_minor) {  // only when the labels flag minor hits: every other score is unchanged
      out.set("minorHits", Value::integer(n_minor));
      out.set("onMinor", Value::integer(n_on_minor));
      out.set("minorR50", r(minor_r50));
    }
    return out;
  }
  std::string to_json() const { return json::dump(as_dict()); }
};

// Size of the maximum one-to-one matching between two sorted lists within +-tol (inclusive).
inline long long match_count(const std::vector<double>& est, const std::vector<double>& ref,
                             double tol) {
  return detail::match_sorted(est, ref, tol);
}

// Detections against truth plus a don't-care set (the owner's minor hits).
struct DontCareMatch {
  long long tp;        // detections matched one-to-one to the truth
  long long on_minor;  // of those left over, matched one-to-one to a don't-care hit
  long long fp;        // every other detection
  long long fn;        // truth left unmatched (an undetected don't-care hit is never a miss)
  long long n_minor;

  // tp / (tp + fp); NaN when there are none.
  double precision() const {
    long long n = tp + fp;
    return n ? static_cast<double>(tp) / static_cast<double>(n) : kNaN;
  }
  double recall() const {
    long long n = tp + fn;
    return n ? static_cast<double>(tp) / static_cast<double>(n) : kNaN;
  }
  // Share of the don't-care hits that got a detection: diagnostic only, lower is better.
  double minor_rate() const {
    return n_minor ? static_cast<double>(on_minor) / static_cast<double>(n_minor) : kNaN;
  }
};

// Sorted detections `est` against sorted truth `ref` with a sorted don't-care set, one-to-one within
// +-tol: as many truth hits as can be matched are, then as many leftover detections as can be are
// matched to don't-care hits (the difference of two maximum matchings, Mendelsohn-Dulmage).
inline DontCareMatch match_dont_care(const std::vector<double>& est, const std::vector<double>& ref,
                                     const std::vector<double>& dont_care, double tol) {
  long long tp = match_count(est, ref, tol);
  long long dc = 0;
  if (!dont_care.empty()) {
    std::vector<double> both = ref;
    both.insert(both.end(), dont_care.begin(), dont_care.end());
    std::stable_sort(both.begin(), both.end());
    dc = match_count(est, both, tol) - tp;
  }
  return {tp, dc, static_cast<long long>(est.size()) - tp - dc,
          static_cast<long long>(ref.size()) - tp, static_cast<long long>(dont_care.size())};
}

// The kicks and snares as drum hits, sorted, for drum_f: a kick and a snare within SAME_HIT_SEC of a
// hit's first are that one hit, at its first's time. Two kicks or two snares are never merged.
inline std::vector<double> drum_hits(const std::vector<double>& kicks,
                                     const std::vector<double>& snares) {
  std::vector<std::pair<double, int>> all;  // (time, class): 0 kick, 1 snare ("kick" < "snare")
  for (double k : kicks) all.emplace_back(k, 0);
  for (double s : snares) all.emplace_back(s, 1);
  std::stable_sort(all.begin(), all.end());
  std::vector<double> times;
  std::vector<int> classes;  // bit per class
  for (const auto& [t, c] : all) {
    if (!BS_MUTANT(3) && !times.empty() && t - times.back() <= SAME_HIT_SEC &&
        !(classes.back() & (1 << c))) {
      classes.back() |= 1 << c;
      continue;
    }
    times.push_back(t);
    classes.push_back(1 << c);
  }
  return times;
}

// Whether sorted `xs` has a value within +-tol of t (inclusive).
inline bool near(const std::vector<double>& sorted_xs, double t, double tol) {
  auto it = std::lower_bound(sorted_xs.begin(), sorted_xs.end(), t - tol);
  return it != sorted_xs.end() && *it <= t + tol;
}

// Scores detections (time_s, strength) against drum labels on the same clock (drum_scoring.py's
// score_drums): `lag_ms` is the caller's measured lag; without it the lag is searched for within
// `lag_search`, else the run is scored at `fallback_lag_ms` and flagged. Metrics are NaN only where
// the labels are empty (no kicks: kick_r50 NaN). drum_f is 0 (not NaN) without drum hits, as the
// Python's; no detections: on_drum and drum_f are 0, so silencing can't look neutral.
inline DrumScore score_drums(const std::vector<Detection>& detections, const DrumLabels& labels,
                             double duration_s, std::optional<double> lag_ms = std::nullopt,
                             double fallback_lag_ms = 0.0,
                             const LagSearch& lag_search = SIMULATED) {
  std::vector<double> drums = labels.kicks;
  drums.insert(drums.end(), labels.snares.begin(), labels.snares.end());
  std::stable_sort(drums.begin(), drums.end());
  const std::vector<double> hits = drum_hits(labels.kicks, labels.snares);
  const std::vector<double> minor = labels.minor();
  LagEstimate lag = estimate_lag(detections, drums, duration_s, lag_search, DRUM_TOL_SEC, lag_ms,
                                 fallback_lag_ms);
  const double lag_used = lag.lag_ms;
  const double det_per_s =
      duration_s > 0 ? static_cast<double>(detections.size()) / duration_s : kNaN;
  std::vector<double> est;
  est.reserve(detections.size());
  for (const auto& d : detections)
    est.push_back(BS_MUTANT(4) ? d.first + lag_used / 1000.0 : d.first - lag_used / 1000.0);
  std::stable_sort(est.begin(), est.end());

  auto recall = [&](const std::vector<double>& ref, double tol) {
    return ref.empty() ? kNaN
                       : static_cast<double>(match_count(est, ref, tol)) /
                             static_cast<double>(ref.size());
  };

  const DontCareMatch m = match_dont_care(est, hits, minor, DRUM_TOL_SEC);
  // A detection on a minor hit is neither TP nor FP.
  const long long tp = m.tp;
  const long long counted = static_cast<long long>(est.size()) - (BS_MUTANT(2) ? 0 : m.on_minor);
  const double p = counted ? static_cast<double>(tp) / static_cast<double>(counted) : 0.0;
  const double r = hits.empty() ? kNaN : static_cast<double>(tp) / static_cast<double>(hits.size());
  // on_drum: of the detections off every kick and snare, those on a minor hit don't count.
  std::vector<double> off;
  for (double t : est)
    if (!near(drums, t, DRUM_TOL_SEC)) off.push_back(t);
  const long long off_minor = minor.empty() ? 0 : match_count(off, minor, DRUM_TOL_SEC);
  const long long on_n = static_cast<long long>(est.size()) - off_minor;
  long long on = 0;
  for (double t : est) on += near(drums, t, DRUM_TOL_SEC) ? 1 : 0;
  // A hat on a minor hit isn't lone: a detection there is on the minor hit.
  std::vector<double> lone;
  for (double h : labels.hats)
    if (!near(drums, h, LONE_HAT_SEC) && (BS_MUTANT(13) || !near(minor, h, LONE_HAT_SEC)))
      lone.push_back(h);
  long long lone_fired = 0;
  for (double h : lone) lone_fired += near(est, h, DRUM_TOL_SEC) ? 1 : 0;

  DrumScore s;
  s.kick_r50 = recall(labels.kicks, DRUM_TOL_SEC);
  s.kick_r30 = recall(labels.kicks, TIGHT_TOL_SEC);
  s.snare_r50 = recall(labels.snares, DRUM_TOL_SEC);
  // No detections: on-drum is 0 (as precision is), so silencing can't look neutral.
  s.on_drum = on_n ? static_cast<double>(on) / static_cast<double>(on_n) : 0.0;
  // r is NaN without drum hits: p + r > 0 is then false and drum_f is 0, as in the Python.
  s.drum_f = (p + r) > 0 ? 2 * p * r / (p + r) : 0.0;
  s.lone_hat = lone.empty() ? kNaN
                            : static_cast<double>(lone_fired) / static_cast<double>(lone.size());
  s.det_per_s = det_per_s;
  s.lag_ms = lag_used;
  s.n_kicks = static_cast<long long>(labels.kicks.size());
  s.n_snares = static_cast<long long>(labels.snares.size());
  s.n_detections = static_cast<long long>(est.size());
  s.lag_estimated = lag.source != FALLBACK;
  s.n_minor = static_cast<long long>(minor.size());
  s.n_on_minor = m.on_minor;
  s.minor_r50 = m.minor_rate();
  s.lag = std::move(lag);
  return s;
}

// How a detection counts in score_drums' drum F (drum_pick_truth).
enum PickTruth : int { PICK_FALSE = 0, PICK_DRUM = 1, PICK_MINOR = 2 };

// Each detection's part in score_drums' drum F, in the detections' order, at the lag that score
// used (`lag_ms`: its DrumScore's lag_ms, so the lag stays score_drums' decision). The detections
// less the lag (in time order, ties in their given order) are matched by drum F's own one-to-one
// matching (match_count: the greedy maximum matching, at DRUM_TOL_SEC) against drum_hits (a kick
// and a snare in unison one hit): PICK_DRUM where it pairs the detection with a hit. Of those left
// over, the ones the same matching pairs with one of the owner's minor hits (the don't-care set)
// are PICK_MINOR, the rest PICK_FALSE. The PICK_DRUM count is drum F's true positives exactly.
// PICK_MINOR is an assignment, so its count is at most score_drums' n_on_minor (a difference of
// two maximum matchings, match_dont_care): with the hits' matching it makes one matching of the
// detections against hits and minor hits together. No minor hits: no PICK_MINOR.
inline std::vector<PickTruth> drum_pick_truth(const std::vector<Detection>& detections,
                                              const DrumLabels& labels, double lag_ms) {
  const std::vector<double> hits = drum_hits(labels.kicks, labels.snares);
  const std::vector<double> minor = labels.minor();
  std::vector<std::pair<double, std::size_t>> order;  // (time less the lag, the detection's index)
  order.reserve(detections.size());
  for (std::size_t i = 0; i < detections.size(); ++i)
    order.emplace_back(BS_MUTANT(51) ? detections[i].first + lag_ms / 1000.0
                                     : detections[i].first - lag_ms / 1000.0,
                       i);
  std::stable_sort(order.begin(), order.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<double> est;
  est.reserve(order.size());
  for (const auto& o : order) est.push_back(o.first);
  std::vector<PickTruth> out(detections.size(), PICK_FALSE);
  std::vector<std::size_t> matched;
  detail::match_sorted(est, hits, DRUM_TOL_SEC, nullptr, &matched);
  std::vector<bool> drum(est.size(), false);
  for (std::size_t j : matched)
    if (j < est.size()) drum[j] = true;
  std::vector<double> left;
  std::vector<std::size_t> left_at;  // left's positions in est
  for (std::size_t j = 0; j < est.size(); ++j) {
    if (drum[j]) {
      out[BS_MUTANT(50) ? j : order[j].second] = PICK_DRUM;
    } else {
      left.push_back(est[j]);
      left_at.push_back(j);
    }
  }
  if (!minor.empty() && !BS_MUTANT(52)) {
    std::vector<std::size_t> on_minor;
    detail::match_sorted(left, minor, DRUM_TOL_SEC, nullptr, &on_minor);
    for (std::size_t k : on_minor) out[order[left_at[k]].second] = PICK_MINOR;
  }
  return out;
}

}  // namespace blinky_scoring
