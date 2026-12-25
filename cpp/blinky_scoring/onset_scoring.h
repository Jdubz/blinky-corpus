// All-onset scoring (blinky_scoring/scoring.py): the latency estimate and the greedy F1 that
// blinky-firmware's corpus gate computes on the onsets_consensus labels, and the constants it uses.
//
// Same semantics as the Python, operation for operation, so results are bit-identical: NaN where the
// Python returns NaN (std::numeric_limits<double>::quiet_NaN(); compile without -ffast-math /
// -ffinite-math-only), std::nullopt where it returns None.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "mutant.h"

namespace blinky_scoring {

inline constexpr double PLAUSIBLE_LATENCY_MIN = -50;
inline constexpr double PLAUSIBLE_LATENCY_MAX = 300;
inline constexpr double ONSET_TOLERANCE_SEC = 0.10;
inline constexpr double MIN_ONSET_STRENGTH = 0.6;
inline constexpr double ONSET_DEDUP_SEC = 0.070;

inline constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

namespace detail {
// a * b rounded to a double before it is used: keeps a compiler from fusing it with the add or
// subtract that follows (-ffp-contract=fast, the GNU default on FMA targets), which the Python's
// separately rounded operations never do.
inline double rounded_product(double a, double b) {
  volatile double p = a * b;
  return p;
}
// Python's math.floor(x + 0.5) (JavaScript's Math.round), as an integer.
inline long long js_round_int(double x) { return static_cast<long long>(std::floor(x + 0.5)); }
}  // namespace detail

// A detection as estimate_audio_latency takes it ({"timestamp_ms", "strength"}).
struct OnsetDetection {
  double timestamp_ms;
  double strength;
};

// A ground-truth hit ({"time" (s), "strength", "expect_trigger"}).
struct GtHit {
  double time;
  double strength;
  bool expect_trigger = true;
};

// The robust histogram-peak latency (ms) of `detections` against `gt_hits`: strong detections
// (strength > 0.5, if there are 5) against strong expected hits (strength >= 0.8, if there are 3)
// up to `audio_duration_ms`; each detection's signed offset to its nearest hit (kept if under
// 350 ms), bucketed at 10 ms; the mean of the offsets within one bucket of the peak. nullopt with
// fewer than 3 offsets.
inline std::optional<double> estimate_audio_latency(const std::vector<OnsetDetection>& detections,
                                                    const std::vector<GtHit>& gt_hits,
                                                    double audio_duration_ms) {
  std::vector<OnsetDetection> strong_det;
  for (const auto& d : detections)
    if (d.strength > 0.5) strong_det.push_back(d);
  std::vector<GtHit> all_expected;
  for (const auto& h : gt_hits)
    if (h.expect_trigger && h.time * 1000 <= audio_duration_ms) all_expected.push_back(h);
  std::vector<GtHit> strong_expected;
  for (const auto& h : all_expected)
    if (h.strength >= 0.8) strong_expected.push_back(h);

  const auto& use_det = strong_det.size() >= 5 ? strong_det : detections;
  const auto& use_exp = strong_expected.size() >= 3 ? strong_expected : all_expected;

  std::vector<double> offsets;
  for (const auto& det : use_det) {
    double best_signed = std::numeric_limits<double>::infinity();
    for (const auto& hit : use_exp) {
      double hit_ms = detail::rounded_product(hit.time, 1000);
      double offset = det.timestamp_ms - hit_ms;
      if (std::fabs(offset) < std::fabs(best_signed)) best_signed = offset;
    }
    if (std::fabs(best_signed) < 350) offsets.push_back(best_signed);
  }
  if (offsets.size() < 3) return std::nullopt;

  constexpr long long BUCKET = 10;
  // The Python's dict, in insertion order: a tie in count goes to the bucket nearer 0, and between
  // two equally near, to the one seen first.
  std::vector<std::pair<long long, long long>> histogram;
  for (double o : offsets) {
    long long bucket = detail::js_round_int(o / BUCKET) * BUCKET;
    bool found = false;
    for (auto& [b, n] : histogram)
      if (b == bucket) {
        ++n;
        found = true;
        break;
      }
    if (!found) histogram.emplace_back(bucket, 1);
  }
  long long peak_bucket = 0;
  long long peak_count = 0;
  for (const auto& [bucket, count] : histogram) {
    bool tie_wins = BS_MUTANT(14) ? true : std::llabs(bucket) < std::llabs(peak_bucket);
    if (count > peak_count || (count == peak_count && tie_wins)) {
      peak_count = count;
      peak_bucket = bucket;
    }
  }
  long long sum_weight = 0;
  double sum_offset = 0.0;
  for (double o : offsets) {
    if (std::llabs(detail::js_round_int(o / BUCKET) * BUCKET - peak_bucket) <= BUCKET) {
      sum_offset += o;
      sum_weight += 1;
    }
  }
  return sum_weight > 0 ? sum_offset / static_cast<double>(sum_weight)
                        : static_cast<double>(peak_bucket);
}

struct EventF1 {
  double f1;
  double precision;
  double recall;
  long long tp;
};

// Greedy nearest-neighbour matching of `estimated` against `reference` (scoring.match_events_f1):
// each estimate in turn takes the nearest unmatched reference within +-tolerance_sec (inclusive; the
// first of two equally near). precision/recall are 0 (not NaN) for an empty list, f1 is 0 when both
// are.
inline EventF1 match_events_f1(const std::vector<double>& estimated,
                               const std::vector<double>& reference, double tolerance_sec) {
  std::vector<bool> matched(reference.size(), false);
  long long tp = 0;
  for (double est : estimated) {
    long long best_idx = -1;
    double best_dist = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < reference.size(); ++i) {
      if (matched[i]) continue;
      double dist = std::fabs(est - reference[i]);
      if (dist < best_dist && dist <= tolerance_sec) {
        best_dist = dist;
        best_idx = static_cast<long long>(i);
        if (BS_MUTANT(9)) break;
      }
    }
    if (best_idx >= 0) {
      matched[static_cast<std::size_t>(best_idx)] = true;
      tp += 1;
    }
  }
  double precision = estimated.empty() ? 0.0 : static_cast<double>(tp) / estimated.size();
  double recall = reference.empty() ? 0.0 : static_cast<double>(tp) / reference.size();
  double f1 = (precision + recall) > 0 ? 2 * precision * recall / (precision + recall) : 0.0;
  return {f1, precision, recall, tp};
}

// The reference onsets of score_device_run: the strong hits' times (strength >= MIN_ONSET_STRENGTH),
// sorted, each kept only if more than ONSET_DEDUP_SEC after the last kept one. The caller picks the
// hits (e.g. those within the run's window).
inline std::vector<double> dedup_strong_onsets(const std::vector<GtHit>& hits) {
  std::vector<double> filtered;
  for (const auto& h : hits)
    if (h.strength >= MIN_ONSET_STRENGTH) filtered.push_back(h.time);
  std::stable_sort(filtered.begin(), filtered.end());
  if (BS_MUTANT(5)) return filtered;
  std::vector<double> deduped;
  for (double t : filtered)
    if (deduped.empty() || t - deduped.back() > ONSET_DEDUP_SEC) deduped.push_back(t);
  return deduped;
}

// The onsets of an `*.onsets_consensus.json` file as hits ({"time", "strength"}; expect_trigger
// true). A file without "onsets", or an onset without a time or strength, throws.
inline std::vector<GtHit> load_consensus_onsets(const std::filesystem::path& path) {
  json::Value data = json::parse_file(path);
  if (!data.is_object()) throw std::runtime_error(path.string() + ": not a JSON object");
  const json::Value* onsets = data.find("onsets");
  if (!onsets || !onsets->is_array())
    throw std::runtime_error(path.string() + ": onset labels have no 'onsets'");
  std::vector<GtHit> out;
  for (const auto& o : onsets->as_array())
    out.push_back({o.at("time").as_py_number(), o.at("strength").as_py_number(), true});
  return out;
}

}  // namespace blinky_scoring
