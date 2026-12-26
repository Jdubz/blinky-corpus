// A box run's whole score (blinky_scoring/scoring.py's score_device_run + format_score_summary), the
// run's tempo against the track's (blinky_time testing/tempo.py) and its repetition consistency
// (repetition.py's consistency, as blinky_time testing/repetition.py called it): every metric the
// test box computes from a run, one function (score_run), behind cpp/tools/blinky_score.cpp's
// "run" mode. Also the onset labels as the box loads them (track_discovery.py's load_ground_truth
// with onset_label_merge.py's apply_human_edits, then segment_ground_truth).
//
// Same semantics as the Python, operation for operation, so every number is the same double and
// the JSON the same text: Python's sum() is compensated (detail::PySum) and its += loops plain, a
// product followed by an add is rounded first (detail::mul: no FMA contraction), sorts are stable, Python's round() is
// half-to-even (json::py_round, np_rint) and _js_round is floor(x * 10^d + 0.5) / 10^d.
//
// Two end times, as the box has them: the segment played ([seek, seek + segment_ms), which windows
// the labels) and the recording's duration (duration_ms, from the session's start to its stop),
// which the onset and drum scores are taken over.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "drum_scoring.h"
#include "json.h"
#include "labels.h"
#include "lag.h"
#include "mutant.h"
#include "numeric.h"
#include "onset_scoring.h"

namespace blinky_scoring {

// ---- the capture ------------------------------------------------------------------------------

// One transient as the box records it (TransientEvent): epoch ms, 0-1 strength.
struct RunTransient {
  double timestamp_ms;
  double strength;
};

// One music-stream state (MusicState). The optional fields are None in the Python when the
// firmware didn't send them.
struct RunMusicState {
  double timestamp_ms;
  bool active;
  double confidence;
  std::optional<double> plp_pulse;
  std::optional<double> plp_period;
  std::optional<double> reliability;
  std::optional<double> nn_agreement;
};

// One signal frame (SignalFrame): `values` lines up with RunCapture::signal_names.
struct RunSignalFrame {
  double timestamp_ms;
  double activation;
  std::vector<double> values;
};

// A run's recording (TestData): every buffer as the session kept it, epoch ms.
struct RunCapture {
  double duration_ms = 0;  // the session's length (TestData.duration)
  std::vector<RunTransient> transients;
  std::vector<RunMusicState> music_states;
  std::vector<std::string> signal_names;  // the first frame's keys, in order
  std::vector<RunSignalFrame> signal_frames;
};

// ---- the onset labels -------------------------------------------------------------------------

// An onset label: s from track start, its strength (1.0 when the file has none).
struct OnsetLabel {
  double time;
  double strength;
};

inline std::filesystem::path human_edits_path(const std::filesystem::path& corpus_dir,
                                              const std::string& stem) {
  return corpus_dir / (stem + ".onsets_human.json");
}

namespace detail {

// onset_label_merge._validate_doc_shape.
inline void validate_edits_doc(const json::Value& doc, const std::filesystem::path& path) {
  const std::string where = path.string() + ": ";
  if (!doc.is_object()) throw std::runtime_error(where + "edits doc must be a dict");
  const json::Value* edits = doc.find("edits");
  const json::Value* created = doc.find("created");
  if (edits && !edits->is_object()) throw std::runtime_error(where + "edits doc 'edits' must be a dict");
  if (created && !created->is_array())
    throw std::runtime_error(where + "edits doc 'created' must be a list");
  if (!created) return;
  for (std::size_t i = 0; i < created->size(); ++i) {
    const json::Value& c = created->as_array()[i];
    const std::string at = "created[" + std::to_string(i) + "]";
    if (!c.is_object()) throw std::runtime_error(where + at + " must be a dict");
    if (!c.contains("time")) throw std::runtime_error(where + at + " missing required field 'time'");
    if (!c.contains("strength"))
      throw std::runtime_error(where + at + " missing required field 'strength'");
    if (c.at("time").as_py_number() < 0) throw std::runtime_error(where + at + ".time is negative");
    if (c.at("strength").as_py_number() < 0)
      throw std::runtime_error(where + at + ".strength is negative");
  }
}

}  // namespace detail

// The track's onset labels (track_discovery.load_ground_truth): the consensus file's onsets with
// the human overlay at `human` merged over them when that file exists (apply_human_edits: an edit
// moves or re-weights an onset, a removal drops it, created labels join), sorted by time (stable).
// An overlay whose source_count no longer matches the consensus throws (HumanEditDriftError): its
// indices point at other onsets now.
inline std::vector<OnsetLabel> load_onset_labels(const std::filesystem::path& consensus,
                                                 const std::filesystem::path& human) {
  const json::Value data = json::parse_file(consensus);
  detail::need_object(data, consensus);
  const auto& raw = detail::onsets_or_empty(data, consensus);
  auto strength_of = [](const json::Value& o) {
    const json::Value* s = o.find("strength");
    return s ? s->as_py_number() : 1.0;
  };
  std::vector<OnsetLabel> merged;
  if (!detail::is_file(human)) {
    for (const auto& o : raw) merged.push_back({o.at("time").as_py_number(), strength_of(o)});
    return merged;
  }
  const json::Value doc = json::parse_file(human);
  detail::validate_edits_doc(doc, human);
  if (const json::Value* sc = doc.find("source_count"); sc && !sc->is_null() && !BS_MUTANT(46)) {
    if (!sc->is_number() || sc->as_number() != static_cast<double>(raw.size()))
      throw std::runtime_error(human.string() + ": edits doc references " + json::dump(*sc) +
                               " auto onsets but the auto list now has " +
                               std::to_string(raw.size()) +
                               ". Indices in 'edits' are stale; re-curate the track or roll back "
                               "the auto regeneration.");
  }
  const json::Value* edits = doc.find("edits");
  for (std::size_t i = 0; i < raw.size(); ++i) {
    const json::Value* patch = edits ? edits->find(std::to_string(i)) : nullptr;
    OnsetLabel e{raw[i].at("time").as_py_number(), strength_of(raw[i])};
    if (patch && patch->is_object()) {
      if (const json::Value* r = patch->find("removed"); r && r->truthy()) continue;
      if (const json::Value* t = patch->find("time")) e.time = t->as_py_number();
      if (const json::Value* s = patch->find("strength")) e.strength = s->as_py_number();
    }
    merged.push_back(e);
  }
  if (const json::Value* created = doc.find("created"))
    for (const auto& c : created->as_array())
      merged.push_back({c.at("time").as_py_number(), c.at("strength").as_py_number()});
  std::stable_sort(merged.begin(), merged.end(),
                   [](const OnsetLabel& a, const OnsetLabel& b) { return a.time < b.time; });
  return merged;
}

// The labels of the segment played (segment_ground_truth): seek <= t < seek + segment_s, re-timed
// to the segment's start. A negative seek throws.
inline std::vector<OnsetLabel> segment_onsets(const std::vector<OnsetLabel>& onsets, double seek_s,
                                              double segment_s) {
  if (seek_s < 0) throw std::runtime_error("negative seek: " + json::repr(seek_s));
  const double end = seek_s + segment_s;
  std::vector<OnsetLabel> out;
  for (const auto& o : onsets) {
    bool in = BS_MUTANT(47) ? (seek_s <= o.time && o.time <= end) : (seek_s <= o.time && o.time < end);
    if (in) out.push_back({o.time - seek_s, o.strength});
  }
  return out;
}

// ---- small pieces of the Python's arithmetic --------------------------------------------------

namespace detail {

// _js_round: JavaScript's Math.round at `decimals` places, floor(x * 10^d + 0.5) / 10^d.
inline double js_round(double x, int decimals = 3) {
  const double factor = std::pow(10.0, decimals);
  return std::floor(rounded_product(x, factor) + 0.5) / factor;
}

// Python's sum() of floats (3.12 on): Neumaier's compensated summation, the compensation added once
// at the end (CPython's builtin_sum). A plain loop differs in the last bits, which a rounding to
// 3 places can show. The Python's `x += y` loops stay plain loops here.
class PySum {
 public:
  void add(double x) {
    if (BS_MUTANT(49)) {
      hi_ += x;
      return;
    }
    const double t = hi_ + x;
    if (std::fabs(hi_) >= std::fabs(x)) lo_ += (hi_ - t) + x;
    else lo_ += (x - t) + hi_;
    hi_ = t;
  }
  double value() const { return lo_ != 0.0 && std::isfinite(lo_) ? hi_ + lo_ : hi_; }

 private:
  double hi_ = 0.0;
  double lo_ = 0.0;
};

inline double py_sum(const std::vector<double>& xs) {
  PySum s;
  for (double x : xs) s.add(x);
  return s.value();
}

// sum(xs) / len(xs).
inline double mean_of(const std::vector<double>& xs) {
  return py_sum(xs) / static_cast<double>(xs.size());
}

// Python's max(a, b): a unless b is greater (so max(0.0, nan) is 0.0).
inline double py_max(double a, double b) { return b > a ? b : a; }

}  // namespace detail

// ---- score_device_run -------------------------------------------------------------------------

namespace detail {

// _compute_offset_stats: {median, stdDev, iqr} of >= 3 offsets (ms, integers), else null.
inline json::Value offset_stats(const std::vector<long long>& offsets) {
  if (offsets.size() < 3) return json::Value();
  std::vector<long long> s = offsets;
  std::stable_sort(s.begin(), s.end());
  const std::size_t n = s.size();
  long long total = 0;
  for (long long v : s) total += v;
  const double mean = static_cast<double>(total) / static_cast<double>(n);
  PySum sq;
  for (long long v : s) sq.add(std::pow(static_cast<double>(v) - mean, 2.0));
  const double std_dev = std::sqrt(sq.value() / static_cast<double>(n));
  const long long q1 = s[static_cast<std::size_t>(static_cast<double>(n) * 0.25)];
  const long long q3 = s[static_cast<std::size_t>(static_cast<double>(n) * 0.75)];
  json::Value out = json::Value::object();
  out.set("median", json::Value::integer(s[n / 2]));
  out.set("stdDev", json::Value::integer(js_round_int(std_dev)));
  out.set("iqr", json::Value::integer(q3 - q1));
  return out;
}

// _compute_activation_stats over every frame's NN activation, or null without frames.
inline json::Value activation_stats(const std::vector<RunSignalFrame>& frames) {
  if (frames.empty()) return json::Value();
  std::vector<double> acts;
  for (const auto& f : frames) acts.push_back(f.activation);
  std::stable_sort(acts.begin(), acts.end());
  const std::size_t n = acts.size();
  const double mean = mean_of(acts);
  PySum sq;
  for (double a : acts) sq.add(std::pow(a - mean, 2.0));
  const double var = sq.value() / static_cast<double>(n);
  auto pct = [&](double p) {
    double idx = np_rint(p / 100.0 * static_cast<double>(n - 1));
    idx = std::max(0.0, std::min(static_cast<double>(n - 1), idx));
    return acts[static_cast<std::size_t>(idx)];
  };
  json::Value out = json::Value::object();
  out.set("min", json::Value::number(js_round(acts.front(), 4)));
  out.set("max", json::Value::number(js_round(acts.back(), 4)));
  out.set("mean", json::Value::number(js_round(mean, 4)));
  out.set("std", json::Value::number(js_round(std::sqrt(var), 4)));
  out.set("p5", json::Value::number(js_round(pct(5), 4)));
  out.set("p50", json::Value::number(js_round(pct(50), 4)));
  out.set("p95", json::Value::number(js_round(pct(95), 4)));
  out.set("p99", json::Value::number(js_round(pct(99), 4)));
  out.set("frames", json::Value::integer(static_cast<long long>(n)));
  return out;
}

// _compute_latency_histogram: the offsets binned at _LATENCY_BIN_EDGES, or null under 3.
inline json::Value latency_histogram(const std::vector<long long>& offsets) {
  if (offsets.size() < 3) return json::Value();
  static const long long edges[] = {-150, -100, -70, -50, -30, -10, 10, 30, 50, 70, 100, 150};
  constexpr std::size_t ne = sizeof edges / sizeof edges[0];
  json::Value bins = json::Value::array();
  for (std::size_t i = 0; i < ne; ++i)
    bins.push_back(json::Value(i == 0 ? "(-inf," + std::to_string(edges[0]) + ")"
                                      : "[" + std::to_string(edges[i - 1]) + "," +
                                            std::to_string(edges[i]) + ")"));
  bins.push_back(json::Value("[" + std::to_string(edges[ne - 1]) + ",+inf)"));
  std::vector<long long> counts(ne + 1, 0);
  for (long long v : offsets) {
    std::size_t i = 0;
    while (i < ne && !(v < edges[i])) ++i;
    ++counts[i];
  }
  std::vector<long long> s = offsets;
  std::stable_sort(s.begin(), s.end());
  const std::size_t n = s.size();
  json::Value c = json::Value::array();
  for (long long k : counts) c.push_back(json::Value::integer(k));
  json::Value out = json::Value::object();
  out.set("bins", bins);
  out.set("counts", c);
  out.set("median", json::Value::integer(s[n / 2]));
  out.set("p25", json::Value::integer(s[static_cast<std::size_t>(static_cast<double>(n) * 0.25)]));
  out.set("p75", json::Value::integer(s[static_cast<std::size_t>(static_cast<double>(n) * 0.75)]));
  return out;
}

inline json::Value gap_record(const std::string& name, const char* mode, double o_mean, double o_std,
                              double n_mean, double n_std, double d, long long n_onset,
                              long long n_non) {
  json::Value g = json::Value::object();
  g.set("signal", json::Value(name));
  g.set("mode", json::Value(mode));
  g.set("onsetMean", json::Value::number(js_round(o_mean, 4)));
  g.set("onsetStd", json::Value::number(js_round(o_std, 4)));
  g.set("nonMean", json::Value::number(js_round(n_mean, 4)));
  g.set("nonStd", json::Value::number(js_round(n_std, 4)));
  g.set("gap", json::Value::number(js_round(o_mean - n_mean, 4)));
  g.set("cohensD", json::Value::number(js_round(d, 3)));
  g.set("nOnset", json::Value::integer(n_onset));
  g.set("nNon", json::Value::integer(n_non));
  return g;
}

// A sample variance from a sum and a sum of squares (Bessel's correction), never below 0.
inline double sample_var(double sum_sq, long long n, double mean) {
  if (BS_MUTANT(43)) return py_max(0.0, (sum_sq - mul(static_cast<double>(n) * mean, mean)) / n);
  return py_max(0.0, (sum_sq - mul(static_cast<double>(n) * mean, mean)) / static_cast<double>(n - 1));
}

// The per-signal gaps (score_device_run's "frame" and "peak" modes): each streamed signal at the
// frames near a reference onset (+-HYBRID_ONSET_WINDOW_SEC) against every other frame.
inline json::Value signal_gaps(const RunCapture& cap, double audio_epoch_ms, double latency_ms,
                               const std::vector<double>& ref_onsets) {
  constexpr double WINDOW = 0.050;  // HYBRID_ONSET_WINDOW_SEC
  json::Value gaps = json::Value::array();
  if (cap.signal_frames.empty() || ref_onsets.empty()) return gaps;
  const std::vector<std::string>& names = cap.signal_names;
  const std::size_t k = names.size();
  std::vector<double> on_sum(k, 0.0), on_sq(k, 0.0), non_sum(k, 0.0), non_sq(k, 0.0);
  long long on_n = 0, non_n = 0;
  std::vector<double> frame_t;
  std::vector<const std::vector<double>*> frame_vals;
  for (const auto& f : cap.signal_frames) {
    const double ts_ms = f.timestamp_ms - audio_epoch_ms;
    if (ts_ms < 0) continue;
    const double t = (ts_ms - latency_ms) / 1000;
    frame_t.push_back(t);
    frame_vals.push_back(&f.values);
    const std::size_t idx = search_left(ref_onsets, t);
    bool near = false;
    for (long long j : {static_cast<long long>(idx) - 1, static_cast<long long>(idx)}) {
      if (j >= 0 && j < static_cast<long long>(ref_onsets.size()) &&
          std::fabs(t - ref_onsets[static_cast<std::size_t>(j)]) < WINDOW) {
        near = true;
        break;
      }
    }
    auto& sum = near ? on_sum : non_sum;
    auto& sq = near ? on_sq : non_sq;
    (near ? on_n : non_n) += 1;
    for (std::size_t i = 0; i < k; ++i) {
      const double v = f.values[i];
      sum[i] += v;
      sq[i] += mul(v, v);
    }
  }
  if (on_n > 1 && non_n > 1) {
    for (std::size_t i = 0; i < k; ++i) {
      const double o_mean = on_sum[i] / static_cast<double>(on_n);
      const double n_mean = non_sum[i] / static_cast<double>(non_n);
      const double o_var = sample_var(on_sq[i], on_n, o_mean);
      const double n_var = sample_var(non_sq[i], non_n, n_mean);
      const double pooled = std::sqrt((o_var + n_var) / 2.0);
      const double d = pooled < 1e-12 ? 0.0 : (o_mean - n_mean) / pooled;
      gaps.push_back(gap_record(names[i], "frame", o_mean, std::sqrt(o_var), n_mean,
                                std::sqrt(n_var), d, on_n, non_n));
    }
  }
  // Peak mode: per reference onset, each signal's maximum within +-WINDOW (the frames in time order).
  std::vector<std::size_t> order(frame_t.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return frame_t[a] < frame_t[b]; });
  std::vector<double> ft;
  std::vector<const std::vector<double>*> fv;
  for (std::size_t i : order) {
    ft.push_back(frame_t[i]);
    fv.push_back(frame_vals[i]);
  }
  if (non_n > 1) {
    std::vector<double> p_sum(k, 0.0), p_sq(k, 0.0);
    long long peaks = 0;
    for (double gt : ref_onsets) {
      const std::size_t lo = search_left(ft, gt - WINDOW);
      const std::size_t hi = search_right(ft, gt + WINDOW);
      if (lo >= hi) continue;
      ++peaks;
      for (std::size_t i = 0; i < k; ++i) {
        double peak = (*fv[lo])[i];
        for (std::size_t j = lo + 1; j < hi; ++j) peak = py_max(peak, (*fv[j])[i]);
        p_sum[i] += peak;
        p_sq[i] += mul(peak, peak);
      }
    }
    if (peaks > 1) {
      for (std::size_t i = 0; i < k; ++i) {
        const double p_mean = p_sum[i] / static_cast<double>(peaks);
        const double p_var = sample_var(p_sq[i], peaks, p_mean);
        const double n_mean = non_sum[i] / static_cast<double>(non_n);
        const double n_var = sample_var(non_sq[i], non_n, n_mean);
        const double pooled = std::sqrt((p_var + n_var) / 2.0);
        const double d = pooled < 1e-12 ? 0.0 : (p_mean - n_mean) / pooled;
        gaps.push_back(gap_record(names[i], "peak", p_mean, std::sqrt(p_var), n_mean,
                                  std::sqrt(n_var), d, peaks, non_n));
      }
    }
  }
  return gaps;
}

}  // namespace detail

// score_device_run + format_score_summary: the run's summary ({drums, onsetTracking, plp, rhythm,
// diagnostics, timing, signals}, the Python's keys, order and rounding).
//
// `onsets`: the segment's onset labels (segment_onsets), `drums`: its drum labels (nullopt: the
// track has none, "drums" is null), both on the segment's clock. `audio_start_ms`: when the audio
// started (epoch ms: every timestamp's zero). `latency_ms`: the measured lag (nullopt: searched for
// within `search`); the onset scores' correction is it, else the latency estimate when plausible,
// else 100 ms (the drum score's fallback).
inline json::Value score_device_run(const RunCapture& cap, double audio_start_ms,
                                    const std::vector<OnsetLabel>& onsets,
                                    const std::optional<DrumLabels>& drums,
                                    std::optional<double> latency_ms, const LagSearch& search) {
  using detail::js_round;
  using detail::mul;
  using json::Value;
  const double raw_duration = cap.duration_ms;
  std::vector<OnsetDetection> det;  // relative to the audio start
  for (const auto& d : cap.transients)
    if (d.timestamp_ms - audio_start_ms >= 0) det.push_back({d.timestamp_ms - audio_start_ms, d.strength});
  std::vector<RunMusicState> states;
  for (const auto& s : cap.music_states)
    if (s.timestamp_ms - audio_start_ms >= 0) {
      RunMusicState r = s;
      r.timestamp_ms = s.timestamp_ms - audio_start_ms;
      states.push_back(r);
    }

  std::vector<GtHit> hits;
  for (const auto& o : onsets) hits.push_back({o.time, o.strength, true});
  const std::optional<double> audio_latency = estimate_audio_latency(det, hits, raw_duration);
  double correction = 100.0;
  if (latency_ms) {
    correction = *latency_ms;
  } else if (audio_latency && (BS_MUTANT(41) || (PLAUSIBLE_LATENCY_MIN <= *audio_latency &&
                                                 *audio_latency <= PLAUSIBLE_LATENCY_MAX))) {
    correction = *audio_latency;
  }
  const double dur_s = raw_duration / 1000;

  // Reference onsets: the strong labels up to the run's end, deduplicated.
  std::vector<GtHit> upto;
  for (const auto& h : hits)
    if (h.time <= dur_s) upto.push_back(h);
  const std::vector<double> ref = onsets.empty() ? std::vector<double>{} : dedup_strong_onsets(upto);

  std::vector<double> est;
  for (const auto& d : det) est.push_back((d.timestamp_ms - correction) / 1000);
  const EventF1 onset = match_events_f1(est, ref, ONSET_TOLERANCE_SEC);

  std::vector<const RunMusicState*> active;
  for (const auto& s : states)
    if (s.active) active.push_back(&s);
  double avg_conf = 0.0;
  if (!active.empty()) {
    detail::PySum s;
    for (const auto* a : active) s.add(a->confidence);
    avg_conf = s.value() / static_cast<double>(active.size());
  }

  // PLP metrics.
  std::vector<double> plp;
  for (const auto* a : active)
    if (a->plp_pulse) plp.push_back(*a->plp_pulse);
  double plp_at = 0.0, plp_ac = 0.0, plp_peak = 0.0, plp_mean = 0.0, stream_rate = 0.0;
  long long period_lag = 0;
  std::vector<double> at_onset;
  if (!plp.empty()) {
    plp_mean = detail::mean_of(plp);
    const double plp_max = *std::max_element(plp.begin(), plp.end());
    plp_peak = plp_mean > 0.01 ? plp_max / plp_mean : 0.0;
    std::size_t search_start = 0;
    const double latency_offset_s = correction / 1000;
    for (double onset_s : ref) {
      const double onset_ms = (onset_s + latency_offset_s) * 1000;
      const RunMusicState* best = nullptr;
      double best_dist = std::numeric_limits<double>::infinity();
      for (std::size_t si = search_start; si < active.size(); ++si) {
        const double dist = std::fabs(active[si]->timestamp_ms - onset_ms);
        if (dist < best_dist) {
          best_dist = dist;
          best = active[si];
        } else if (dist > best_dist) {
          search_start = si >= 2 ? si - 2 : 0;
          break;
        }
      }
      if (best && best->plp_pulse && best_dist < 75) at_onset.push_back(*best->plp_pulse);
    }
    if (!at_onset.empty()) plp_at = detail::mean_of(at_onset);

    // The PLP's autocorrelation around the firmware's period (analysis frames at 62.5 Hz, the
    // pulse at the stream rate).
    constexpr double FIRMWARE_ANALYSIS_HZ = 62.5;
    std::vector<double> periods;
    for (const auto* a : active)
      if (a->plp_period && *a->plp_period > 0) periods.push_back(*a->plp_period);
    stream_rate = static_cast<double>(plp.size()) / (dur_s != 0.0 ? dur_s : 1.0);
    if (!periods.empty() && stream_rate > 0)
      period_lag = detail::js_round_int(np_median(periods) * stream_rate / FIRMWARE_ANALYSIS_HZ);
    const long long n_plp = static_cast<long long>(plp.size());
    if (0 < period_lag && static_cast<double>(period_lag) < static_cast<double>(n_plp) / 2) {
      std::vector<double> centered;
      for (double v : plp) centered.push_back(v - plp_mean);
      const long long margin = BS_MUTANT(42) ? 0 : std::max<long long>(1, period_lag / 10);
      const long long lo = std::max<long long>(1, period_lag - margin);
      const long long hi = std::min<long long>(n_plp / 2, period_lag + margin + 1);
      double best_ac = -2.0;
      for (long long lag = lo; lag < hi; ++lag) {
        double sxy = 0.0, sx2 = 0.0;
        for (long long i = 0; i < n_plp - lag; ++i) {
          const double c = centered[static_cast<std::size_t>(i)];
          sxy += mul(c, centered[static_cast<std::size_t>(i + lag)]);
          sx2 += mul(c, c);
        }
        const double ac = sx2 > 0 ? sxy / sx2 : 0.0;
        if (ac > best_ac) best_ac = ac;
      }
      if (best_ac > -2.0) plp_ac = best_ac;
    }
  }
  std::vector<double> rel, nna;
  for (const auto* a : active) {
    if (a->reliability) rel.push_back(*a->reliability);
    if (a->nn_agreement) nna.push_back(*a->nn_agreement);
  }
  const double plp_rel = rel.empty() ? 0.0 : detail::mean_of(rel);
  const double plp_nna = nna.empty() ? 0.0 : detail::mean_of(nna);

  // The labels' pattern folded at the detected period against the device's PLP folded the same way.
  double gt_corr = 0.0;
  if (period_lag > 0 && !ref.empty() && !plp.empty() && dur_s > 0) {
    const double period_s = stream_rate > 0 ? static_cast<double>(period_lag) / stream_rate : 0;
    if (period_s > 0.1) {
      const long long n_bins = std::max<long long>(8, std::min<long long>(32, period_lag));
      auto bin_of = [&](double t) {
        const double phase = np_mod(t, period_s) / period_s;
        return static_cast<std::size_t>(
            floor_mod(static_cast<long long>(std::trunc(phase * static_cast<double>(n_bins))), n_bins));
      };
      std::vector<double> g(static_cast<std::size_t>(n_bins), 0.0);
      for (double t : ref) g[bin_of(t)] += 1.0;
      const double g_max = *std::max_element(g.begin(), g.end());
      if (g_max > 0)
        for (double& v : g) v /= g_max;
      std::vector<double> dv(static_cast<std::size_t>(n_bins), 0.0);
      std::vector<long long> dc(static_cast<std::size_t>(n_bins), 0);
      for (std::size_t i = 0; i < plp.size(); ++i) {
        const std::size_t b = bin_of(static_cast<double>(i) / stream_rate);
        dv[b] += plp[i];
        dc[b] += 1;
      }
      for (std::size_t b = 0; b < dv.size(); ++b)
        if (dc[b] > 0) dv[b] /= static_cast<double>(dc[b]);
      const double d_max = *std::max_element(dv.begin(), dv.end());
      if (d_max > 0)
        for (double& v : dv) v /= d_max;
      detail::PySum dot_s, ma_s, mb_s;
      for (std::size_t b = 0; b < g.size(); ++b) dot_s.add(mul(g[b], dv[b]));
      for (double a : g) ma_s.add(mul(a, a));
      for (double b : dv) mb_s.add(mul(b, b));
      const double dot = dot_s.value(), ma = std::sqrt(ma_s.value()), mb = std::sqrt(mb_s.value());
      if (ma > 0 && mb > 0) gt_corr = dot / (ma * mb);
    }
  }

  // Each detection's offset to its nearest reference onset (ms), when within 0.5 s.
  std::vector<long long> offsets;
  for (const auto& d : det) {
    const double t = (d.timestamp_ms - correction) / 1000;
    double best = std::numeric_limits<double>::infinity();
    for (double r : ref)
      if (std::fabs(t - r) < std::fabs(best)) best = t - r;
    if (std::fabs(best) < 0.5) offsets.push_back(detail::js_round_int(best * 1000));
  }

  Value drum_v;
  if (drums) {
    std::vector<Detection> dd;
    for (const auto& d : det) dd.emplace_back(d.timestamp_ms / 1000.0, d.strength);
    drum_v = score_drums(dd, *drums, raw_duration / 1000.0, latency_ms, correction, search).as_dict();
  }

  Value out = Value::object();
  out.set("drums", drum_v);
  Value ot = Value::object();
  ot.set("f1", Value::number(js_round(onset.f1)));
  ot.set("precision", Value::number(js_round(onset.precision)));
  ot.set("recall", Value::number(js_round(onset.recall)));
  ot.set("count", Value::integer(static_cast<long long>(det.size())));
  ot.set("f1_50ms", Value::number(js_round(match_events_f1(est, ref, 0.050).f1)));
  ot.set("f1_70ms", Value::number(js_round(match_events_f1(est, ref, 0.070).f1)));
  ot.set("f1_100ms", Value::number(js_round(onset.f1)));
  ot.set("f1_150ms", Value::number(js_round(match_events_f1(est, ref, 0.150).f1)));
  ot.set("refOnsets", Value::integer(static_cast<long long>(ref.size())));
  out.set("onsetTracking", ot);
  Value p = Value::object();
  p.set("atTransient", Value::number(js_round(plp_at)));
  p.set("atTransientNorm", Value::number(plp_mean > 0.01 ? js_round(plp_at / plp_mean, 2) : 0.0));
  p.set("gtOnsetsMatched", Value::integer(static_cast<long long>(at_onset.size())));
  p.set("gtOnsetsTotal", Value::integer(static_cast<long long>(ref.size())));
  p.set("autoCorr", Value::number(js_round(plp_ac)));
  p.set("peakiness", Value::number(js_round(plp_peak, 2)));
  p.set("mean", Value::number(js_round(plp_mean)));
  p.set("reliability", Value::number(js_round(plp_rel)));
  p.set("nnAgreement", Value::number(js_round(plp_nna)));
  p.set("gtPatternCorr", Value::number(js_round(gt_corr)));
  out.set("plp", p);
  Value rh = Value::object();
  rh.set("avgConfidence", Value::number(js_round(avg_conf, 2)));
  rh.set("activationMs", active.empty() ? Value() : Value::number(active.front()->timestamp_ms));
  out.set("rhythm", rh);
  Value dg = Value::object();
  const double onset_rate = dur_s > 0 ? static_cast<double>(det.size()) / dur_s : 0.0;
  dg.set("onsetRate", Value::number(js_round(onset_rate, 1)));
  dg.set("onsetOffsetMs", detail::offset_stats(offsets));
  dg.set("activationStats", detail::activation_stats(cap.signal_frames));
  dg.set("latencyHistogram", detail::latency_histogram(offsets));
  out.set("diagnostics", dg);
  Value tm = Value::object();
  tm.set("latencyMs", audio_latency ? Value::integer(static_cast<long long>(np_rint(*audio_latency)))
                                    : Value());
  out.set("timing", tm);
  Value sg = Value::object();
  sg.set("frames", Value::integer(static_cast<long long>(cap.signal_frames.size())));
  sg.set("gaps", detail::signal_gaps(cap, audio_start_ms, correction, ref));
  out.set("signals", sg);
  return out;
}

// ---- tempo (blinky_time testing/tempo.py) -----------------------------------------------------

inline constexpr double TEMPO_FRAME_HZ = 62.5;  // the firmware's analysis frames (16 kHz / 256)
inline constexpr double TEMPO_ACC2_TOL = 0.04;
inline constexpr long long TEMPO_MIN_FRAMES = 20;

// The smallest relative error of `bpm` against `reference` at any of MIREX Accuracy 2's metrical
// levels (x1, x2, x3, x1/2, x1/3): half, double and triple time are equally valid.
inline double octave_error(double bpm, double reference) {
  static const double factors[] = {1.0, 2.0, 3.0, 0.5, 1.0 / 3.0};
  const std::size_t n = BS_MUTANT(44) ? 1 : sizeof factors / sizeof factors[0];
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n; ++i) {
    const double e = std::fabs(bpm / (reference * factors[i]) - 1.0);
    if (e < best) best = e;
  }
  return best;
}

// The track's groundTruthBpm from `<stem>.pattern_gt.json` (nullopt: no file, or no positive
// number in it). An unreadable file throws.
inline std::optional<double> ground_truth_bpm(const std::filesystem::path& corpus_dir,
                                              const std::string& stem) {
  const std::filesystem::path p = corpus_dir / (stem + ".pattern_gt.json");
  if (!detail::is_file(p)) return std::nullopt;
  const json::Value d = json::parse_file(p);
  detail::need_object(d, p);
  const json::Value* bpm = d.find("groundTruthBpm");
  if (!bpm || !bpm->is_number() || !(bpm->as_number() > 0)) return std::nullopt;
  return bpm->as_number();
}

// The run's tempo: the median ACF period (m.per) over the second half of the states that carry
// one, as BPM, against `reference`. {bpm, gtBpm, err, acc2, frames}, or {bpm: null, why}.
inline json::Value tempo_score(const std::vector<RunMusicState>& states,
                               std::optional<double> reference) {
  using json::Value;
  Value out = Value::object();
  if (!reference) {
    out.set("bpm", Value());
    out.set("why", Value("no ground-truth tempo for this track"));
    return out;
  }
  std::vector<const RunMusicState*> with;
  for (const auto& s : states)
    if (s.plp_period && *s.plp_period != 0) with.push_back(&s);
  std::vector<double> periods;
  if (!with.empty()) {
    const double t0 = with.front()->timestamp_ms, t1 = with.back()->timestamp_ms;
    const double half = t0 + (t1 - t0) / 2;
    for (const auto* s : with)
      if (s->timestamp_ms >= half && *s->plp_period > 0) periods.push_back(*s->plp_period);
  }
  if (static_cast<long long>(periods.size()) < TEMPO_MIN_FRAMES) {
    out.set("bpm", Value());
    out.set("why", Value(std::to_string(periods.size()) + " frames with a period (< " +
                         std::to_string(TEMPO_MIN_FRAMES) + ")"));
    return out;
  }
  const double bpm = 60.0 * TEMPO_FRAME_HZ / np_median(periods);
  const double err = octave_error(bpm, *reference);
  out.set("bpm", Value::number(json::py_round(bpm, 2)));
  out.set("gtBpm", Value::number(*reference));
  out.set("err", Value::number(json::py_round(err, 4)));
  out.set("acc2", Value(err <= TEMPO_ACC2_TOL));
  out.set("frames", Value::integer(static_cast<long long>(periods.size())));
  return out;
}

// ---- repetition consistency (repetition.py) ---------------------------------------------------

inline constexpr long long REPETITION_SCHEMA = 1;
inline constexpr double REPETITION_MATCH_TOL_S = 0.032;  // two firmware frames
inline constexpr long long REPETITION_MIN_SCORED = 20;

// A track's repeat lag and repeated regions (edm/repetition/<stem>.json): frame i (at i * frame_s)
// repeats one lag later when a region [a, b) holds a <= i < b.
struct Repetition {
  double lag_s;
  double frame_s;
  long long n_frames;
  std::vector<std::pair<long long, long long>> regions;

  std::vector<bool> mask() const {
    std::vector<bool> m(static_cast<std::size_t>(n_frames), false);
    for (const auto& [a, b] : regions)
      for (long long i = a; i < b; ++i) m[static_cast<std::size_t>(i)] = true;
    return m;
  }
};

inline std::filesystem::path repetition_path(const std::filesystem::path& corpus_dir,
                                             const std::string& stem) {
  return corpus_dir / "repetition" / (stem + ".json");
}

// load_repetition: anything malformed throws, never a silent default.
inline Repetition load_repetition(const std::filesystem::path& path) {
  const json::Value d = json::parse_file(path);
  detail::need_object(d, path);
  const std::string where = path.string() + ": ";
  const json::Value* schema = d.find("schema");
  if (!schema || !schema->is_number() || schema->as_number() != REPETITION_SCHEMA)
    throw std::runtime_error(where + "schema " + json::py_repr(schema) + ", expected 1");
  const json::Value& lag = d.at("lag_s");
  const json::Value& frame = d.at("frame_s");
  const json::Value& n = d.at("n_frames");
  if (!(lag.is_number() && lag.as_number() > 0 && frame.is_number() && frame.as_number() > 0 &&
        n.is_int() && n.as_number() > 0))
    throw std::runtime_error(where + "bad lag_s/frame_s/n_frames");
  Repetition r{lag.as_number(), frame.as_number(), static_cast<long long>(n.as_number()), {}};
  long long prev = 0;
  for (const auto& reg : d.at("regions").as_array()) {
    if (!reg.is_array() || reg.size() != 2)
      throw std::runtime_error(where + "a region is not [a, b]");
    const long long a = static_cast<long long>(reg.as_array()[0].as_py_number());
    const long long b = static_cast<long long>(reg.as_array()[1].as_py_number());
    if (!(prev <= a && a < b && b <= r.n_frames))
      throw std::runtime_error(where + "region [" + std::to_string(a) + ", " + std::to_string(b) +
                               ") out of order or outside 0.." + std::to_string(r.n_frames));
    prev = b;
    r.regions.emplace_back(a, b);
  }
  return r;
}

namespace detail {

inline bool repeated(const std::vector<bool>& mask, double frame_s, double t) {
  const double i = np_rint(t / frame_s);
  return i >= 0 && i < static_cast<double>(mask.size()) && mask[static_cast<std::size_t>(i)];
}

// One-to-one pairs (i, j) with |a_i - b_j| <= tol, closest first (b sorted).
inline std::vector<std::pair<std::size_t, std::size_t>> rep_match(const std::vector<double>& a,
                                                                  const std::vector<double>& b,
                                                                  double tol) {
  std::vector<std::tuple<double, std::size_t, std::size_t>> cand;
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = search_left(b, a[i] - tol); j < search_right(b, a[i] + tol); ++j)
      cand.emplace_back(std::fabs(a[i] - b[j]), i, j);
  std::sort(cand.begin(), cand.end());
  std::vector<bool> used_a(a.size(), false), used_b(b.size(), false);
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (const auto& [d, i, j] : cand) {
    if (d <= tol && !used_a[i] && !used_b[j]) {
      used_a[i] = used_b[j] = true;
      pairs.emplace_back(i, j);
    }
  }
  return pairs;
}

}  // namespace detail

// What consistency() reports: rep and rep_s nullopt below REPETITION_MIN_SCORED (rep_s also when
// every scored detection has strength 0), coverage nullopt when the window holds no frame.
struct Consistency {
  std::optional<double> rep;
  std::optional<double> rep_s;
  std::optional<double> coverage;
  double lag_s;
  long long n;
};

// rep / rep_s / coverage of detections (s of track time, 0-1 strengths) over [t_start, t_end]:
// detections in a repeated region against the detections one lag later, at +-32 ms. A pair counts
// when either side lies in a region; a lone detection only when it lies strictly inside.
inline Consistency consistency(const std::vector<double>& times, const std::vector<double>& strengths,
                               const Repetition& rep, double t_start, double t_end) {
  std::vector<std::size_t> order(times.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t a, std::size_t b) { return times[a] < times[b]; });
  std::vector<double> ts, ss;
  for (std::size_t k : order) {
    ts.push_back(times[k]);
    ss.push_back(strengths[k]);
  }
  const std::vector<bool> mask = rep.mask();
  const double fs = rep.frame_s, L = rep.lag_s;
  const double lo = t_start, hi = t_end - L;
  const long long f0 = static_cast<long long>(std::ceil(lo / fs));
  const long long f1 = static_cast<long long>(std::trunc(hi / fs)) + 1;
  std::optional<double> coverage;
  if (f1 > f0) {
    long long on = 0;
    for (long long k = f0; k < f1; ++k) on += detail::repeated(mask, fs, static_cast<double>(k) * fs);
    coverage = static_cast<double>(on) / static_cast<double>(f1 - f0);
  }
  const double tol = REPETITION_MATCH_TOL_S;
  const long long grow = static_cast<long long>(std::ceil(tol / fs));
  std::vector<bool> near(mask.size(), false);
  const long long nm = static_cast<long long>(mask.size());
  for (const auto& [a, b] : rep.regions)
    for (long long i = std::max<long long>(0, a - grow); i < std::min(nm, b + grow); ++i)
      near[static_cast<std::size_t>(i)] = true;

  struct Side {
    std::vector<double> t, s;
    std::vector<bool> inside;
  };
  auto pick = [&](const std::vector<double>& seq) {
    Side out;
    for (std::size_t i = 0; i < seq.size(); ++i) {
      const double t = seq[i];
      const bool inside = lo <= t && t <= hi && detail::repeated(mask, fs, t);
      const bool cand = lo - tol <= t && t <= hi + tol && detail::repeated(near, fs, t);
      if (cand) {
        out.t.push_back(t);
        out.s.push_back(ss[i]);
        out.inside.push_back(BS_MUTANT(45) ? true : inside);
      }
    }
    return out;
  };
  const Side A = pick(ts);
  std::vector<double> shifted;
  for (double t : ts) shifted.push_back(t - L);
  const Side B = pick(shifted);
  std::vector<std::pair<std::size_t, std::size_t>> pairs;
  for (const auto& [i, j] : detail::rep_match(A.t, B.t, tol))
    if (A.inside[i] || B.inside[j]) pairs.emplace_back(i, j);
  std::vector<bool> in_a(A.t.size(), false), in_b(B.t.size(), false);
  for (const auto& [i, j] : pairs) in_a[i] = in_b[j] = true;
  std::vector<std::size_t> lone_a, lone_b;
  for (std::size_t i = 0; i < A.t.size(); ++i)
    if (A.inside[i] && !in_a[i]) lone_a.push_back(i);
  for (std::size_t j = 0; j < B.t.size(); ++j)
    if (B.inside[j] && !in_b[j]) lone_b.push_back(j);
  const long long n = 2 * static_cast<long long>(pairs.size()) +
                      static_cast<long long>(lone_a.size() + lone_b.size());
  if (n < REPETITION_MIN_SCORED) return {std::nullopt, std::nullopt, coverage, L, n};
  detail::PySum diff_s, top_s, lone_a_s, lone_b_s;
  for (const auto& [i, j] : pairs) diff_s.add(std::fabs(A.s[i] - B.s[j]));
  for (const auto& [i, j] : pairs) top_s.add(detail::py_max(A.s[i], B.s[j]));
  for (std::size_t i : lone_a) lone_a_s.add(A.s[i]);
  for (std::size_t j : lone_b) lone_b_s.add(B.s[j]);
  const double diff = diff_s.value(), top = top_s.value();
  const double lone = lone_a_s.value() + lone_b_s.value();
  const double den = top + lone;
  Consistency c{2.0 * static_cast<double>(pairs.size()) / static_cast<double>(n), std::nullopt,
                coverage, L, n};
  // den is 0 only when every scored detection has strength 0: nothing to agree on.
  if (den > 0) c.rep_s = 1.0 - (diff + lone) / den;
  return c;
}

// The run's repS row (blinky_time testing/repetition.py's repetition_score): the transients from
// the audio start on, on the track's clock at the drum row's (rounded) lag, scored over the segment
// played, [seek, min(seek + segment, the map's end)]. {repS, rep, coverage, n, lagS} (and why, when
// repS is null), or {repS: null, why} without a map or a lag.
inline json::Value repetition_score(const std::vector<RunTransient>& transients,
                                    double audio_start_ms, const std::optional<Repetition>& rep,
                                    double seek_s, double segment_ms, std::optional<double> lag_ms) {
  using json::Value;
  Value out = Value::object();
  if (!rep) {
    out.set("repS", Value());
    out.set("why", Value("no repetition map for this track"));
    return out;
  }
  if (!lag_ms) {
    out.set("repS", Value());
    out.set("why", Value("no lag for the run"));
    return out;
  }
  std::vector<double> times, strengths;
  for (const auto& d : transients) {
    const double rel = d.timestamp_ms - audio_start_ms;
    if (rel >= 0) {
      times.push_back(seek_s + (rel - *lag_ms) / 1000.0);
      strengths.push_back(d.strength);
    }
  }
  const double end = std::min(seek_s + segment_ms / 1000.0,
                              static_cast<double>(rep->n_frames) * rep->frame_s);
  const Consistency c = consistency(times, strengths, *rep, seek_s, end);
  auto r4 = [](const std::optional<double>& x) {
    return x ? Value::number(json::py_round(*x, 4)) : Value();
  };
  out.set("repS", r4(c.rep_s));
  out.set("rep", r4(c.rep));
  out.set("coverage", r4(c.coverage));
  out.set("n", Value::integer(c.n));
  out.set("lagS", Value::number(json::py_round(rep->lag_s, 4)));
  if (!c.rep_s)
    out.set("why", Value(std::to_string(c.n) + " detections in repeated audio (too few to score)"));
  return out;
}

// ---- the whole run ----------------------------------------------------------------------------

// What the box knows about a run besides its capture.
struct RunContext {
  std::filesystem::path corpus;  // the tracks' directory (corpus/edm)
  std::string stem;              // the track
  double seek_s = 0;             // where the segment started in the track
  double segment_ms = 0;         // the segment's length as planned (validation's duration_ms)
  double audio_start_ms = 0;     // when the audio started (epoch ms)
  std::optional<double> lag_ms;  // the measured lag (nullopt: searched for)
  LagSearch lag_search = SIMULATED;
};

// Every metric the box keeps for one run: score_device_run's summary against the track's labels
// for the segment played, plus "tempo" and "repetition". The labels' files are found by stem as
// track_discovery finds them: the onsets (with the human overlay) are required; drum labels,
// tempo and repetition map optional (null drums, or a reason, without them).
inline json::Value score_run(const RunCapture& cap, const RunContext& ctx) {
  const std::filesystem::path consensus = ctx.corpus / (ctx.stem + ".onsets_consensus.json");
  if (!detail::is_file(consensus))
    throw std::runtime_error(consensus.string() + ": no onset labels for track '" + ctx.stem + "'");
  const double segment_s = ctx.segment_ms / 1000;
  const std::vector<OnsetLabel> onsets = segment_onsets(
      load_onset_labels(consensus, human_edits_path(ctx.corpus, ctx.stem)), ctx.seek_s, segment_s);
  std::optional<DrumLabels> drums;
  const std::filesystem::path dp = drum_label_path(ctx.corpus, ctx.stem);
  if (detail::is_file(dp)) {
    const double end = BS_MUTANT(48) ? ctx.seek_s + cap.duration_ms / 1000 : ctx.seek_s + segment_s;
    drums = load_drum_labels(dp, consensus).window(ctx.seek_s, end, ctx.seek_s);
  }
  json::Value out =
      score_device_run(cap, ctx.audio_start_ms, onsets, drums, ctx.lag_ms, ctx.lag_search);
  out.set("tempo", tempo_score(cap.music_states, ground_truth_bpm(ctx.corpus, ctx.stem)));
  std::optional<Repetition> rep;
  const std::filesystem::path rp = repetition_path(ctx.corpus, ctx.stem);
  if (detail::is_file(rp)) rep = load_repetition(rp);
  std::optional<double> drum_lag;
  if (const json::Value* d = out.find("drums"); d && d->is_object())
    if (const json::Value* l = d->find("lagMs"); l && l->is_number()) drum_lag = l->as_number();
  out.set("repetition", repetition_score(cap.transients, ctx.audio_start_ms, rep, ctx.seek_s,
                                         ctx.segment_ms, drum_lag));
  return out;
}

// ---- the request (cpp/tools/blinky_score.cpp's "run" mode) -------------------------------------

struct RunRequest {
  RunCapture capture;
  RunContext context;
};

// The "run" request's capture and context (the tool's header comment has the format); `search` is
// its lag_search, already parsed. Unknown keys and malformed entries throw.
inline RunRequest parse_run_request(const json::Value& req, const LagSearch& search) {
  using json::Value;
  static const char* const known[] = {"mode",       "corpus",         "stem",         "seek_s",
                                      "segment_ms", "duration_ms",    "audio_start_ms", "lag_ms",
                                      "lag_search", "transients",     "music_states", "signal_names",
                                      "signal_frames"};
  for (const auto& k : req.keys())
    if (std::find_if(std::begin(known), std::end(known), [&](const char* x) { return k == x; }) ==
        std::end(known))
      throw std::runtime_error("request: unknown key '" + k + "'");
  auto field = [&](const char* key) -> const Value& {
    const Value* v = req.find(key);
    if (!v) throw std::runtime_error(std::string("request: missing '") + key + "'");
    return *v;
  };
  auto number = [&](const char* key) {
    const Value& v = field(key);
    if (!v.is_number()) throw std::runtime_error(std::string("request: '") + key + "' must be a number");
    return v.as_number();
  };
  auto string = [&](const char* key) {
    const Value& v = field(key);
    if (!v.is_string()) throw std::runtime_error(std::string("request: '") + key + "' must be a string");
    return v.as_string();
  };
  auto list = [&](const char* key) -> const std::vector<Value>& {
    const Value& v = field(key);
    if (!v.is_array()) throw std::runtime_error(std::string("request: '") + key + "' must be a list");
    return v.as_array();
  };
  auto optional = [](const Value& v, const char* what) -> std::optional<double> {
    if (v.is_null()) return std::nullopt;
    if (!v.is_number())
      throw std::runtime_error(std::string("request: ") + what + " must be a number or null");
    return v.as_number();
  };
  RunRequest r;
  RunContext& ctx = r.context;
  ctx.corpus = string("corpus");
  ctx.stem = string("stem");
  ctx.seek_s = number("seek_s");
  ctx.segment_ms = number("segment_ms");
  ctx.audio_start_ms = number("audio_start_ms");
  if (const Value* v = req.find("lag_ms")) ctx.lag_ms = optional(*v, "'lag_ms'");
  ctx.lag_search = search;
  RunCapture& cap = r.capture;
  cap.duration_ms = number("duration_ms");
  for (const auto& t : list("transients")) {
    if (!t.is_array() || t.size() != 2 || !t.as_array()[0].is_number() || !t.as_array()[1].is_number())
      throw std::runtime_error("request: each transient must be [ts_ms, strength]");
    cap.transients.push_back({t.as_array()[0].as_number(), t.as_array()[1].as_number()});
  }
  for (const auto& m : list("music_states")) {
    if (!m.is_array() || m.size() != 7)
      throw std::runtime_error(
          "request: each music state must be [ts_ms, active, confidence, plp_pulse, plp_period, "
          "reliability, nn_agreement]");
    const auto& a = m.as_array();
    if (!a[0].is_number() || !a[1].is_bool() || !a[2].is_number())
      throw std::runtime_error(
          "request: a music state's ts_ms, active and confidence must be a number, a bool and a "
          "number");
    cap.music_states.push_back({a[0].as_number(), a[1].as_bool(), a[2].as_number(),
                                optional(a[3], "plp_pulse"), optional(a[4], "plp_period"),
                                optional(a[5], "reliability"), optional(a[6], "nn_agreement")});
  }
  for (const auto& n : list("signal_names")) {
    if (!n.is_string()) throw std::runtime_error("request: 'signal_names' must be strings");
    cap.signal_names.push_back(n.as_string());
  }
  for (const auto& f : list("signal_frames")) {
    if (!f.is_array() || f.size() != 2 + cap.signal_names.size())
      throw std::runtime_error(
          "request: each signal frame must be [ts_ms, activation, one value per signal_names]");
    RunSignalFrame fr{0, 0, {}};
    for (std::size_t i = 0; i < f.size(); ++i) {
      if (!f.as_array()[i].is_number())
        throw std::runtime_error("request: a signal frame's entries must be numbers");
      const double x = f.as_array()[i].as_number();
      if (i == 0) fr.timestamp_ms = x;
      else if (i == 1) fr.activation = x;
      else fr.values.push_back(x);
    }
    cap.signal_frames.push_back(std::move(fr));
  }
  return r;
}

}  // namespace blinky_scoring
