// blinky_score: score a run against a corpus track. One JSON request on stdin, one JSON object and a
// newline on stdout. Two modes:
//
// The drum score (no "mode", or "mode": "drums"): DrumScore.as_dict()'s JSON (the Python scorer's
// keys and rounding, plus lag.h's CPP_ONLY_LAG_KEYS: how tightly the music pins a measured lag's
// check):
//
//   {"corpus": "<dir with the tracks, e.g. corpus/edm>", "stem": "<track>",
//    "detections": [[t_s, strength], ...],   the run's detections on the labels' clock
//    "duration_s": <end>,                     the run's end (s, labels' clock)
//    "warmup_s": <start>,                     optional, default 0
//    "lag_ms": <measured lag>,                optional (null or absent: searched for)
//    "fallback_lag_ms": <ms>,                 optional, default 0
//    "lag_search": "simulated" | "alsa" | "ffplay" | {"lo_ms", "hi_ms", "prior_ms"}}
//                                             optional, default "simulated"
//
// The labels are drum_label_path(corpus, stem) (human complete, else ADTOF, else legacy), windowed to
// [warmup_s, duration_s), and scored over duration_s - warmup_s, as blinky-firmware's corpus gate
// calls score_drums(det, labels.window(warmup, end), end - warmup). The detections are scored as
// given: the caller picks which ones belong to the window.
//
// A box run's whole score ("mode": "run"; run_scoring.h's score_run): score_device_run's summary
// ({drums, onsetTracking, plp, rhythm, diagnostics, timing, signals}) plus "tempo" and
// "repetition", every metric the test box keeps for a run:
//
//   {"mode": "run", "corpus": "<corpus/edm>", "stem": "<track>",
//    "seek_s": <s>,             where the segment played starts in the track
//    "segment_ms": <ms>,        the segment's planned length: the labels are [seek, seek + segment)
//    "duration_ms": <ms>,       the recording's length (TestData.duration): the scores' duration
//    "audio_start_ms": <ms>,    when the audio started (epoch ms, every timestamp's zero)
//    "lag_ms": <ms> | null,     optional: the measured lag (null or absent: searched for)
//    "lag_search": ...,         required, as above: the player that ran ("simulated" for none).
//                               No default: score_device_run's is ffplay's, the drum mode's
//                               "simulated", and a run scored at the wrong window is silently off
//    "transients": [[ts_ms, strength], ...],
//    "music_states": [[ts_ms, active, confidence, plp_pulse, plp_period, reliability,
//                      nn_agreement], ...]     (the last four null when the firmware didn't send them)
//    "signal_names": [name, ...],
//    "signal_frames": [[ts_ms, activation, value per signal_names...], ...]}
//
// Timestamps are epoch ms as the box recorded them (before the audio start too: the tempo and the
// activation statistics use every state and frame, the scores only those from the audio start on).
//
// Any error (malformed request, unknown key, refused labels) exits 1 with the message on stderr.
#include <cstdio>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "../blinky_scoring/scoring.h"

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
  if (!v || !v->is_string())
    throw std::runtime_error(std::string("request: '") + key + "' must be a string");
  return v->as_string();
}

bs::LagSearch lag_search(const Value* v) {
  if (!v || v->is_null()) return bs::SIMULATED;
  if (v->is_string()) {
    if (v->as_string() == "simulated") return bs::SIMULATED;
    return bs::acoustic_search(v->as_string());
  }
  if (v->is_object()) {
    for (const auto& k : v->keys())
      if (k != "lo_ms" && k != "hi_ms" && k != "prior_ms")
        throw std::runtime_error("request: unknown lag_search key '" + k + "'");
    return {number(*v, "lo_ms"), number(*v, "hi_ms"), number(*v, "prior_ms")};
  }
  throw std::runtime_error(
      "request: 'lag_search' must be \"simulated\", \"alsa\", \"ffplay\" or {lo_ms, hi_ms, prior_ms}");
}

template <std::size_t N>
void only_known(const Value& req, const char* const (&known)[N]) {
  for (const auto& k : req.keys()) {
    bool ok = false;
    for (const char* kk : known) ok = ok || k == kk;
    if (!ok) throw std::runtime_error("request: unknown key '" + k + "'");
  }
}

std::string run_mode(const Value& req) {
  const Value* search = req.find("lag_search");
  if (!search || search->is_null())
    throw std::runtime_error("request: a run needs 'lag_search' (the player that ran, or \"simulated\")");
  const bs::RunRequest r = bs::parse_run_request(req, lag_search(search));
  return bs::json::dump(bs::score_run(r.capture, r.context));
}

std::string run(const std::string& input) {
  const Value req = bs::json::parse(input);
  if (!req.is_object()) throw std::runtime_error("request: not a JSON object");
  if (const Value* mode = req.find("mode")) {
    if (!mode->is_string() || (mode->as_string() != "drums" && mode->as_string() != "run"))
      throw std::runtime_error("request: 'mode' must be \"drums\" or \"run\"");
    if (mode->as_string() == "run") return run_mode(req);
  }
  static const char* const known[] = {"mode",     "corpus", "stem",           "detections", "duration_s",
                                      "warmup_s", "lag_ms", "fallback_lag_ms", "lag_search"};
  only_known(req, known);
  const std::string corpus = string(req, "corpus");
  const std::string stem = string(req, "stem");
  const double end = number(req, "duration_s");
  const double warmup = req.contains("warmup_s") ? number(req, "warmup_s") : 0.0;
  std::optional<double> lag_ms;
  if (const Value* v = req.find("lag_ms"); v && !v->is_null()) lag_ms = number(req, "lag_ms");
  const double fallback = req.contains("fallback_lag_ms") ? number(req, "fallback_lag_ms") : 0.0;
  const bs::LagSearch search = lag_search(req.find("lag_search"));

  const Value* dets = req.find("detections");
  if (!dets || !dets->is_array()) throw std::runtime_error("request: 'detections' must be a list");
  std::vector<bs::Detection> det;
  for (const auto& d : dets->as_array()) {
    if (!d.is_array() || d.size() != 2 || !d.as_array()[0].is_number() ||
        !d.as_array()[1].is_number())
      throw std::runtime_error("request: each detection must be [t_s, strength]");
    det.emplace_back(d.as_array()[0].as_number(), d.as_array()[1].as_number());
  }

  const auto path = bs::drum_label_path(corpus, stem);
  const bs::DrumLabels labels =
      bs::load_drum_labels(path, std::filesystem::path(corpus) / (stem + ".onsets_consensus.json"));
  const bs::DrumScore score =
      bs::score_drums(det, labels.window(warmup, end), end - warmup, lag_ms, fallback, search);
  return score.to_json();
}

}  // namespace

int main() {
  try {
    std::string input((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    std::cout << run(input) << "\n";
    std::cout.flush();
    return std::cout ? 0 : 1;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "blinky_score: %s\n", e.what());
    return 1;
  }
}
