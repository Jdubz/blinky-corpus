// The owner's section markers (blinky_scoring/sections.py): where each track's sections and phrases
// start, read only from a human file marked "sections_reviewed": true (never the seeds). Same checks
// and messages as the Python's ValueErrors (std::runtime_error here).
#pragma once

#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "json.h"
#include "labels.h"
#include "mutant.h"

namespace blinky_scoring {

inline constexpr const char* SECTIONS_KEY = "sections";
inline constexpr const char* SECTIONS_REVIEWED_KEY = "sections_reviewed";
inline constexpr const char* SECTION_TYPES[] = {"intro", "build", "drop", "breakdown", "outro", "other"};

struct SectionStart {
  double time;
  std::optional<std::string> type;  // nullopt: a phrase change inside the current section
  bool operator==(const SectionStart& o) const { return time == o.time && type == o.type; }
};

namespace detail {
// Python's f"{x!r:.N}": repr cut to N characters.
inline std::string repr_cut(const json::Value* v, std::size_t n) { return json::py_repr(v).substr(0, n); }
}  // namespace detail

// A human file's section starts if the owner marked them reviewed, else nullopt (sections.py's
// reviewed_starts). Throws on markers that aren't the label checks' shape.
inline std::optional<std::vector<SectionStart>> reviewed_starts(const json::Value& doc,
                                                                const std::string& name = "label file") {
  using json::Value;
  if (!doc.is_object()) throw std::runtime_error(name + ": not a JSON object");
  const Value* flag = doc.find(SECTIONS_REVIEWED_KEY);
  if (flag && !flag->is_bool())
    throw std::runtime_error(name + ": " + SECTIONS_REVIEWED_KEY + " must be true or false, got " +
                             detail::repr_cut(flag, 40));
  if (!BS_MUTANT(31) && !(flag && flag->is_true())) return std::nullopt;
  const Value* marks = doc.find(SECTIONS_KEY);
  std::vector<SectionStart> out;
  if (!marks) return out;
  if (!marks->is_array()) throw std::runtime_error(name + ": " + SECTIONS_KEY + " must be a list");
  for (const Value& m : marks->as_array()) {
    bool shape = m.is_object() && m.size() == 2 && m.contains("time") && m.contains("type");
    if (!shape)
      throw std::runtime_error(name + ": a section marker must be {time, type}, got " +
                               detail::repr_cut(&m, 80));
    const Value& t = m.at("time");
    const Value& ty = m.at("type");
    if (!t.is_number() || !(t.as_number() >= 0))
      throw std::runtime_error(name + ": a section marker's time must be a number >= 0, got " +
                               detail::repr_cut(&t, 40));
    std::optional<std::string> type;
    if (!ty.is_null()) {
      bool known = false;
      if (ty.is_string())
        for (const char* k : SECTION_TYPES) known = known || ty.as_string() == k;
      if (!known) throw std::runtime_error(name + ": unknown section type " + detail::repr_cut(&ty, 40));
      type = ty.as_string();
    }
    out.push_back({t.as_number(), type});
  }
  for (std::size_t i = 1; i < out.size(); ++i)
    if (out[i].time <= out[i - 1].time)
      throw std::runtime_error(name + ": section markers must be sorted, one per time");
  return out;
}

// {stem: section starts} for every track (an mp3 in `edm`) whose sections are reviewed; throws when
// there are no tracks or a human file can't be read or checked (sections.py's
// load_reviewed_sections, without its list of the skipped tracks).
inline std::map<std::string, std::vector<SectionStart>> load_reviewed_sections(const std::filesystem::path& edm) {
  std::vector<std::string> stems;
  std::error_code ec;
  if (std::filesystem::is_directory(edm, ec))
    for (const auto& e : std::filesystem::directory_iterator(edm))
      if (e.path().extension() == ".mp3") stems.push_back(e.path().stem().string());
  std::sort(stems.begin(), stems.end());
  if (stems.empty()) throw std::runtime_error("no tracks (*.mp3) in " + edm.string());
  std::map<std::string, std::vector<SectionStart>> out;
  for (const auto& stem : stems) {
    const auto path = edm / HUMAN_DIR / (stem + ".drums.json");
    if (!detail::is_file(path)) continue;
    auto got = reviewed_starts(json::parse_file(path), path.filename().string());
    if (got) out[stem] = std::move(*got);
  }
  return out;
}

// confidence_study.owner_markers: a track's reviewed markers, nullopt when its sections aren't
// reviewed (it has no owner boundaries).
inline std::optional<std::vector<SectionStart>> owner_markers(const std::filesystem::path& edm,
                                                              const std::string& stem) {
  auto all = load_reviewed_sections(edm);
  auto it = all.find(stem);
  if (it == all.end()) return std::nullopt;
  return it->second;
}

}  // namespace blinky_scoring
