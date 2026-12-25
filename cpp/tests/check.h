// The tests' checks (CHECK, CHECK_EQ, CHECK_NEAR, CHECK_THROWS) and a temporary corpus directory,
// shared by test_scoring.cpp and test_pattern_lock.cpp. A failed check is counted and printed, and
// the test binary exits 1 at the end (each test file's main).
#pragma once

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <stdlib.h>

namespace fs = std::filesystem;

inline int g_failures = 0;
inline int g_checks = 0;

#define CHECK(cond)                                                                   \
  do {                                                                                \
    ++g_checks;                                                                       \
    if (!(cond)) {                                                                    \
      ++g_failures;                                                                   \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond);   \
    }                                                                                 \
  } while (0)

#define CHECK_EQ(a, b)                                                                \
  do {                                                                                \
    ++g_checks;                                                                       \
    auto va_ = (a);                                                                   \
    auto vb_ = (b);                                                                   \
    if (!(va_ == vb_)) {                                                              \
      ++g_failures;                                                                   \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_EQ failed: " #a " == " #b  \
                << "\n  got:      " << va_ << "\n  expected: " << vb_ << "\n";        \
    }                                                                                 \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                         \
  do {                                                                                \
    ++g_checks;                                                                       \
    double va_ = (a), vb_ = (b);                                                      \
    if (!(std::fabs(va_ - vb_) <= (tol))) {                                           \
      ++g_failures;                                                                   \
      std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " #a " ~ " #b \
                << ": " << va_ << " vs " << vb_ << "\n";                              \
    }                                                                                 \
  } while (0)

// `fn` throws a std::runtime_error whose message contains `needle` (the whole message if exact).
inline void check_throws(const std::function<void()>& fn, const std::string& needle, const char* file,
                         int line, bool exact = false) {
  ++g_checks;
  try {
    fn();
  } catch (const std::runtime_error& e) {
    std::string msg = e.what();
    if (exact ? msg == needle : msg.find(needle) != std::string::npos) return;
    ++g_failures;
    std::cerr << file << ":" << line << ": wrong error: " << msg << "\n  expected"
              << (exact ? ": " : " to contain: ") << needle << "\n";
    return;
  }
  ++g_failures;
  std::cerr << file << ":" << line << ": expected an error containing: " << needle << "\n";
}
#define CHECK_THROWS(stmt, needle) check_throws([&] { stmt; }, needle, __FILE__, __LINE__)
#define CHECK_THROWS_EXACT(stmt, msg) check_throws([&] { stmt; }, msg, __FILE__, __LINE__, true)

inline bool is_nan(double x) { return std::isnan(x); }

struct TempCorpus {
  fs::path dir;
  TempCorpus() {
    std::string tmpl = (fs::temp_directory_path() / "blinky_scoring_test_XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!mkdtemp(buf.data())) throw std::runtime_error("mkdtemp failed");
    dir = buf.data();
    fs::create_directories(dir / "drums_human");
    fs::create_directories(dir / "drums_adtof");
    fs::create_directories(dir / "kick_weighted");
  }
  ~TempCorpus() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  void write(const std::string& rel, const std::string& text) const {
    fs::create_directories((dir / rel).parent_path());
    std::ofstream f(dir / rel, std::ios::binary);
    f << text;
  }
};
