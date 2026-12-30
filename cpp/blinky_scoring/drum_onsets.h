// Hits from a separated drum recording, by pitch range and without drum names (docs/PATTERN_SUMMARY.md).
// SuperFlux (Boeck & Widmer, DAFx 2013): the rise of a log-frequency spectrum over its neighbourhood's
// maximum two frames earlier, here summed in three ranges instead of one. Offline peak picking.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "json.h"
#include "mutant.h"
#include "pattern_summary.h"

namespace blinky_scoring {

inline constexpr int ON_RATE = 44100;
inline constexpr std::size_t ON_FFT = 2048;
inline constexpr std::size_t ON_HOP = 220;     // 5 ms
inline constexpr std::size_t ON_LAG = 2;       // frames
inline constexpr double ON_BANDS_PER_OCTAVE = 24.0;
inline constexpr double ON_RANGES[][2] = {{30, 150}, {150, 5000}, {5000, 16000}};  // Hz: low, mid, high
inline constexpr int ON_NEAR = 6;              // a peak is the largest within +-30 ms
inline constexpr int ON_MEAN = 20;             // and stands out from the mean within +-100 ms
inline constexpr double ON_DELTA = 0.15;       // by this share of the range's own strong hits
inline constexpr double ON_SILENT = 0.10;      // a range this much weaker than the strongest is empty

struct Wav {
  int rate = 0;
  std::vector<float> mono;
};

// 16-bit PCM only: anything else throws.
inline Wav read_wav(const std::filesystem::path& path) {
  const std::string b = json::read_file(path);
  auto fail = [&](const char* why) { return std::runtime_error(path.string() + ": " + why); };
  auto u32 = [&](std::size_t i) {
    std::uint32_t v;
    std::memcpy(&v, b.data() + i, 4);
    return v;
  };
  auto u16 = [&](std::size_t i) {
    std::uint16_t v;
    std::memcpy(&v, b.data() + i, 2);
    return v;
  };
  if (b.size() < 12 || b.compare(0, 4, "RIFF") != 0 || b.compare(8, 4, "WAVE") != 0) throw fail("not a WAV");
  Wav w;
  std::size_t channels = 0;
  for (std::size_t i = 12; i + 8 <= b.size();) {
    const std::size_t n = u32(i + 4), at = i + 8;
    if (at + n > b.size()) throw fail("a chunk runs past the end");
    if (b.compare(i, 4, "fmt ") == 0) {
      if (n < 16 || u16(at) != 1 || u16(at + 14) != 16) throw fail("not 16-bit PCM");
      channels = u16(at + 2);
      w.rate = static_cast<int>(u32(at + 4));
    } else if (b.compare(i, 4, "data") == 0) {
      if (channels == 0) throw fail("data before its format");
      const std::size_t frames = n / (2 * channels);
      w.mono.resize(frames);
      for (std::size_t f = 0; f < frames; ++f) {
        double s = 0;
        for (std::size_t c = 0; c < channels; ++c)
          s += static_cast<std::int16_t>(u16(at + 2 * (f * channels + c)));
        w.mono[f] = static_cast<float>(s / (32768.0 * static_cast<double>(channels)));
      }
      return w;
    }
    i = at + n + (n & 1);
  }
  throw fail("no data");
}

namespace detail {

inline void fft(std::vector<std::complex<float>>& a, const std::vector<std::complex<float>>& tw) {
  const std::size_t n = a.size();
  for (std::size_t i = 1, j = 0; i < n; ++i) {
    std::size_t bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  for (std::size_t len = 2; len <= n; len <<= 1)
    for (std::size_t i = 0; i < n; i += len)
      for (std::size_t k = 0; k < len / 2; ++k) {
        const auto u = a[i + k], t = a[i + k + len / 2], w = tw[k * (n / len)];
        const std::complex<float> v(t.real() * w.real() - t.imag() * w.imag(), t.real() * w.imag() + t.imag() * w.real());
        a[i + k] = u + v;
        a[i + k + len / 2] = u - v;
      }
}

}  // namespace detail

// Every hit's time, range (cls 0 low, 1 mid, 2 high) and strength (1 = the range's strong hits).
inline std::vector<SumHit> drum_onsets(const Wav& w) {
  if (w.rate != ON_RATE) throw std::runtime_error("drum onsets: the audio must be 44100 Hz");
  constexpr double PI = 3.141592653589793;
  constexpr std::size_t n_ranges = std::size(ON_RANGES);
  float peak = 0;
  for (float x : w.mono) peak = std::max(peak, std::fabs(x));
  if (peak <= 0) return {};
  std::vector<float> win(ON_FFT);
  std::vector<std::complex<float>> tw(ON_FFT / 2), buf(ON_FFT);
  for (std::size_t i = 0; i < ON_FFT; ++i)
    win[i] = static_cast<float>((0.5 - 0.5 * std::cos(2 * PI * static_cast<double>(i) / ON_FFT)) / peak);
  for (std::size_t i = 0; i < ON_FFT / 2; ++i)
    tw[i] = std::polar(1.0f, static_cast<float>(-2 * PI * static_cast<double>(i) / ON_FFT));
  struct Band {
    std::size_t a, b, range;
  };
  std::vector<Band> bands;
  std::vector<double> per_range(n_ranges, 0.0);
  for (std::size_t r = 0; r < n_ranges; ++r) {
    std::size_t last = 0;
    for (double f = ON_RANGES[r][0]; f < ON_RANGES[r][1]; f *= std::exp2(1 / ON_BANDS_PER_OCTAVE)) {
      const auto a = static_cast<std::size_t>(std::lround(f * ON_FFT / ON_RATE));
      const auto b = static_cast<std::size_t>(std::lround(f * std::exp2(1 / ON_BANDS_PER_OCTAVE) * ON_FFT / ON_RATE));
      if (a <= last && last > 0) continue;  // the same bin again: low bands are narrower than one
      bands.push_back({a, std::max(b, a + 1), r});
      last = std::max(b, a + 1) - 1;
      per_range[r] += 1;
    }
  }
  const std::size_t nb = bands.size(), nf = w.mono.size() / ON_HOP + 1;
  std::vector<std::vector<float>> past(ON_LAG, std::vector<float>(nb, 0.0f));
  std::vector<std::vector<float>> flux(n_ranges, std::vector<float>(nf, 0.0f));
  std::vector<float> now(nb);
  for (std::size_t i = 0; i < nf; ++i) {
    for (std::size_t j = 0; j < ON_FFT; ++j) {
      const auto at = static_cast<std::ptrdiff_t>(i * ON_HOP + j) - static_cast<std::ptrdiff_t>(ON_FFT / 2);
      const bool in = at >= 0 && at < static_cast<std::ptrdiff_t>(w.mono.size());
      buf[j] = in ? w.mono[static_cast<std::size_t>(at)] * win[j] : 0.0f;
    }
    detail::fft(buf, tw);
    for (std::size_t b = 0; b < nb; ++b) {
      float s = 0;
      for (std::size_t k = bands[b].a; k < bands[b].b; ++k) s += std::abs(buf[k]);
      now[b] = std::log10(1.0f + s);
    }
    auto& old = past[i % ON_LAG];
    for (std::size_t b = 0; b < nb && i >= ON_LAG; ++b) {
      float m = old[b];
      if (b > 0) m = std::max(m, old[b - 1]);
      if (b + 1 < nb) m = std::max(m, old[b + 1]);
      flux[bands[b].range][i] += std::max(0.0f, now[b] - m) / static_cast<float>(per_range[bands[b].range]);
    }
    old = now;
  }
  std::vector<std::vector<std::size_t>> peaks(n_ranges);
  std::vector<double> scale(n_ranges, 0.0);
  const auto n = static_cast<std::ptrdiff_t>(nf);
  for (std::size_t r = 0; r < n_ranges; ++r) {
    std::vector<float> h;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const auto& x = flux[r];
      const float v = x[static_cast<std::size_t>(i)];
      bool top = v > 0;
      for (std::ptrdiff_t j = std::max<std::ptrdiff_t>(0, i - ON_NEAR); top && j <= std::min(n - 1, i + ON_NEAR); ++j)
        top = j < i ? x[static_cast<std::size_t>(j)] < v : x[static_cast<std::size_t>(j)] <= v;
      if (!top) continue;
      peaks[r].push_back(static_cast<std::size_t>(i));
      h.push_back(v);
    }
    if (h.empty()) continue;
    // The level of the range's strong hits: the largest peaks that make up a fifth of all its peaks.
    std::sort(h.begin(), h.end(), std::greater<float>());
    double all = 0, run = 0;
    for (float v : h) all += v;
    for (float v : h)
      if ((run += v) >= 0.2 * all) {
        scale[r] = v;
        break;
      }
  }
  const double loudest = *std::max_element(scale.begin(), scale.end());
  std::vector<SumHit> out;
  for (std::size_t r = 0; r < n_ranges; ++r) {
    if (scale[r] < ON_SILENT * loudest && !BS_MUTANT(59)) continue;
    for (std::size_t p : peaks[r]) {
      const auto i = static_cast<std::ptrdiff_t>(p);
      const std::ptrdiff_t a = std::max<std::ptrdiff_t>(0, i - ON_MEAN), b = std::min(n - 1, i + ON_MEAN);
      double mean = 0;
      for (std::ptrdiff_t j = a; j <= b; ++j) mean += flux[r][static_cast<std::size_t>(j)];
      mean /= static_cast<double>(b - a + 1);
      const double v = flux[r][p];
      if (v >= mean + (BS_MUTANT(60) ? 0.0 : ON_DELTA * scale[r]))
        out.push_back({static_cast<double>(p * ON_HOP) / ON_RATE, static_cast<int>(r), v / scale[r]});
    }
  }
  return out;
}

}  // namespace blinky_scoring
