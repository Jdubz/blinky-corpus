// A minimal, strict JSON reader and writer for the corpus's label files and the scorer CLI.
//
// Reads RFC 8259 JSON: objects, arrays, strings (with every escape, \u surrogate pairs combined),
// numbers, true, false, null. Anything else throws std::runtime_error: trailing data, a BOM,
// control characters in strings, lone surrogates, NaN/Infinity (Python's json accepts those; no
// label file has them), numbers out of double range, nesting deeper than kMaxDepth. A duplicate key
// keeps the last value at the first key's position, as Python's json.loads does.
//
// Numbers are doubles, correctly rounded (std::from_chars), as Python's float() makes them; an
// integer literal is flagged (is_int) so the writer prints it back as an integer.
//
// The writer (dump) prints what Python's json.dumps prints with its defaults: ", " and ": "
// separators, ensure_ascii escapes, floats as repr() (shortest round-trip digits, "1.0", "1e-05").
#pragma once

#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace blinky_scoring {
namespace json {

class Value {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };

  Value() = default;  // null
  Value(std::nullptr_t) {}
  Value(bool b) : type_(Type::Bool), bool_(b) {}
  Value(const char* s) : type_(Type::String), str_(s) {}
  Value(std::string s) : type_(Type::String), str_(std::move(s)) {}
  static Value number(double d) {
    Value v;
    v.type_ = Type::Number;
    v.num_ = d;
    return v;
  }
  static Value integer(long long i) { return parsed_number(static_cast<double>(i), true); }
  // A number as read: `is_int` when the literal had no fraction or exponent.
  static Value parsed_number(double d, bool is_int) {
    Value v = number(d);
    v.is_int_ = is_int;
    return v;
  }
  static Value array(std::vector<Value> items = {}) {
    Value v;
    v.type_ = Type::Array;
    v.items_ = std::move(items);
    return v;
  }
  static Value object() {
    Value v;
    v.type_ = Type::Object;
    return v;
  }

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_number() const { return type_ == Type::Number; }
  bool is_int() const { return type_ == Type::Number && is_int_; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }
  // The JSON literal `true` (Python's `x is True`: the number 1 is not true here).
  bool is_true() const { return type_ == Type::Bool && bool_; }

  bool as_bool() const {
    need(Type::Bool, "a boolean");
    return bool_;
  }
  double as_number() const {
    need(Type::Number, "a number");
    return num_;
  }
  const std::string& as_string() const {
    need(Type::String, "a string");
    return str_;
  }
  const std::vector<Value>& as_array() const {
    need(Type::Array, "an array");
    return items_;
  }
  // A number as Python's arithmetic sees it: a bool is the int 0 or 1 (bool subclasses int).
  double as_py_number() const {
    if (type_ == Type::Bool) return bool_ ? 1.0 : 0.0;
    return as_number();
  }
  // Python truthiness: false, 0, "", [], {} and null are falsy.
  bool truthy() const {
    switch (type_) {
      case Type::Null: return false;
      case Type::Bool: return bool_;
      case Type::Number: return num_ != 0.0;
      case Type::String: return !str_.empty();
      case Type::Array: return !items_.empty();
      case Type::Object: return !keys_.empty();
    }
    return false;
  }

  // Objects: keys in insertion order.
  const std::vector<std::string>& keys() const {
    need(Type::Object, "an object");
    return keys_;
  }
  const std::vector<Value>& values() const {
    need(Type::Object, "an object");
    return items_;
  }
  // The member `key`, or nullptr (Python's dict.get).
  const Value* find(std::string_view key) const {
    need(Type::Object, "an object");
    for (std::size_t i = 0; i < keys_.size(); ++i)
      if (keys_[i] == key) return &items_[i];
    return nullptr;
  }
  bool contains(std::string_view key) const { return find(key) != nullptr; }
  // The member `key`; throws like Python's d[key] (KeyError: 'key') when it's missing.
  const Value& at(std::string_view key) const {
    const Value* v = find(key);
    if (!v) throw std::runtime_error("KeyError: '" + std::string(key) + "'");
    return *v;
  }
  // Sets `key` (replacing its value in place if present, as a dict does).
  Value& set(std::string key, Value v) {
    need(Type::Object, "an object");
    for (std::size_t i = 0; i < keys_.size(); ++i)
      if (keys_[i] == key) return items_[i] = std::move(v);
    keys_.push_back(std::move(key));
    items_.push_back(std::move(v));
    return items_.back();
  }
  void push_back(Value v) {
    need(Type::Array, "an array");
    items_.push_back(std::move(v));
  }
  std::size_t size() const {
    if (type_ == Type::Array) return items_.size();
    if (type_ == Type::Object) return keys_.size();
    throw std::runtime_error("JSON: size() of a value that is neither an array nor an object");
  }

 private:
  void need(Type t, const char* what) const {
    if (type_ != t) throw std::runtime_error(std::string("JSON: expected ") + what);
  }
  Type type_ = Type::Null;
  bool bool_ = false;
  bool is_int_ = false;
  double num_ = 0.0;
  std::string str_;
  std::vector<std::string> keys_;  // objects
  std::vector<Value> items_;       // array items, or object values (parallel to keys_)
};

namespace detail {

inline void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out += static_cast<char>(cp);
  } else if (cp < 0x800) {
    out += static_cast<char>(0xC0 | (cp >> 6));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    out += static_cast<char>(0xE0 | (cp >> 12));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (cp >> 18));
    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (cp & 0x3F));
  }
}

class Parser {
 public:
  static constexpr int kMaxDepth = 512;
  explicit Parser(std::string_view s) : s_(s) {}

  Value parse_document() {
    skip_ws();
    Value v = parse_value(0);
    skip_ws();
    if (i_ != s_.size()) fail("extra data after the JSON value");
    return v;
  }

 private:
  [[noreturn]] void fail(const std::string& msg) const {
    throw std::runtime_error("JSON: " + msg + " at offset " + std::to_string(i_));
  }
  bool at_end() const { return i_ >= s_.size(); }
  char peek() const { return at_end() ? '\0' : s_[i_]; }
  void skip_ws() {
    while (!at_end() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
  }
  void expect_literal(std::string_view lit) {
    if (s_.substr(i_, lit.size()) != lit) fail("invalid literal");
    i_ += lit.size();
  }

  Value parse_value(int depth) {
    if (depth > kMaxDepth) fail("nesting too deep");
    if (at_end()) fail("unexpected end of input");
    char c = s_[i_];
    switch (c) {
      case '{': return parse_object(depth);
      case '[': return parse_array(depth);
      case '"': return Value(parse_string());
      case 't': expect_literal("true"); return Value(true);
      case 'f': expect_literal("false"); return Value(false);
      case 'n': expect_literal("null"); return Value();
      default:
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        fail(std::string("unexpected character '") + c + "'");
    }
  }

  Value parse_object(int depth) {
    ++i_;  // '{'
    Value obj = Value::object();
    skip_ws();
    if (peek() == '}') {
      ++i_;
      return obj;
    }
    for (;;) {
      skip_ws();
      if (peek() != '"') fail("expected a string key");
      std::string key = parse_string();
      skip_ws();
      if (peek() != ':') fail("expected ':'");
      ++i_;
      skip_ws();
      obj.set(std::move(key), parse_value(depth + 1));
      skip_ws();
      if (peek() == ',') {
        ++i_;
        continue;
      }
      if (peek() == '}') {
        ++i_;
        return obj;
      }
      fail("expected ',' or '}'");
    }
  }

  Value parse_array(int depth) {
    ++i_;  // '['
    Value arr = Value::array();
    skip_ws();
    if (peek() == ']') {
      ++i_;
      return arr;
    }
    for (;;) {
      skip_ws();
      arr.push_back(parse_value(depth + 1));
      skip_ws();
      if (peek() == ',') {
        ++i_;
        continue;
      }
      if (peek() == ']') {
        ++i_;
        return arr;
      }
      fail("expected ',' or ']'");
    }
  }

  std::uint32_t parse_hex4() {
    if (i_ + 4 > s_.size()) fail("truncated \\u escape");
    std::uint32_t v = 0;
    for (int k = 0; k < 4; ++k) {
      char c = s_[i_++];
      v <<= 4;
      if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
      else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
      else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
      else fail("invalid \\u escape");
    }
    return v;
  }

  std::string parse_string() {
    ++i_;  // '"'
    std::string out;
    for (;;) {
      if (at_end()) fail("unterminated string");
      unsigned char c = static_cast<unsigned char>(s_[i_]);
      if (c == '"') {
        ++i_;
        return out;
      }
      if (c < 0x20) fail("invalid control character in a string");
      if (c != '\\') {
        out += static_cast<char>(c);
        ++i_;
        continue;
      }
      ++i_;
      if (at_end()) fail("unterminated escape");
      char e = s_[i_++];
      switch (e) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          std::uint32_t cp = parse_hex4();
          if (cp >= 0xD800 && cp <= 0xDBFF) {
            if (s_.substr(i_, 2) != "\\u") fail("lone high surrogate");
            i_ += 2;
            std::uint32_t lo = parse_hex4();
            if (lo < 0xDC00 || lo > 0xDFFF) fail("invalid low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
            fail("lone low surrogate");
          }
          append_utf8(out, cp);
          break;
        }
        default: fail("invalid escape");
      }
    }
  }

  Value parse_number() {
    std::size_t start = i_;
    bool integer = true;
    if (peek() == '-') ++i_;
    if (peek() == '0') {
      ++i_;
    } else if (peek() >= '1' && peek() <= '9') {
      while (peek() >= '0' && peek() <= '9') ++i_;
    } else {
      fail("invalid number");
    }
    if (peek() == '.') {
      integer = false;
      ++i_;
      if (!(peek() >= '0' && peek() <= '9')) fail("invalid number");
      while (peek() >= '0' && peek() <= '9') ++i_;
    }
    if (peek() == 'e' || peek() == 'E') {
      integer = false;
      ++i_;
      if (peek() == '+' || peek() == '-') ++i_;
      if (!(peek() >= '0' && peek() <= '9')) fail("invalid number");
      while (peek() >= '0' && peek() <= '9') ++i_;
    }
    double d = 0.0;
    const char* first = s_.data() + start;
    const char* last = s_.data() + i_;
    auto res = std::from_chars(first, last, d);
    if (res.ec != std::errc() || res.ptr != last) fail("number out of range");
    return Value::parsed_number(d, integer);
  }

  std::string_view s_;
  std::size_t i_ = 0;
};

}  // namespace detail

// Parses one JSON document; throws std::runtime_error on anything malformed.
inline Value parse(std::string_view text) { return detail::Parser(text).parse_document(); }

// The file's bytes. A missing file throws Python's FileNotFoundError message.
inline std::string read_file(const std::filesystem::path& path) {
  std::error_code ec;
  if (!std::filesystem::exists(path, ec))
    throw std::runtime_error("[Errno 2] No such file or directory: '" + path.string() + "'");
  if (std::filesystem::is_directory(path, ec))
    throw std::runtime_error("[Errno 21] Is a directory: '" + path.string() + "'");
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open '" + path.string() + "'");
  std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (f.bad()) throw std::runtime_error("cannot read '" + path.string() + "'");
  return data;
}

// Parses the JSON file at `path`; errors name the file.
inline Value parse_file(const std::filesystem::path& path) {
  std::string text = read_file(path);
  try {
    return parse(text);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(path.string() + ": " + e.what());
  }
}

// ---- Python's float formatting, so output and messages match the Python scorer's --------------

// repr(x): the shortest digits that read back as x, fixed notation for 1e-4 <= |x| < 1e16
// ("1.0", "0.0001", "123.4"), else scientific ("1e-05", "1.5e+16"), as CPython's float_repr.
inline std::string repr(double x) {
  if (std::isnan(x)) return "NaN";  // json.dumps' spelling (allow_nan)
  if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
  if (x == 0.0) return std::signbit(x) ? "-0.0" : "0.0";
  char buf[64];
  int p = 1;
  for (; p <= 17; ++p) {
    std::snprintf(buf, sizeof buf, "%.*e", p - 1, x);
    if (std::strtod(buf, nullptr) == x) break;
  }
  // buf: [-]d[.ddd]e[+-]XX
  std::string s(buf);
  bool neg = s[0] == '-';
  if (neg) s.erase(0, 1);
  std::size_t e = s.find('e');
  std::string mant = s.substr(0, e);
  int exp10 = std::atoi(s.c_str() + e + 1);
  std::string digits;
  for (char c : mant)
    if (c != '.') digits += c;
  int decpt = exp10 + 1;  // x = 0.d1d2... * 10^decpt
  std::string out;
  if (decpt > -4 && decpt <= 16) {
    if (decpt <= 0) {
      out = "0." + std::string(static_cast<std::size_t>(-decpt), '0') + digits;
    } else if (static_cast<std::size_t>(decpt) >= digits.size()) {
      out = digits + std::string(static_cast<std::size_t>(decpt) - digits.size(), '0') + ".0";
    } else {
      out = digits.substr(0, static_cast<std::size_t>(decpt)) + "." +
            digits.substr(static_cast<std::size_t>(decpt));
    }
  } else {
    out = digits.substr(0, 1);
    if (digits.size() > 1) out += "." + digits.substr(1);
    int ex = decpt - 1;
    char eb[16];
    std::snprintf(eb, sizeof eb, "e%c%02d", ex < 0 ? '-' : '+', ex < 0 ? -ex : ex);
    out += eb;
  }
  return neg ? "-" + out : out;
}

// Python's f"{x:.{prec}f}" (glibc's printf rounds the exact binary value, half to even, as Python).
inline std::string format_fixed(double x, int prec) {
  if (std::isnan(x)) return "nan";
  if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
  int n = std::snprintf(nullptr, 0, "%.*f", prec, x);
  std::string out(static_cast<std::size_t>(n) + 1, '\0');
  std::snprintf(&out[0], out.size(), "%.*f", prec, x);
  out.resize(static_cast<std::size_t>(n));
  return out;
}

// Python's round(x, ndigits) for a float: the exact binary value rounded to ndigits decimals (half
// to even), read back as the nearest double. NaN and infinities are returned as they are.
inline double py_round(double x, int ndigits) {
  if (!std::isfinite(x)) return x;
  return std::strtod(format_fixed(x, ndigits).c_str(), nullptr);
}

namespace detail {
inline void dump_string(std::string& out, const std::string& s) {
  out += '"';
  std::size_t i = 0;
  auto u_escape = [&out](std::uint32_t u) {
    char b[16];
    std::snprintf(b, sizeof b, "\\u%04x", static_cast<unsigned>(u & 0xFFFFu));
    out += b;
  };
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c >= 0x20 && c < 0x7F) out += static_cast<char>(c);
    else if (c < 0x80) u_escape(c);  // other control characters and DEL
    else {
      // ensure_ascii: a UTF-8 sequence becomes \uXXXX (a surrogate pair above the BMP).
      int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 0;
      if (len == 0 || i + static_cast<std::size_t>(len) > s.size())
        throw std::runtime_error("JSON: invalid UTF-8 in a string");
      std::uint32_t cp = c & (len == 2 ? 0x1F : len == 3 ? 0x0F : 0x07);
      for (int k = 1; k < len; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + static_cast<std::size_t>(k)]);
        if ((cc & 0xC0) != 0x80) throw std::runtime_error("JSON: invalid UTF-8 in a string");
        cp = (cp << 6) | (cc & 0x3F);
      }
      if (cp >= 0x10000) {
        cp -= 0x10000;
        u_escape(0xD800 + (cp >> 10));
        u_escape(0xDC00 + (cp & 0x3FF));
      } else {
        u_escape(cp);
      }
      i += static_cast<std::size_t>(len);
      continue;
    }
    ++i;
  }
  out += '"';
}

inline void dump_value(std::string& out, const Value& v) {
  switch (v.type()) {
    case Value::Type::Null: out += "null"; break;
    case Value::Type::Bool: out += v.as_bool() ? "true" : "false"; break;
    case Value::Type::Number:
      if (v.is_int()) {
        double d = v.as_number();
        if (std::fabs(d) < 9.2e18) out += std::to_string(static_cast<long long>(d));
        else out += format_fixed(d, 0);
      } else {
        out += repr(v.as_number());
      }
      break;
    case Value::Type::String: dump_string(out, v.as_string()); break;
    case Value::Type::Array: {
      out += '[';
      const auto& items = v.as_array();
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (i) out += ", ";
        dump_value(out, items[i]);
      }
      out += ']';
      break;
    }
    case Value::Type::Object: {
      out += '{';
      const auto& keys = v.keys();
      const auto& vals = v.values();
      for (std::size_t i = 0; i < keys.size(); ++i) {
        if (i) out += ", ";
        dump_string(out, keys[i]);
        out += ": ";
        dump_value(out, vals[i]);
      }
      out += '}';
      break;
    }
  }
}
}  // namespace detail

// json.dumps(v) with Python's defaults.
inline std::string dump(const Value& v) {
  std::string out;
  detail::dump_value(out, v);
  return out;
}

// Python's repr() of a JSON value, for error messages that quote one (f"{x!r}").
inline std::string py_repr(const Value* v) {
  if (!v || v->is_null()) return "None";
  if (v->is_bool()) return v->as_bool() ? "True" : "False";
  if (v->is_string()) {
    const std::string& s = v->as_string();
    char q = (s.find('\'') != std::string::npos && s.find('"') == std::string::npos) ? '"' : '\'';
    std::string out(1, q);
    for (unsigned char c : s) {
      if (c == static_cast<unsigned char>(q) || c == '\\') {
        out += '\\';
        out += static_cast<char>(c);
      } else if (c == '\n') out += "\\n";
      else if (c == '\r') out += "\\r";
      else if (c == '\t') out += "\\t";
      else if (c < 0x20 || c == 0x7F) {
        char b[16];
        std::snprintf(b, sizeof b, "\\x%02x", static_cast<unsigned>(c));
        out += b;
      } else out += static_cast<char>(c);
    }
    return out + q;
  }
  return dump(*v);
}

}  // namespace json
}  // namespace blinky_scoring
