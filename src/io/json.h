// SPDX-License-Identifier: Apache-2.0
// Minimal JSON reader/writer for host-side metadata (safetensors headers, index files, config.json,
// tokenizer_config.json, test fixtures). Not a general-purpose library: numbers are kept as int64
// when they are integral and fit, else as double; object member order is preserved; duplicate keys
// keep the last value for lookups.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace crocinfer::json {

class Value {
 public:
  enum class Type { Null, Bool, Int, Double, String, Array, Object };

  Value() = default;
  static Value make_bool(bool b);
  static Value make_int(int64_t v);
  static Value make_double(double v);
  static Value make_string(std::string s);
  static Value make_array();
  static Value make_object();

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_bool() const { return type_ == Type::Bool; }
  bool is_int() const { return type_ == Type::Int; }
  bool is_number() const { return type_ == Type::Int || type_ == Type::Double; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }

  // Typed accessors throw std::runtime_error on a type mismatch.
  bool as_bool() const;
  int64_t as_int() const;
  double as_double() const;
  const std::string& as_string() const;
  const std::vector<Value>& as_array() const;
  std::vector<Value>& as_array();
  const std::vector<std::pair<std::string, Value>>& as_object() const;

  // Object lookup: nullptr when absent (or not an object).
  const Value* find(std::string_view key) const;
  // Object lookup that throws when absent.
  const Value& at(std::string_view key) const;
  const Value& operator[](size_t i) const { return as_array().at(i); }
  size_t size() const;

  // Builders.
  void push_back(Value v);
  void set(std::string key, Value v);

 private:
  Type type_ = Type::Null;
  bool b_ = false;
  int64_t i_ = 0;
  double d_ = 0.0;
  std::string s_;
  std::vector<Value> a_;
  std::vector<std::pair<std::string, Value>> o_;
};

// Parses a complete document (trailing whitespace allowed). Throws std::runtime_error with the byte
// offset on malformed input.
Value parse(std::string_view text);

// Serialises compactly. Non-ASCII UTF-8 is written as is (like Python's ensure_ascii=False).
std::string dump(const Value& v);
// Escapes a string as a JSON string literal (with quotes).
std::string quote(std::string_view s);

}  // namespace crocinfer::json
