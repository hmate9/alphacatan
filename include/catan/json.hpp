#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace catan_ai {

class JsonValue {
 public:
  using Array = std::vector<JsonValue>;
  using Object = std::map<std::string, JsonValue>;
  using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;

  JsonValue();
  JsonValue(std::nullptr_t);
  JsonValue(bool value);
  JsonValue(double value);
  JsonValue(int value);
  JsonValue(const char* value);
  JsonValue(std::string value);
  JsonValue(Array value);
  JsonValue(Object value);

  const Storage& storage() const;
  std::string Dump() const;

 private:
  Storage storage_;
};

std::optional<JsonValue> ParseJson(const std::string& text);

// Typed views of a value; throw std::runtime_error("<context> must be an
// object/array") on a type mismatch.
const JsonValue::Object& JsonObjectAt(const JsonValue& value, std::string_view context);
const JsonValue::Array& JsonArrayAt(const JsonValue& value, std::string_view context);

// Field lookups with defaults (missing keys return the fallback).
double JsonNumber(const JsonValue::Object& object, const std::string& key, double fallback);
std::string JsonString(const JsonValue::Object& object, const std::string& key, const std::string& fallback);
bool JsonBool(const JsonValue::Object& object, const std::string& key, bool fallback);

std::string ReadTextFile(const std::string& path);
// Writes atomically (temporary file + rename).
void WriteTextFile(const std::string& path, const std::string& text);

}  // namespace catan_ai
