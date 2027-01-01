#include "attention/config/canonical_yaml.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace attention
{
namespace config
{

namespace
{

// A value without a fraction is written as an integer while a double still
// holds every integer exactly; above that the %g form is the shorter one.
const double kExactIntegerLimit = 1e15;

std::string integral_text(double value)
{
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.0f", value);
  return std::string(buffer) == "-0" ? "0" : buffer;
}

// Decimal numbers only (123, -1.5, .5, 2e-3). Hexadecimal, octal-looking and
// the YAML specials (.inf, .nan) are left as the file spells them.
bool looks_like_number(const std::string& text)
{
  if (text.empty() || text.find_first_not_of("0123456789+-.eE") != std::string::npos ||
      text.find_first_of("0123456789") == std::string::npos)
  {
    return false;
  }
  const size_t first_digit = text.find_first_of("0123456789");
  if (text[first_digit] == '0' && first_digit + 1 < text.size() &&
      std::isdigit(static_cast<unsigned char>(text[first_digit + 1])) != 0)
  {
    return false; // 007: not a spelling this code should reinterpret
  }
  errno = 0;
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  return errno == 0 && end == text.c_str() + text.size() && std::isfinite(value);
}

// Plain scalars that YAML would read as something other than the string.
bool reads_as_non_string(const std::string& text)
{
  static const char* words[] = {"null",  "Null", "NULL", "~",    "true", "True",  "TRUE", "false", "False",
                                "FALSE", "yes",  "Yes",  "YES",  "no",   "No",    "NO",   "on",    "On",
                                "ON",    "off",  "Off",  "OFF",  "y",    "Y",     "n",    "N",     ".inf",
                                ".Inf",  ".INF", ".nan", ".NaN", ".NAN", "-.inf", "+.inf"};
  return std::find(std::begin(words), std::end(words), text) != std::end(words) || looks_like_number(text);
}

bool is_simple_word(const std::string& text)
{
  if (text.empty() || text[0] == '-' || text[0] == '.')
  {
    return false;
  }
  for (const char c : text)
  {
    if (std::isalnum(static_cast<unsigned char>(c)) == 0 && c != '_' && c != '-' && c != '.' && c != '/')
    {
      return false;
    }
  }
  return true;
}

std::string quoted(const std::string& text)
{
  std::string out = "\"";
  for (const char c : text)
  {
    switch (c)
    {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      out += c;
    }
  }
  return out + "\"";
}

// A scalar of a free-form section. The section's reader decides the type
// (read_param<T>), so the text only has to read back to the same value: a
// quoted scalar stays a quoted string, a number is respelled, anything else is
// kept as written.
std::string canonical_scalar(const YAML::Node& node)
{
  const std::string text = node.Scalar();
  if (node.Tag() == "!") // yaml-cpp's tag of a quoted scalar
  {
    return quoted(text);
  }
  if (looks_like_number(text))
  {
    return canonical_number(std::strtod(text.c_str(), nullptr));
  }
  if (text.empty())
  {
    return "null";
  }
  return reads_as_non_string(text) || is_simple_word(text) ? text : quoted(text);
}

std::vector<std::string> sorted_keys(const YAML::Node& map)
{
  std::vector<std::string> keys;
  for (const auto& entry : map)
  {
    keys.push_back(entry.first.as<std::string>());
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

// Anything below a sequence is written in flow style: sequences in parameter
// sections are short lists of numbers or names.
std::string flow(const YAML::Node& node)
{
  if (node.IsSequence())
  {
    std::string out = "[";
    for (size_t i = 0; i < node.size(); ++i)
    {
      out += (i > 0 ? ", " : "") + flow(node[i]);
    }
    return out + "]";
  }
  if (node.IsMap())
  {
    std::string out = "{";
    bool first = true;
    for (const auto& key : sorted_keys(node))
    {
      out += (first ? "" : ", ") + canonical_string(key) + ": " + flow(node[key]);
      first = false;
    }
    return out + "}";
  }
  return node.IsNull() ? "null" : canonical_scalar(node);
}

} // namespace

std::string canonical_number(double value)
{
  if (!std::isfinite(value))
  {
    return "null"; // as the JSON writers do (io::json_number): never nan or inf in an output
  }
  if (value == std::floor(value) && std::fabs(value) < kExactIntegerLimit)
  {
    return integral_text(value);
  }
  char buffer[40];
  for (int precision = 1; precision <= 17; ++precision)
  {
    std::snprintf(buffer, sizeof(buffer), "%.*g", precision, value);
    if (std::strtod(buffer, nullptr) == value)
    {
      break;
    }
  }
  return buffer;
}

std::string canonical_number(float value)
{
  if (!std::isfinite(value))
  {
    return "null"; // as the JSON writers do (io::json_number): never nan or inf in an output
  }
  if (value == std::floor(value) && std::fabs(value) < kExactIntegerLimit)
  {
    return integral_text(value);
  }
  // Shortest text that reads back to this *float*: 0.35f is "0.35", not the
  // 0.3499999940395355 its promotion to double would need.
  char buffer[40];
  for (int precision = 1; precision <= 9; ++precision)
  {
    std::snprintf(buffer, sizeof(buffer), "%.*g", precision, static_cast<double>(value));
    if (std::strtof(buffer, nullptr) == value)
    {
      break;
    }
  }
  return buffer;
}

std::string canonical_string(const std::string& text)
{
  return is_simple_word(text) && !reads_as_non_string(text) ? text : quoted(text);
}

void CanonicalYaml::line(const std::string& key, const std::string& value)
{
  text_ += std::string(2 * static_cast<size_t>(depth_), ' ') + canonical_string(key) + ":" +
           (value.empty() ? "" : " " + value) + "\n";
}

void CanonicalYaml::open(const std::string& key)
{
  line(key, "");
  ++depth_;
}

void CanonicalYaml::close()
{
  if (depth_ == 0)
  {
    throw std::logic_error("CanonicalYaml::close without open");
  }
  --depth_;
}

void CanonicalYaml::put(const std::string& key, bool value)
{
  line(key, value ? "true" : "false");
}

void CanonicalYaml::put(const std::string& key, int value)
{
  line(key, std::to_string(value));
}

void CanonicalYaml::put(const std::string& key, float value)
{
  line(key, canonical_number(value));
}

void CanonicalYaml::put(const std::string& key, double value)
{
  line(key, canonical_number(value));
}

void CanonicalYaml::put(const std::string& key, const std::string& value)
{
  line(key, canonical_string(value));
}

void CanonicalYaml::put(const std::string& key, const char* value)
{
  put(key, std::string(value));
}

void CanonicalYaml::put(const std::string& key, const std::vector<std::string>& values)
{
  std::string list = "[";
  for (size_t i = 0; i < values.size(); ++i)
  {
    list += (i > 0 ? ", " : "") + canonical_string(values[i]);
  }
  line(key, list + "]");
}

void CanonicalYaml::node(const std::string& key, const YAML::Node& value)
{
  if (value.IsMap() && value.size() > 0)
  {
    open(key);
    for (const auto& child : sorted_keys(value))
    {
      node(child, value[child]);
    }
    close();
    return;
  }
  line(key, flow(value));
}

void CanonicalYaml::put_yaml(const std::string& key, const std::string& yaml_text)
{
  if (yaml_text.empty())
  {
    return;
  }
  const YAML::Node parsed = YAML::Load(yaml_text);
  if (parsed.IsNull() || (parsed.IsMap() && parsed.size() == 0))
  {
    return;
  }
  node(key, parsed);
}

void CanonicalYaml::append(const std::string& canonical_text)
{
  size_t start = 0;
  while (start < canonical_text.size())
  {
    size_t end = canonical_text.find('\n', start);
    if (end == std::string::npos)
    {
      end = canonical_text.size();
    }
    text_ += std::string(2 * static_cast<size_t>(depth_), ' ') + canonical_text.substr(start, end - start) + "\n";
    start = end + 1;
  }
}

} // namespace config
} // namespace attention
