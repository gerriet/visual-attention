#pragma once

#include <string>
#include <vector>

namespace YAML
{
class Node;
}

namespace attention
{
namespace config
{

/**
 * Builds the canonical YAML text of a resolved configuration: the text
 * `--print-config` prints, that loads again as a profile, and whose SHA-256 is
 * the config hash in every output's provenance block.
 *
 * Canonical means that one configuration has one text, on every platform and
 * with every yaml-cpp version, so the text is written here by hand and not by
 * YAML::Emitter:
 *  - keys are written in the order of the put() calls, which is fixed in code;
 *  - a number is written in its shortest form that reads back to the same
 *    value, an integral one without a fraction (0.35, 1, 1e-05);
 *  - a string is plain when it is a simple word, double-quoted otherwise;
 *  - free-form parameter sections (a feature's `params`, `selection_params`)
 *    are written with their keys sorted and their numbers respelled the same
 *    way, so `alpha: 0.50` and `alpha: 0.5` are one configuration.
 */
class CanonicalYaml
{
 public:
  /// Start a nested mapping `key:`; every put() until close() goes inside it.
  void open(const std::string& key);
  void close();

  void put(const std::string& key, bool value);
  void put(const std::string& key, int value);
  void put(const std::string& key, float value);
  void put(const std::string& key, double value);
  void put(const std::string& key, const std::string& value);
  void put(const std::string& key, const char* value);
  /// A sequence of strings in flow style: `key: [a, b]`.
  void put(const std::string& key, const std::vector<std::string>& values);
  /// A free-form section given as YAML text. Nothing is written when the text
  /// is empty or holds no keys.
  void put_yaml(const std::string& key, const std::string& yaml_text);
  /// Already canonical lines at the current depth (another builder's str()).
  void append(const std::string& canonical_text);

  const std::string& str() const { return text_; }

 private:
  void line(const std::string& key, const std::string& value);
  void node(const std::string& key, const YAML::Node& value);

  std::string text_;
  int depth_ = 0;
};

/// Shortest decimal text that reads back to exactly `value`. A value that is
/// not finite is written as null: it marks a broken configuration and does not
/// load again.
std::string canonical_number(float value);
std::string canonical_number(double value);
/// `text` as a YAML scalar that reads back as the same string.
std::string canonical_string(const std::string& text);

} // namespace config
} // namespace attention
