#pragma once

#include <set>
#include <stdexcept>
#include <string>
#include <yaml-cpp/yaml.h>

namespace attention
{
namespace config
{

/**
 * Read a scalar YAML param if present, else keep the default. The shared
 * optional-key idiom for factories and loaders.
 */
template <typename T>
void read_param(const YAML::Node& params, const char* key, T& value)
{
  if (params && params[key])
  {
    value = params[key].as<T>();
  }
}

/**
 * A config section may carry only the `known` keys; anything else is a typo,
 * which must not pass silently (it would quietly keep the default). An absent
 * or empty section is fine. `where` names the section in the error.
 * @throws std::runtime_error on an unknown key, or if the section is no mapping
 */
inline void reject_unknown_keys(const YAML::Node& node, const std::set<std::string>& known, const std::string& where)
{
  if (!node || node.IsNull())
  {
    return;
  }
  if (!node.IsMap())
  {
    throw std::runtime_error(where + ": expected a mapping");
  }
  for (const auto& entry : node)
  {
    const std::string key = entry.first.as<std::string>();
    if (known.count(key) == 0)
    {
      std::string list;
      for (const auto& k : known)
      {
        list += (list.empty() ? "" : ", ") + k;
      }
      throw std::runtime_error(where + ": unknown key '" + key + "' (known: " + list + ")");
    }
  }
}

} // namespace config
} // namespace attention
