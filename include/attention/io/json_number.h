#pragma once

#include <cmath>
#include <sstream>
#include <string>

namespace attention
{
namespace io
{

/**
 * A number as a JSON token. `nan` and `inf` are not valid JSON, and a single
 * one (a degenerate confidence, an empty-region mean) made a whole result,
 * scanpath or trace unreadable for every strict parser; they become `null`,
 * which the Python readers see as a missing value rather than a crash.
 * Six significant digits, as the writers always used.
 */
inline std::string json_number(double value)
{
  if (!std::isfinite(value))
  {
    return "null";
  }
  std::ostringstream oss;
  oss.precision(6);
  oss << value;
  return oss.str();
}

} // namespace io
} // namespace attention
