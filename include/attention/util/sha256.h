#pragma once

#include <string>

namespace attention
{
namespace util
{

/**
 * SHA-256 of `data` as 64 lowercase hex digits (FIPS 180-4). Used to name a
 * resolved configuration, so that two runs can be told apart or matched by one
 * short string, and checked from outside with `shasum -a 256`.
 */
std::string sha256_hex(const std::string& data);

} // namespace util
} // namespace attention
