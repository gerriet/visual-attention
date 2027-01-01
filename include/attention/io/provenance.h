#pragma once

#include <string>
#include <vector>

namespace attention
{
namespace io
{

// The build the binary comes from. Defined in build_info.cpp, which
// cmake/build_info.cmake regenerates at every build.
const char* build_git_revision(); ///< full commit hash, or "unknown" outside a checkout
bool build_git_dirty();           ///< tracked files differed from that commit at build time
const char* build_type();         ///< CMAKE_BUILD_TYPE

/**
 * Record the command line of this process, once, at the start of main() and
 * before anything is written. Every writer copies it into the provenance block
 * of its output. Not synchronised: call it before any other thread exists.
 *
 * An argument that starts with the user's home directory is stored with "~" in
 * its place, so that an output can be shared without the account name. A
 * library user that never calls this gets an empty command line in its
 * outputs.
 */
void set_command_line(int argc, const char* const* argv);
const std::vector<std::string>& command_line();

/**
 * The build as one JSON object on one line, which `attention --version`
 * prints and provenance_json() embeds:
 *   {"git": {"revision": "...", "dirty": false},
 *    "build": {"type": "Release", "compiler": "...", "opencv": "4.x.y"}}
 */
std::string build_json();

/**
 * The "provenance" JSON object every output carries: what built the binary,
 * how it was called, and the configuration it resolved to.
 *
 *   {"git": {"revision": "...", "dirty": false},
 *    "build": {"type": "Release", "compiler": "...", "opencv": "4.x.y"},
 *    "command_line": ["attention", "--attend", ...],
 *    "seed": 0,
 *    "config": {"sha256": "...", "resolved": "pipeline:\n  fusion: ..."}}
 *
 * @param resolved_config the canonical YAML text of the configuration the run
 *        used (config::pipeline_yaml, AttentionSystem::config_yaml); its
 *        SHA-256 is the "config hash". The hash covers exactly this text, so
 *        `attention ... --print-config | shasum -a 256` gives the same value.
 * @param seed the run's seed where the mode has one (--attend, --live), else
 *        nullptr: the key is then written as null.
 * @param indent the indentation of the line the object starts on; nested lines
 *        are indented two more spaces.
 * @return the object's text, starting with "{" and ending with "}" without a
 *         trailing newline.
 */
std::string provenance_json(const std::string& resolved_config, const unsigned* seed, const std::string& indent);

/// Escape a string for a JSON string literal (without the surrounding quotes).
std::string json_escape(const std::string& text);

} // namespace io
} // namespace attention
