#include "attention/io/provenance.h"

#include "attention/util/sha256.h"
#include <cstdio>
#include <cstdlib>
#include <opencv2/core/version.hpp>
#include <sstream>

namespace attention
{
namespace io
{

namespace
{

std::vector<std::string>& stored_command_line()
{
  static std::vector<std::string> args;
  return args;
}

std::string compiler()
{
#if defined(__clang__)
  return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
  return std::string("gcc ") + __VERSION__;
#elif defined(_MSC_VER)
  return "msvc " + std::to_string(_MSC_VER);
#else
  return "unknown";
#endif
}

} // namespace

std::string json_escape(const std::string& text)
{
  std::string out;
  out.reserve(text.size() + 8);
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
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (static_cast<unsigned char>(c) < 0x20)
      {
        char buffer[8];
        std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
        out += buffer;
      }
      else
      {
        out += c;
      }
    }
  }
  return out;
}

void set_command_line(int argc, const char* const* argv)
{
  const char* home_env = std::getenv("HOME");
  const std::string home = home_env != nullptr ? home_env : "";
  std::vector<std::string>& args = stored_command_line();
  args.clear();
  for (int i = 0; i < argc; ++i)
  {
    std::string arg = argv[i];
    // Only a whole leading path component counts: /home/ann must not shorten /home/anna/x.
    if (home.size() > 1 && arg.compare(0, home.size(), home) == 0 &&
        (arg.size() == home.size() || arg[home.size()] == '/'))
    {
      arg = "~" + arg.substr(home.size());
    }
    args.push_back(arg);
  }
}

const std::vector<std::string>& command_line()
{
  return stored_command_line();
}

std::string build_json()
{
  std::ostringstream out;
  out << "{\"git\": {\"revision\": \"" << json_escape(build_git_revision())
      << "\", \"dirty\": " << (build_git_dirty() ? "true" : "false") << "}, \"build\": {\"type\": \""
      << json_escape(build_type()) << "\", \"compiler\": \"" << json_escape(compiler()) << "\", \"opencv\": \""
      << CV_VERSION << "\"}}";
  return out.str();
}

std::string provenance_json(const std::string& resolved_config, const unsigned* seed, const std::string& indent)
{
  const std::string in = indent + "  ";
  // The two keys of build_json(), on lines of their own.
  std::ostringstream out;
  out << "{\n";
  out << in << "\"git\": {\"revision\": \"" << json_escape(build_git_revision())
      << "\", \"dirty\": " << (build_git_dirty() ? "true" : "false") << "},\n";
  out << in << "\"build\": {\"type\": \"" << json_escape(build_type()) << "\", \"compiler\": \""
      << json_escape(compiler()) << "\", \"opencv\": \"" << CV_VERSION << "\"},\n";
  out << in << "\"command_line\": [";
  const std::vector<std::string>& args = command_line();
  for (size_t i = 0; i < args.size(); ++i)
  {
    out << (i > 0 ? ", " : "") << "\"" << json_escape(args[i]) << "\"";
  }
  out << "],\n";
  out << in << "\"seed\": " << (seed != nullptr ? std::to_string(*seed) : std::string("null")) << ",\n";
  out << in << "\"config\": {\"sha256\": \"" << util::sha256_hex(resolved_config) << "\", \"resolved\": \""
      << json_escape(resolved_config) << "\"}\n";
  out << indent << "}";
  return out.str();
}

} // namespace io
} // namespace attention
