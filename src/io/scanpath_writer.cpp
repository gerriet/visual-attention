#include "attention/io/scanpath_writer.h"
#include "attention/io/json_number.h"
#include "attention/io/provenance.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace fs = std::filesystem;

namespace attention
{
namespace io
{

namespace
{
std::string escape_json(const std::string& s)
{
  std::string out;
  out.reserve(s.size());
  for (char c : s)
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
  return out;
}

std::string format_float(float value)
{
  return json_number(value);
}
} // namespace

void ScanpathWriter::write_shadow(const system::AttentionSystem& sys, const system::AttentionSystem::ShadowRun& shadow,
                                  const std::string& json_path)
{
  fs::path json_file(json_path);
  if (json_file.has_parent_path())
  {
    fs::create_directories(json_file.parent_path());
  }
  std::ofstream out(json_path);
  if (!out)
  {
    throw std::runtime_error("ScanpathWriter: failed to open for writing: " + json_path);
  }
  // The shadow's own configuration: the run's, with this behavior and its
  // inhibition parameters in place of the main one's.
  system::AttentionSystem::Config shadow_config = sys.config();
  shadow_config.behavior = shadow.behavior->name();
  shadow_config.ior_params = shadow.ior_params;
  const unsigned seed = sys.config().random_seed;
  out << "{\n  \"schema\": \"attention-scanpath/v1\",\n  \"generator\": {\"name\": \"attention-framework\", "
      << "\"behavior\": \"" << escape_json(shadow.behavior->name()) << "\", \"shadow\": \"" << escape_json(shadow.tag)
      << "\"},\n  \"provenance\": " << provenance_json(system::AttentionSystem::config_yaml(shadow_config), &seed, "  ")
      << ",\n  \"frames\": " << sys.frame_index() << ",\n  \"scanpath\": [\n";
  const auto& scanpath = shadow.scanpath;
  for (size_t i = 0; i < scanpath.size(); ++i)
  {
    const auto& f = scanpath[i];
    out << "    {\"frame\": " << f.frame << ", \"label\": " << f.label << ", \"x\": " << f.location.x
        << ", \"y\": " << f.location.y << ", \"saliency\": " << format_float(f.saliency) << ", \"bbox\": [" << f.bbox.x
        << ", " << f.bbox.y << ", " << f.bbox.width << ", " << f.bbox.height << "]}"
        << (i + 1 < scanpath.size() ? "," : "") << "\n";
  }
  out << "  ]\n}\n";
}

void ScanpathWriter::write(const system::AttentionSystem& sys, const std::string& json_path)
{
  fs::path json_file(json_path);
  if (json_file.has_parent_path())
  {
    fs::create_directories(json_file.parent_path());
  }

  std::ofstream out(json_path);
  if (!out)
  {
    throw std::runtime_error("ScanpathWriter: failed to open for writing: " + json_path);
  }

  const auto& scanpath = sys.scanpath();
  const auto& objects = sys.active_files();

  out << "{\n";
  out << "  \"schema\": \"attention-scanpath/v1\",\n";
  out << "  \"generator\": {\n";
  out << "    \"name\": \"attention-framework\",\n";
  out << "    \"behavior\": \"" << escape_json(sys.config().behavior) << "\"\n";
  out << "  },\n";
  const unsigned seed = sys.config().random_seed;
  out << "  \"provenance\": " << provenance_json(system::AttentionSystem::config_yaml(sys.config()), &seed, "  ")
      << ",\n";
  out << "  \"frames\": " << sys.frame_index() << ",\n";

  // The scanpath: one focus per frame that produced one, in temporal order.
  out << "  \"scanpath\": [\n";
  for (size_t i = 0; i < scanpath.size(); ++i)
  {
    const auto& f = scanpath[i];
    out << "    {\"frame\": " << f.frame << ", \"label\": " << f.label << ", \"x\": " << f.location.x
        << ", \"y\": " << f.location.y << ", \"saliency\": " << format_float(f.saliency) << ", \"bbox\": [" << f.bbox.x
        << ", " << f.bbox.y << ", " << f.bbox.width << ", " << f.bbox.height << "]}";
    if (i + 1 < scanpath.size())
    {
      out << ",";
    }
    out << "\n";
  }
  out << "  ],\n";

  // Final active object files (the symbolic world model at stream end).
  // `labels` (the accumulated semantic identity, M13) is additive and only
  // present once an object has been inspected by a recognition processor.
  out << "  \"objects\": [\n";
  for (size_t i = 0; i < objects.size(); ++i)
  {
    const auto& o = objects[i];
    out << "    {\"label\": " << o.label << ", \"x\": " << o.centroid.x << ", \"y\": " << o.centroid.y
        << ", \"size\": " << o.size << ", \"saliency\": " << format_float(o.saliency)
        << ", \"avg_saliency\": " << format_float(o.avg_saliency) << ", \"created_frame\": " << o.created_frame
        << ", \"last_selected_frame\": " << o.last_selected_frame;
    if (o.labels.inspections > 0)
    {
      out << ", \"labels\": {\"best\": \"" << escape_json(o.labels.best_label())
          << "\", \"confidence\": " << format_float(o.labels.best_confidence())
          << ", \"votes\": " << o.labels.best_count() << ", \"inspections\": " << o.labels.inspections << "}";
    }
    // With a label posterior (attention_system.belief): what the file claims
    // at stream end, with its probability, and the probability of "no object".
    const system::LabelBelief::Params& belief = sys.config().object_store.belief;
    if (belief.enabled)
    {
      const std::string claimed = o.belief.claimed(belief);
      out << ", \"version\": " << o.version << ", \"belief\": {\"claim\": ";
      if (claimed.empty())
      {
        out << "null";
      }
      else
      {
        out << "\"" << escape_json(claimed)
            << "\", \"probability\": " << format_float(static_cast<float>(o.belief.probability(belief, claimed)));
      }
      out << ", \"none\": " << format_float(static_cast<float>(o.belief.probability_none(belief))) << "}";
    }
    out << "}";
    if (i + 1 < objects.size())
    {
      out << ",";
    }
    out << "\n";
  }
  out << "  ]";

  // Processor annotations + compute accounting (M13, additive): emitted only
  // when recognition processors ran. One flat annotation list, frame-stamped;
  // detection boxes are in image coordinates; object -1 = whole-frame run.
  const auto& annotations = sys.annotations();
  if (!annotations.empty())
  {
    out << ",\n  \"annotations\": [\n";
    for (size_t i = 0; i < annotations.size(); ++i)
    {
      const auto& a = annotations[i];
      out << "    {\"frame\": " << a.frame << ", \"object\": " << a.object_label << ", \"processor\": \""
          << escape_json(a.processor) << "\", \"class\": \"" << escape_json(a.class_label)
          << "\", \"confidence\": " << format_float(a.confidence) << ", \"pixels\": " << a.pixels
          << ", \"ms\": " << format_float(static_cast<float>(a.ms));
      if (a.roi.area() > 0)
      {
        out << ", \"roi\": [" << a.roi.x << ", " << a.roi.y << ", " << a.roi.width << ", " << a.roi.height << "]";
      }
      // With a label posterior: the version of the file the request was made for.
      if (sys.config().object_store.belief.enabled && a.object_label >= 0 && a.object_version >= 0)
      {
        out << ", \"version\": " << a.object_version;
      }
      out << ", \"detections\": [";
      for (size_t d = 0; d < a.detections.size(); ++d)
      {
        const auto& det = a.detections[d];
        out << (d > 0 ? ", " : "") << "{\"box\": [" << det.box.x << ", " << det.box.y << ", " << det.box.width << ", "
            << det.box.height << "], \"confidence\": " << format_float(det.confidence) << ", \"label\": \""
            << escape_json(det.label) << "\"}";
      }
      out << "]}";
      if (i + 1 < annotations.size())
      {
        out << ",";
      }
      out << "\n";
    }
    out << "  ]";
  }
  const auto& stats = sys.processor_stats();
  if (!stats.empty() || !sys.config().processors.empty())
  {
    out << ",\n  \"processing\": {\"processors\": [";
    bool first = true;
    for (const auto& entry : stats)
    {
      out << (first ? "" : ", ") << "{\"name\": \"" << escape_json(entry.first)
          << "\", \"calls\": " << entry.second.calls << ", \"pixels\": " << entry.second.pixels
          << ", \"ms\": " << format_float(static_cast<float>(entry.second.ms)) << "}";
      first = false;
    }
    // Honest cost accounting (H2 controls): detector vs everything else the arm needs.
    const auto& cost = sys.cost();
    const char* controller = system::AttentionSystem::controller_name(sys.config().controller);
    out << "], \"controller\": \"" << controller << "\", \"frames\": " << cost.frames
        << ", \"frame_pixels\": " << cost.frame_pixels << ", \"detector_calls\": " << cost.detector_calls
        << ", \"detector_pixels\": " << cost.detector_pixels
        << ", \"detector_ms\": " << format_float(static_cast<float>(cost.detector_ms))
        << ", \"controller_ms\": " << format_float(static_cast<float>(cost.controller_ms))
        << ", \"total_ms\": " << format_float(static_cast<float>(cost.total_ms())) << "}";
  }
  out << "\n}\n";

  if (!out.good())
  {
    throw std::runtime_error("ScanpathWriter: error while writing: " + json_path);
  }
}

} // namespace io
} // namespace attention
