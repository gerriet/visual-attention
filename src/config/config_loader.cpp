#include "attention/config/config_loader.h"
#include "attention/config/canonical_yaml.h"
#include "attention/config/yaml_reader.h"
#include "attention/features/feature_registry.h"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace attention
{
namespace config
{

ConfigLoader::Config ConfigLoader::load(const std::string& yaml_path)
{
  std::ifstream file(yaml_path);
  if (!file)
  {
    // The wording yaml-cpp's LoadFile used, which callers and tests know.
    throw std::runtime_error("Failed to load config from '" + yaml_path + "': bad file: " + yaml_path);
  }
  std::ostringstream text;
  text << file.rdbuf();
  return parse(text.str(), yaml_path);
}

ConfigLoader::Config ConfigLoader::parse(const std::string& yaml_text, const std::string& origin)
{
  try
  {
    YAML::Node yaml = YAML::Load(yaml_text);
    Config config = create_default();
    reject_unknown_keys(yaml, {"input", "pipeline", "features", "peaks", "priority", "output", "attention_system"},
                        "config");
    if (yaml.IsMap())
    {
      for (const auto& section : yaml)
      {
        const std::string name = section.first.as<std::string>();
        config.given.insert(name);
        if (section.second.IsMap())
        {
          for (const auto& entry : section.second)
          {
            config.given.insert(name + "." + entry.first.as<std::string>());
          }
        }
      }
    }

    // Load input configuration
    if (yaml["input"])
    {
      reject_unknown_keys(yaml["input"], {"image"}, "input");
      if (yaml["input"]["image"])
      {
        config.input_image = yaml["input"]["image"].as<std::string>();
      }
    }

    // Load pipeline strategy selection
    if (yaml["pipeline"])
    {
      load_pipeline(yaml["pipeline"], config.pipeline);
    }

    // Load feature set (overrides/extends the default set)
    if (yaml["features"])
    {
      load_features(yaml["features"], config.pipeline);
    }

    // Load peak detection parameters
    if (yaml["peaks"])
    {
      load_peaks(yaml["peaks"], config.pipeline);
    }

    // Load priority-map channels (M17); absent = pure bottom-up (thesis map)
    if (yaml["priority"])
    {
      load_priority(yaml["priority"], config.pipeline.priority);
      load_top_down_weights(yaml["priority"], config.pipeline.top_down_weights);
    }

    // Load output configuration
    if (yaml["output"])
    {
      load_output(yaml["output"], config);
    }

    // Second-stage section, kept raw for the system module (M19)
    if (yaml["attention_system"])
    {
      config.attention_system_yaml = YAML::Dump(yaml["attention_system"]);
    }

    return config;
  }
  catch (const YAML::Exception& e)
  {
    throw std::runtime_error("Failed to load config from '" + origin + "': " + e.what());
  }
}

ConfigLoader::Config ConfigLoader::create_default()
{
  Config config;
  config.input_image = "";
  config.pipeline = pipeline::PipelineConfig();
  config.save_features = true;
  config.save_saliency = true;
  config.output_dir = "results/";
  config.display = false;
  return config;
}

void ConfigLoader::load_top_down_weights(const YAML::Node& node, fusion::TopDownWeightConfig& config)
{
  // Lives under `priority:` beside the M17 channels, since both answer "what
  // does the task want" — but it is a separate struct because it acts on the
  // feature maps rather than on the fused map.
  if (node["top_down_factor"])
  {
    config.factor = node["top_down_factor"].as<float>();
  }
  if (node["top_down_weights"] && node["top_down_weights"].IsMap())
  {
    for (const auto& entry : node["top_down_weights"])
    {
      config.weights[entry.first.as<std::string>()] = entry.second.as<float>();
    }
  }
}

void ConfigLoader::load_priority(const YAML::Node& node, fusion::PriorityConfig& config)
{
  // The whole section, including the two keys load_top_down_weights() reads
  reject_unknown_keys(node,
                      {"top_down_weight", "top_down_map", "target_color", "target_color_sigma", "object_value_weight",
                       "location_history_weight", "location_history_decay", "location_history_radius",
                       "object_value_per_selection", "object_value_decay", "top_down_factor", "top_down_weights"},
                      "priority");
  if (node["top_down_weight"])
  {
    config.top_down_weight = node["top_down_weight"].as<float>();
  }
  if (node["top_down_map"])
  {
    config.top_down_map_path = node["top_down_map"].as<std::string>();
  }
  if (node["target_color"])
  {
    config.target_color = node["target_color"].as<std::string>();
  }
  if (node["target_color_sigma"])
  {
    config.target_color_sigma = node["target_color_sigma"].as<float>();
  }
  if (node["object_value_weight"])
  {
    config.object_value_weight = node["object_value_weight"].as<float>();
  }
  if (node["location_history_weight"])
  {
    config.location_history_weight = node["location_history_weight"].as<float>();
  }
  if (node["location_history_decay"])
  {
    config.location_history_decay = node["location_history_decay"].as<float>();
  }
  if (node["location_history_radius"])
  {
    config.location_history_radius = node["location_history_radius"].as<float>();
    if (!(config.location_history_radius > 0.0f))
    {
      // The splat divides by radius^2: 0 would write NaN into the history map.
      throw std::runtime_error("priority.location_history_radius must be > 0 (got " +
                               std::to_string(config.location_history_radius) + ")");
    }
  }
  if (node["object_value_per_selection"])
  {
    config.object_value_per_selection = node["object_value_per_selection"].as<float>();
  }
  if (node["object_value_decay"])
  {
    config.object_value_decay = node["object_value_decay"].as<float>();
  }
}

void ConfigLoader::load_pipeline(const YAML::Node& node, pipeline::PipelineConfig& config)
{
  reject_unknown_keys(node, {"fusion", "selection", "selection_params"}, "pipeline");
  if (node["fusion"])
  {
    config.fusion = node["fusion"].as<std::string>();
  }

  if (node["selection"])
  {
    config.selection = node["selection"].as<std::string>();
  }

  if (node["selection_params"])
  {
    config.selection_params_yaml = YAML::Dump(node["selection_params"]);
  }
}

void ConfigLoader::load_features(const YAML::Node& features, pipeline::PipelineConfig& config)
{
  features::register_builtin_features();
  const auto& registry = features::FeatureRegistry::instance();

  if (features.IsNull())
  {
    return; // an empty section keeps the default set
  }
  if (!features.IsMap())
  {
    throw std::runtime_error(
        "'features' must be a map of feature-name -> settings "
        "(e.g. \"features:\\n  color:\\n    weight: 1.0\"), not a list");
  }

  // Entries override the matching default spec; listed features that are not
  // in the default set are appended. Features stay enabled unless a config
  // says `enabled: false` — this keeps v1 config files (weight-only
  // overrides) working unchanged.
  for (const auto& entry : features)
  {
    const std::string instance = entry.first.as<std::string>();
    const YAML::Node& node = entry.second;
    reject_unknown_keys(node, {"type", "enabled", "weight", "params"}, "features." + instance);
    // The key names the *instance*; `type:` names the registry entry when they
    // differ. Without `type:` they are the same, which is every config written
    // before this existed.
    const std::string type = (node && node["type"]) ? node["type"].as<std::string>() : instance;

    if (!registry.has(type))
    {
      std::ostringstream msg;
      msg << "Unknown feature '" << type << "' in config. Available:";
      for (const auto& name : registry.available())
      {
        msg << " " << name;
      }
      throw std::runtime_error(msg.str());
    }

    // Match on the instance name, falling back to the type for the default
    // specs (which carry no explicit name).
    pipeline::FeatureSpec* spec = nullptr;
    for (auto& existing : config.features)
    {
      const std::string existing_name = existing.name.empty() ? existing.type : existing.name;
      if (existing_name == instance)
      {
        spec = &existing;
        break;
      }
    }
    if (spec == nullptr)
    {
      config.features.emplace_back(type);
      spec = &config.features.back();
    }
    spec->type = type;
    if (instance != type)
    {
      spec->name = instance;
    }

    if (node["enabled"])
    {
      spec->enabled = node["enabled"].as<bool>();
    }
    if (node["weight"])
    {
      spec->weight = node["weight"].as<float>();
    }
    if (node["params"])
    {
      spec->params_yaml = YAML::Dump(node["params"]);
    }
  }
}

void ConfigLoader::load_peaks(const YAML::Node& peaks, pipeline::PipelineConfig& config)
{
  reject_unknown_keys(peaks, {"min_distance", "threshold", "max_count", "enable_ior", "ior_radius", "ior_strength"},
                      "peaks");
  if (peaks["min_distance"])
  {
    config.peak_min_distance = peaks["min_distance"].as<int>();
  }

  if (peaks["threshold"])
  {
    config.peak_threshold = peaks["threshold"].as<float>();
  }

  if (peaks["max_count"])
  {
    config.peak_max_count = peaks["max_count"].as<int>();
  }

  // IOR parameters (enable_ior is the legacy alias for selection: ior)
  if (peaks["enable_ior"])
  {
    config.enable_ior = peaks["enable_ior"].as<bool>();
  }

  if (peaks["ior_radius"])
  {
    config.ior_radius = peaks["ior_radius"].as<int>();
  }

  if (peaks["ior_strength"])
  {
    config.ior_strength = peaks["ior_strength"].as<float>();
  }
}

void ConfigLoader::load_output(const YAML::Node& output, Config& config)
{
  reject_unknown_keys(output, {"save_features", "save_saliency", "output_dir", "display"}, "output");
  if (output["save_features"])
  {
    config.save_features = output["save_features"].as<bool>();
  }

  if (output["save_saliency"])
  {
    config.save_saliency = output["save_saliency"].as<bool>();
  }

  if (output["output_dir"])
  {
    config.output_dir = output["output_dir"].as<std::string>();
  }

  if (output["display"])
  {
    config.display = output["display"].as<bool>();
  }
}

std::string pipeline_yaml(const pipeline::PipelineConfig& config, Reader reader)
{
  CanonicalYaml out;

  out.open("pipeline");
  out.put("fusion", config.fusion);
  // The strategy in effect: the legacy `peaks.enable_ior` alias is folded in
  // here and not printed, so the text names one selection, once.
  out.put("selection", config.effective_selection());
  out.put_yaml("selection_params", config.selection_params_yaml);
  out.close();

  // All of them, in pipeline order, disabled ones too: the loader starts from
  // the default set, so a feature left out would come back enabled.
  out.open("features");
  for (const auto& spec : config.features)
  {
    out.open(spec.name.empty() ? spec.type : spec.name);
    out.put("type", spec.type);
    out.put("enabled", spec.enabled);
    out.put("weight", spec.weight);
    out.put_yaml("params", spec.params_yaml);
    out.close();
  }
  out.close();

  if (reader == Reader::Peaks)
  {
    out.open("peaks");
    out.put("min_distance", config.peak_min_distance);
    out.put("threshold", config.peak_threshold);
    out.put("max_count", config.peak_max_count);
    out.put("ior_radius", config.ior_radius);
    out.put("ior_strength", config.ior_strength);
    out.close();
  }

  const fusion::PriorityConfig& priority = config.priority;
  out.open("priority");
  out.put("top_down_weight", priority.top_down_weight);
  out.put("top_down_map", priority.top_down_map_path);
  out.put("target_color", priority.target_color);
  out.put("target_color_sigma", priority.target_color_sigma);
  if (reader == Reader::SecondStage)
  {
    out.put("object_value_weight", priority.object_value_weight);
    out.put("location_history_weight", priority.location_history_weight);
    out.put("location_history_decay", priority.location_history_decay);
    out.put("location_history_radius", priority.location_history_radius);
    out.put("object_value_per_selection", priority.object_value_per_selection);
    out.put("object_value_decay", priority.object_value_decay);
  }
  out.put("top_down_factor", config.top_down_weights.factor);
  if (!config.top_down_weights.weights.empty())
  {
    out.open("top_down_weights"); // a std::map: already in key order
    for (const auto& entry : config.top_down_weights.weights)
    {
      out.put(entry.first, entry.second);
    }
    out.close();
  }
  out.close();

  return out.str();
}

void require_keys_take_effect(const std::set<std::string>& given, const std::vector<InertKey>& inert,
                              const std::string& mode)
{
  std::string problems;
  for (const auto& entry : inert)
  {
    // A section entry also covers its keys, but one line per section is enough.
    if (given.count(entry.key) > 0)
    {
      problems += "\n  " + entry.key + ": " + entry.reason;
    }
  }
  if (!problems.empty())
  {
    throw std::runtime_error("the config sets keys that have no effect under " + mode +
                             ". Remove them, so that the file says what runs:" + problems);
  }
}

} // namespace config
} // namespace attention
