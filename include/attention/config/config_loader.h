#pragma once

#include "attention/pipeline/attention_pipeline.h"
#include <set>
#include <string>
#include <vector>

// Forward declare YAML::Node instead of using void*
namespace YAML
{
class Node;
}

namespace attention
{
namespace config
{

/**
 * ConfigLoader loads pipeline configuration from YAML files.
 *
 * Example YAML format:
 * ```yaml
 * input:
 *   image: "test.jpg"
 *
 * pipeline:
 *   fusion: weighted-sum        # fusion strategy
 *   selection: neural-field     # nms | ior | neural-field | neural-field-3d | kalman-mot |
 *                               # normalization | random | none (selection/selection_strategy.h)
 *   selection_params:           # strategy-specific (see strategy headers)
 *     alpha: 0.5
 *
 * features:                     # overrides the default set entry-by-entry
 *   color:
 *     weight: 1.2
 *   intensity:
 *     enabled: false            # configured but not run
 *   symmetry:
 *     weight: 1.0
 *     params:                   # feature-specific, passed to its factory
 *       num_orientations: 12
 *
 * peaks:
 *   min_distance: 30
 *   threshold: 0.3
 *   max_count: 10
 *   enable_ior: true
 *   ior_radius: 50
 *   ior_strength: 0.8
 *
 * output:
 *   save_features: true
 *   save_saliency: true
 *   output_dir: "results/"
 *   display: false
 * ```
 */
class ConfigLoader
{
 public:
  /**
   * Complete configuration structure.
   */
  struct Config
  {
    // Input configuration
    std::string input_image;

    // Pipeline configuration
    pipeline::PipelineConfig pipeline;

    // Output configuration
    bool save_features = true;
    bool save_saliency = true;
    std::string output_dir = "results/";
    bool display = false;

    // The raw `attention_system:` section (the second stage under --attend),
    // applied by system::AttentionSystem::apply_config_yaml — the system
    // config lives in the system module, which this loader doesn't depend on.
    std::string attention_system_yaml;

    // The keys the file itself sets, as dotted paths two levels deep
    // ("pipeline.selection", "peaks.threshold", "attention_system.behavior"),
    // plus each section's own name. A mode uses it to refuse a key that is
    // valid but has no effect there (see config::require_keys_take_effect);
    // the defaults a file leaves alone never appear here.
    std::set<std::string> given;
  };

  /**
   * Load configuration from YAML file.
   * @param yaml_path Path to YAML configuration file
   * @return Loaded configuration
   * @throws std::runtime_error if file cannot be loaded or parsed
   */
  static Config load(const std::string& yaml_path);

  /**
   * The same from YAML text. `origin` names the text in error messages.
   * load(path) is parse(contents of path, path).
   */
  static Config parse(const std::string& yaml_text, const std::string& origin = "config");

  /**
   * Create default configuration.
   * @return Default configuration
   */
  static Config create_default();

 private:
  static void load_pipeline(const YAML::Node& yaml_node, pipeline::PipelineConfig& config);
  static void load_features(const YAML::Node& yaml_node, pipeline::PipelineConfig& config);
  static void load_peaks(const YAML::Node& yaml_node, pipeline::PipelineConfig& config);
  static void load_priority(const YAML::Node& yaml_node, fusion::PriorityConfig& config);
  static void load_top_down_weights(const YAML::Node& yaml_node, fusion::TopDownWeightConfig& config);
  static void load_output(const YAML::Node& yaml_node, Config& config);
};

/**
 * What reads the first stage's output, which decides the keys a resolved
 * configuration holds: a key the mode does not read is left out of the text,
 * as it is refused in a profile (require_keys_take_effect).
 */
enum class Reader
{
  Peaks,      ///< the mode outputs the first stage's peaks (single image, --stereo, --batch, --sequence)
  SecondStage ///< a second stage builds object files from the saliency map (--attend, --live)
};

/**
 * The first stage's resolved configuration as canonical YAML text (see
 * CanonicalYaml): the sections `pipeline`, `features`, `peaks` and `priority`,
 * every key written out, defaults included. ConfigLoader::parse() of this text
 * gives a configuration that prints to the same text, so it can be saved and
 * used as a profile in the same mode.
 *
 * With Reader::Peaks the priority channels that live on object files and on
 * the focus history are left out; with Reader::SecondStage the `peaks` section
 * is. Never included, because they do not change what is computed: the debug
 * settings, and the `input` and `output` sections.
 */
std::string pipeline_yaml(const pipeline::PipelineConfig& config, Reader reader = Reader::Peaks);

/**
 * One key that is valid in a profile but has no effect in a given mode.
 */
struct InertKey
{
  std::string key;    ///< dotted path as in ConfigLoader::Config::given, or a section name for all of it
  std::string reason; ///< why it has no effect here, and what to use instead
};

/**
 * Refuse a configuration that sets a key the mode would ignore. A key that is
 * silently ignored lets a run be labelled as something it is not: the random
 * control of H2 ran for months as plain attention because `selection` does
 * nothing under --attend.
 *
 * @param given ConfigLoader::Config::given of the loaded file
 * @param inert the mode's inert keys; an entry naming a section covers the
 *        section and every key in it
 * @param mode the mode's name for the message ("--attend")
 * @throws std::runtime_error naming every offending key with its reason
 */
void require_keys_take_effect(const std::set<std::string>& given, const std::vector<InertKey>& inert,
                              const std::string& mode);

} // namespace config
} // namespace attention
