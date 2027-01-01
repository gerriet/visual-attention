// Config system tests: the YAML loader drives the full pipeline composition
// (feature set, weights, params, fusion/selection strategies).

#include "attention/config/config_loader.h"
#include "attention/io/json_number.h"
#include "attention/io/result_writer.h"
#include "attention/pipeline/attention_pipeline.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace fs = std::filesystem;
using attention::config::ConfigLoader;
using attention::pipeline::FeatureSpec;

namespace
{

fs::path source_dir()
{
  return fs::path(ATTENTION_SOURCE_DIR);
}

// `instance` disambiguates when one type appears several times under its own
// names; empty matches the first spec of that type, as before.
const FeatureSpec* find_spec(const std::vector<FeatureSpec>& specs, const std::string& type,
                             const std::string& instance = "")
{
  for (const auto& spec : specs)
  {
    if (spec.type != type)
    {
      continue;
    }
    if (instance.empty() || spec.name == instance)
    {
      return &spec;
    }
  }
  return nullptr;
}

int enabled_count(const std::vector<FeatureSpec>& specs)
{
  int count = 0;
  for (const auto& spec : specs)
  {
    if (spec.enabled)
    {
      count++;
    }
  }
  return count;
}

// Write a temp YAML file and return its path
fs::path write_temp_config(const std::string& contents)
{
  fs::path path = fs::temp_directory_path() / "attention_test_config.yaml";
  std::ofstream out(path);
  out << contents;
  return path;
}

} // namespace

TEST_CASE("default config runs all five features with NMS", "[config]")
{
  auto config = ConfigLoader::create_default();
  CHECK(enabled_count(config.pipeline.features) == 5);
  CHECK(config.pipeline.effective_selection() == "nms");
  CHECK(config.pipeline.fusion == "weighted-sum");
}

TEST_CASE("thesis profile enables the dissertation feature set with neural-field selection", "[config]")
{
  auto config = ConfigLoader::load((source_dir() / "configs" / "thesis" / "thesis.yaml").string());

  CHECK(enabled_count(config.pipeline.features) == 3);
  // The thesis's own colour feature, not the Itti-Koch-style `color`
  CHECK(find_spec(config.pipeline.features, "color-munsell")->enabled);
  CHECK_FALSE(find_spec(config.pipeline.features, "color")->enabled);
  CHECK(find_spec(config.pipeline.features, "eccentricity")->enabled);
  CHECK(find_spec(config.pipeline.features, "symmetry")->enabled);
  CHECK_FALSE(find_spec(config.pipeline.features, "intensity")->enabled);
  CHECK_FALSE(find_spec(config.pipeline.features, "orientation")->enabled);
  CHECK(config.pipeline.effective_selection() == "neural-field");
  CHECK_FALSE(config.pipeline.selection_params_yaml.empty());

  // The profile must actually construct
  attention::pipeline::AttentionPipeline pipeline(config.pipeline);
}

TEST_CASE("modern profile: the best measured stage 1 (docs/adr/0005)", "[config]")
{
  auto config = ConfigLoader::load((source_dir() / "configs" / "modern.yaml").string());
  // What the 2026-09 ablation chose; this case changes whenever a measurement
  // changes the profile — it documents the choice, it does not protect it.
  // Today that is the dissertation's feature set (validated on two benchmarks).
  CHECK(enabled_count(config.pipeline.features) == 3);
  CHECK(find_spec(config.pipeline.features, "color-munsell")->enabled);
  CHECK(find_spec(config.pipeline.features, "eccentricity")->enabled);
  CHECK(find_spec(config.pipeline.features, "symmetry")->enabled);
  CHECK_FALSE(find_spec(config.pipeline.features, "color")->enabled);
  CHECK(config.pipeline.effective_selection() == "neural-field");
}

TEST_CASE("thesis-extended profile enables the reimplementation's original five features", "[config]")
{
  auto config = ConfigLoader::load((source_dir() / "configs" / "thesis-extended.yaml").string());
  CHECK(enabled_count(config.pipeline.features) == 5);
  CHECK(config.pipeline.effective_selection() == "nms");
}

TEST_CASE("thesis-track configs enable only components of the dissertation", "[config][thesis-track]")
{
  // docs/adr/0005: configs/thesis/ is the replication track. A modern component
  // (an Itti-Koch channel, an alternative operator, a non-thesis selection
  // backend) never enters it — it gets a sibling profile outside instead.
  const std::set<std::string> thesis_features = {"color-munsell", "eccentricity", "symmetry", "stereo", "onset"};
  // nms is allowed: under --attend the second stage selects, the pipeline's own
  // selection is unused (configs/thesis/attend.yaml)
  const std::set<std::string> thesis_selection = {"neural-field", "neural-field-3d", "nms"};

  int profiles = 0;
  for (const auto& entry : fs::directory_iterator(source_dir() / "configs" / "thesis"))
  {
    if (entry.path().extension() != ".yaml")
    {
      continue;
    }
    ++profiles;
    DYNAMIC_SECTION("config: " << entry.path().filename().string())
    {
      auto config = ConfigLoader::load(entry.path().string());
      for (const auto& spec : config.pipeline.features)
      {
        if (spec.enabled)
        {
          INFO("feature: " << spec.type);
          CHECK(thesis_features.count(spec.type) == 1);
        }
      }
      CHECK(thesis_selection.count(config.pipeline.effective_selection()) == 1);
    }
  }
  CHECK(profiles >= 3); // thesis, stereo, attend
}

TEST_CASE("thesis-track configs keep the behaviour they were measured with", "[config][thesis-track]")
{
  // The defaults of two dissertation components were fixed after the
  // replication was frozen; a profile that forgets to pin the old behaviour
  // would change silently - eccentricity only on images above 256 px, which no
  // golden covers. The arms that must differ from thesis.yaml in one thing
  // are held to the same.
  std::vector<fs::path> profiles;
  for (const char* dir : {"configs/thesis", "configs/ablation"})
  {
    for (const auto& entry : fs::directory_iterator(source_dir() / dir))
    {
      if (entry.path().extension() == ".yaml" &&
          (std::string(dir) == "configs/thesis" || entry.path().filename().string().rfind("thesis_", 0) == 0))
      {
        profiles.push_back(entry.path());
      }
    }
  }
  profiles.push_back(source_dir() / "configs" / "h4_face.yaml");

  const std::map<std::string, std::string> pins = {{"eccentricity", "max_working_size"}, {"onset", "min_full_scale"}};
  int checked = 0;
  for (const auto& path : profiles)
  {
    const auto config = ConfigLoader::load(path.string());
    for (const auto& spec : config.pipeline.features)
    {
      const auto pin = pins.find(spec.type);
      if (!spec.enabled || pin == pins.end())
      {
        continue;
      }
      INFO(path.string() << ": " << spec.type << "." << pin->second);
      const YAML::Node params = YAML::Load(spec.params_yaml);
      REQUIRE(params[pin->second]);
      CHECK(params[pin->second].as<float>() == 0.0f);
      ++checked;
    }
  }
  CHECK(checked >= 17); // 7 + 4 in configs/thesis, 5 ablation arms, h4_face
}

TEST_CASE("every shipped config loads and constructs a pipeline", "[config]")
{
  // Recursive: the thesis track and the ablation arms live in subdirectories
  for (const auto& entry : fs::recursive_directory_iterator(source_dir() / "configs"))
  {
    if (entry.path().extension() != ".yaml")
    {
      continue;
    }
    DYNAMIC_SECTION("config: " << fs::relative(entry.path(), source_dir() / "configs").string())
    {
      auto config = ConfigLoader::load(entry.path().string());
      attention::pipeline::AttentionPipeline pipeline(config.pipeline);
    }
  }
}

TEST_CASE("all feature weights are parsed, none silently dropped", "[config]")
{
  auto path = write_temp_config(R"(
features:
  color: { weight: 0.5 }
  intensity: { weight: 0.6 }
  orientation: { weight: 0.7 }
  eccentricity: { weight: 0.8 }
  symmetry: { weight: 0.9 }
)");
  auto config = ConfigLoader::load(path.string());

  CHECK(find_spec(config.pipeline.features, "color")->weight == 0.5f);
  CHECK(find_spec(config.pipeline.features, "intensity")->weight == 0.6f);
  CHECK(find_spec(config.pipeline.features, "orientation")->weight == 0.7f);
  CHECK(find_spec(config.pipeline.features, "eccentricity")->weight == 0.8f);
  CHECK(find_spec(config.pipeline.features, "symmetry")->weight == 0.9f);
  std::remove(path.string().c_str());
}

TEST_CASE("feature params reach the extractor factory", "[config]")
{
  auto path = write_temp_config(R"(
features:
  symmetry:
    params:
      num_orientations: 8
      scales:
        - { level: 1, min_radius: 4, max_radius: 12, clip_offset: 5 }
)");
  auto config = ConfigLoader::load(path.string());

  const auto* spec = find_spec(config.pipeline.features, "symmetry");
  REQUIRE(spec != nullptr);
  CHECK_FALSE(spec->params_yaml.empty());

  // Must construct an extractor without throwing
  attention::pipeline::AttentionPipeline pipeline(config.pipeline);
  std::remove(path.string().c_str());
}

TEST_CASE("unknown feature and strategy names are rejected with clear errors", "[config]")
{
  auto path = write_temp_config("features:\n  warp_drive: { weight: 1.0 }\n");
  CHECK_THROWS_WITH(ConfigLoader::load(path.string()), Catch::Matchers::ContainsSubstring("warp_drive") &&
                                                           Catch::Matchers::ContainsSubstring("Available"));
  std::remove(path.string().c_str());

  attention::pipeline::PipelineConfig bad_selection;
  bad_selection.selection = "quantum";
  CHECK_THROWS(attention::pipeline::AttentionPipeline(bad_selection));

  attention::pipeline::PipelineConfig bad_fusion;
  bad_fusion.fusion = "psychic";
  CHECK_THROWS(attention::pipeline::AttentionPipeline(bad_fusion));
}

TEST_CASE("misspelled settings are rejected, not ignored", "[config]")
{
  // A typo used to keep the default without a word, at every level but
  // attention_system:. Structural keys fail on load; a strategy's own params
  // fail when the pipeline is built, because only its factory knows them.
  const std::vector<std::pair<std::string, std::string>> typos = {
      {"peeks:\n  max_count: 3\n", "peeks"},
      {"input:\n  imagee: a.png\n", "imagee"},
      {"pipeline:\n  fussion: max\n", "fussion"},
      {"peaks:\n  max_cuont: 3\n", "max_cuont"},
      {"output:\n  dispaly: false\n", "dispaly"},
      {"priority:\n  target_colour: red\n", "target_colour"},
      {"features:\n  intensity:\n    wieght: 0.1\n", "wieght"},
      {"features:\n  onset:\n    params:\n      treshold: 9\n", "treshold"},
      {"features:\n  symmetry:\n    params:\n      scales:\n        - {level: 2, min_raduis: 6}\n", "min_raduis"},
      {"pipeline:\n  selection: neural-field\n  selection_params:\n    alhpa: 0.05\n", "alhpa"},
      {"pipeline:\n  selection: random\n  selection_params:\n    sede: 1\n", "sede"},
  };
  for (const auto& typo : typos)
  {
    INFO(typo.first);
    auto path = write_temp_config(typo.first);
    CHECK_THROWS_WITH(
        [&]
        {
          const auto config = ConfigLoader::load(path.string());
          attention::pipeline::AttentionPipeline pipeline(config.pipeline);
        }(),
        Catch::Matchers::ContainsSubstring("unknown key '" + typo.second + "'"));
    std::remove(path.string().c_str());
  }

  // An empty section is not a typo
  auto path = write_temp_config("peaks:\nfeatures:\n  intensity:\n");
  CHECK_NOTHROW(ConfigLoader::load(path.string()));
  std::remove(path.string().c_str());
}

TEST_CASE("a feature type can be instantiated several times under its own names", "[config]")
{
  // M20 needs this: a learned weight vector can only say "this target is
  // horizontal" if horizontal is a channel of its own, so the same extractor
  // has to be able to appear four times with different parameters.
  auto path = write_temp_config(
      "features:\n"
      "  orientation: { enabled: false }\n"
      "  ori_0: { type: orientation, params: { num_orientations: 4, "
      "only_orientation: 0 }, weight: 0.5 }\n"
      "  ori_1: { type: orientation, params: { num_orientations: 4, "
      "only_orientation: 1 }, weight: 1.5 }\n");
  const auto config = ConfigLoader::load(path.string());
  std::remove(path.string().c_str());

  const auto* zero = find_spec(config.pipeline.features, "orientation", "ori_0");
  const auto* one = find_spec(config.pipeline.features, "orientation", "ori_1");
  REQUIRE(zero != nullptr);
  REQUIRE(one != nullptr);
  CHECK(zero->weight == 0.5f);
  CHECK(one->weight == 1.5f);
  // Distinct instances, not one spec overwritten by the other.
  CHECK(zero != one);

  attention::pipeline::AttentionPipeline pipeline(config.pipeline);
  cv::Mat frame(60, 80, CV_8UC3, cv::Scalar(30, 30, 30));
  cv::rectangle(frame, cv::Rect(20, 20, 24, 8), cv::Scalar(230, 230, 230), cv::FILLED);
  pipeline.load_image(frame);
  pipeline.process();

  std::set<std::string> names;
  for (const auto& feature : pipeline.get_features())
  {
    names.insert(feature.name);
  }
  // Both instances reach the fused map under their own names; without the
  // instance name they would collide on the extractor's "orientation".
  CHECK(names.count("ori_0") == 1);
  CHECK(names.count("ori_1") == 1);
  CHECK(names.count("orientation") == 0);
}

TEST_CASE("a config without instance names behaves exactly as before", "[config]")
{
  auto path = write_temp_config("features:\n  orientation: { weight: 2.0 }\n");
  const auto config = ConfigLoader::load(path.string());
  std::remove(path.string().c_str());

  const auto* spec = find_spec(config.pipeline.features, "orientation");
  REQUIRE(spec != nullptr);
  CHECK(spec->weight == 2.0f);
  CHECK(spec->name.empty()); // no alias -> the extractor's own name is used
}

TEST_CASE("result JSON names each feature weight by instance, once", "[config][result]")
{
  // split_channels.yaml has four orientation and two colour instances; keyed by
  // type the writer emitted repeated "orientation"/"color" keys, which JSON
  // parsers collapse to the last weight.
  auto config = ConfigLoader::load((source_dir() / "configs" / "split_channels.yaml").string());
  attention::pipeline::AttentionPipeline pipeline(config.pipeline);
  pipeline.load_image((source_dir() / "data" / "test_images" / "input.png").string());
  pipeline.process();

  const fs::path dir = fs::temp_directory_path() / "attention_result_json_instances";
  fs::create_directories(dir);
  const std::string json_path = (dir / "result.json").string();
  attention::io::ResultWriter::write(pipeline, json_path);

  std::ifstream in(json_path);
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  const size_t begin = text.find("\"feature_weights\": {");
  REQUIRE(begin != std::string::npos);
  const std::string block = text.substr(begin, text.find('}', begin) - begin);

  auto occurrences = [&](const std::string& key)
  {
    size_t n = 0;
    for (size_t at = block.find("\"" + key + "\":"); at != std::string::npos;
         at = block.find("\"" + key + "\":", at + 1))
    {
      ++n;
    }
    return n;
  };
  size_t enabled = 0;
  for (const auto& spec : config.pipeline.features)
  {
    if (!spec.enabled)
    {
      continue;
    }
    ++enabled;
    CHECK(occurrences(spec.name.empty() ? spec.type : spec.name) == 1u);
  }
  REQUIRE(enabled > 1);
  CHECK(occurrences("orientation") == 0u); // the combined channel is disabled in this profile
  fs::remove_all(dir);
}

TEST_CASE("priority.location_history_radius must be positive", "[config][priority]")
{
  auto path = write_temp_config("priority:\n  location_history_weight: 0.5\n  location_history_radius: 0\n");
  CHECK_THROWS_WITH(ConfigLoader::load(path.string()),
                    Catch::Matchers::ContainsSubstring("location_history_radius must be > 0"));
  path = write_temp_config("priority:\n  location_history_weight: 0.5\n  location_history_radius: 12\n");
  CHECK_NOTHROW(ConfigLoader::load(path.string()));
  std::remove(path.string().c_str());
}

TEST_CASE("orientation only_orientation outside the channel count is rejected", "[config][orientation]")
{
  auto path =
      write_temp_config("features:\n  orientation:\n    params: { num_orientations: 4, only_orientation: 4 }\n");
  auto config = ConfigLoader::load(path.string());
  CHECK_THROWS(attention::pipeline::AttentionPipeline(config.pipeline));
  path = write_temp_config("features:\n  orientation:\n    params: { num_orientations: 4, only_orientation: 3 }\n");
  config = ConfigLoader::load(path.string());
  CHECK_NOTHROW(attention::pipeline::AttentionPipeline(config.pipeline));
  std::remove(path.string().c_str());
}

TEST_CASE("JSON writers never emit nan or inf", "[result][json]")
{
  CHECK(attention::io::json_number(0.5) == "0.5");
  CHECK(attention::io::json_number(std::nan("")) == "null");
  CHECK(attention::io::json_number(std::numeric_limits<double>::infinity()) == "null");
  CHECK(attention::io::json_number(-std::numeric_limits<double>::infinity()) == "null");

  auto config = ConfigLoader::create_default();
  config.pipeline.ior_strength = std::numeric_limits<float>::quiet_NaN(); // an echoed parameter
  attention::pipeline::AttentionPipeline pipeline(config.pipeline);
  pipeline.load_image((source_dir() / "data" / "test_images" / "input.png").string());
  pipeline.process();
  const fs::path dir = fs::temp_directory_path() / "attention_result_json_nan";
  fs::create_directories(dir);
  attention::io::ResultWriter::write(pipeline, (dir / "result.json").string());
  std::ifstream in((dir / "result.json").string());
  const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  // Where a number stands, not anywhere in the text: the key "provenance"
  // holds the letters n-a-n.
  for (const char* bad : {": nan", ": -nan", ": inf", ": -inf", "[nan", " nan,"})
  {
    CAPTURE(bad);
    CHECK(text.find(bad) == std::string::npos);
  }
  CHECK(text.find("\"ior_strength\": null") != std::string::npos);
  // ... and in the resolved configuration the provenance block quotes.
  CHECK(text.find("ior_strength: null") != std::string::npos);
  fs::remove_all(dir);
}
