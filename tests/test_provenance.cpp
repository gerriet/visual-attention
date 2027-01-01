// Runs that describe themselves: the resolved configuration as canonical text,
// its hash, the provenance block of the outputs, and the refusal of keys that
// have no effect in a mode.

#include "attention/config/canonical_yaml.h"
#include "attention/config/config_loader.h"
#include "attention/io/provenance.h"
#include "attention/io/result_writer.h"
#include "attention/io/scanpath_writer.h"
#include "attention/pipeline/frame_source.h"
#include "attention/system/attention_system.h"
#include "attention/util/sha256.h"
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using attention::config::CanonicalYaml;
using attention::config::ConfigLoader;
using attention::config::Reader;
using attention::system::AttentionSystem;
using Catch::Matchers::ContainsSubstring;

namespace
{

fs::path source_dir()
{
  return fs::path(ATTENTION_SOURCE_DIR);
}

std::string read_file(const fs::path& path)
{
  std::ifstream in(path.string());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// Every profile the repository ships, frozen ones included.
std::vector<fs::path> shipped_profiles()
{
  std::vector<fs::path> profiles;
  for (const char* dir : {"configs", "configs/thesis", "configs/ablation"})
  {
    for (const auto& entry : fs::directory_iterator(source_dir() / dir))
    {
      if (entry.path().extension() == ".yaml")
      {
        profiles.push_back(entry.path());
      }
    }
  }
  return profiles;
}

// The system configuration a profile resolves to, as --attend builds it before
// the command line is applied.
AttentionSystem::Config system_config(const ConfigLoader::Config& loaded)
{
  AttentionSystem::Config cfg;
  AttentionSystem::apply_config_yaml(loaded.attention_system_yaml, cfg);
  cfg.pipeline = loaded.pipeline;
  return cfg;
}

// The value of a JSON string member, unescaped as far as provenance_json escapes.
std::string json_string_member(const std::string& json, const std::string& key)
{
  const std::string marker = "\"" + key + "\": \"";
  const size_t start = json.find(marker);
  REQUIRE(start != std::string::npos);
  std::string out;
  for (size_t i = start + marker.size(); i < json.size() && json[i] != '"'; ++i)
  {
    if (json[i] == '\\' && i + 1 < json.size())
    {
      ++i;
      out += json[i] == 'n' ? '\n' : json[i] == 't' ? '\t' : json[i];
    }
    else
    {
      out += json[i];
    }
  }
  return out;
}

} // namespace

TEST_CASE("sha256_hex matches the FIPS 180-4 test vectors", "[provenance]")
{
  using attention::util::sha256_hex;
  CHECK(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  // 56 bytes: the padding no longer fits the first block.
  CHECK(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(sha256_hex(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
}

TEST_CASE("canonical numbers are the shortest text that reads back", "[provenance][config]")
{
  using attention::config::canonical_number;
  CHECK(canonical_number(0.35f) == "0.35"); // not the 0.3499999940395355 of its double
  CHECK(canonical_number(1.0f) == "1");
  CHECK(canonical_number(-0.0f) == "0");
  CHECK(canonical_number(0.1) == "0.1");
  CHECK(canonical_number(1.0 / 3.0) == "0.3333333333333333");
  CHECK(canonical_number(1e-5f) == "1e-05");
  CHECK(canonical_number(-2.5) == "-2.5");
  CHECK(canonical_number(std::numeric_limits<float>::quiet_NaN()) == "null");
  for (const float value : {0.05f, 0.8f, 1.1f, 25.0f, 0.765f, 3.3f, 1e20f, 123456.79f})
  {
    CAPTURE(value);
    CHECK(std::strtof(canonical_number(value).c_str(), nullptr) == value);
  }
}

TEST_CASE("a free-form section has one text however the file spells it", "[provenance][config]")
{
  CanonicalYaml a;
  a.put_yaml("params", "alpha: 0.50\nbeta: 30.0\nname: \"007\"\nscales: [{level: 2, width: 3.0}]\nflag: true\n");
  CanonicalYaml b;
  b.put_yaml("params", "{scales: [{width: 3, level: 2}], name: '007', flag: true, beta: 30, alpha: .5}");
  CHECK(a.str() == b.str());
  CHECK(a.str() ==
        "params:\n  alpha: 0.5\n  beta: 30\n  flag: true\n  name: \"007\"\n  scales: [{level: 2, width: 3}]\n");

  CanonicalYaml different;
  different.put_yaml("params",
                     "alpha: 0.51\nbeta: 30.0\nname: \"007\"\nscales: [{level: 2, width: 3.0}]\nflag: true\n");
  CHECK(different.str() != a.str());

  CanonicalYaml empty;
  empty.put_yaml("params", "");
  empty.put_yaml("params", "{}");
  CHECK(empty.str().empty());

  // A string that YAML would read as something else is quoted, so it loads as the string again.
  CanonicalYaml strings;
  strings.put("a", std::string("true"));
  strings.put("b", std::string("1.5"));
  strings.put("c", std::string(""));
  strings.put("d", std::string("weighted-sum"));
  strings.put("e", std::string("with space"));
  CHECK(strings.str() == "a: \"true\"\nb: \"1.5\"\nc: \"\"\nd: weighted-sum\ne: \"with space\"\n");
}

TEST_CASE("the resolved first-stage configuration of every shipped profile loads back to itself",
          "[provenance][config]")
{
  for (const auto& path : shipped_profiles())
  {
    CAPTURE(path.string());
    const ConfigLoader::Config loaded = ConfigLoader::load(path.string());
    for (const Reader reader : {Reader::Peaks, Reader::SecondStage})
    {
      const std::string text = attention::config::pipeline_yaml(loaded.pipeline, reader);
      const ConfigLoader::Config again = ConfigLoader::parse(text, "resolved text");
      CHECK(attention::config::pipeline_yaml(again.pipeline, reader) == text);
    }
  }
}

TEST_CASE("the resolved first-stage configuration holds the keys its reader uses", "[provenance][config]")
{
  ConfigLoader::Config loaded = ConfigLoader::create_default();
  const std::string peaks = attention::config::pipeline_yaml(loaded.pipeline, Reader::Peaks);
  const std::string second = attention::config::pipeline_yaml(loaded.pipeline, Reader::SecondStage);
  CHECK_THAT(peaks, ContainsSubstring("\npeaks:\n"));
  CHECK_THAT(peaks, !ContainsSubstring("location_history_weight"));
  CHECK_THAT(second, !ContainsSubstring("\npeaks:\n"));
  CHECK_THAT(second, ContainsSubstring("location_history_weight"));

  // The legacy alias is folded into the one selection key.
  loaded.pipeline.enable_ior = true;
  CHECK_THAT(attention::config::pipeline_yaml(loaded.pipeline), ContainsSubstring("  selection: ior\n"));
  CHECK_THAT(attention::config::pipeline_yaml(loaded.pipeline), !ContainsSubstring("enable_ior"));

  // Every value is part of the text, so a changed default or weight changes the hash.
  ConfigLoader::Config other = ConfigLoader::create_default();
  other.pipeline.features[0].weight = 1.25f;
  CHECK(attention::config::pipeline_yaml(other.pipeline) != peaks);
  other = ConfigLoader::create_default();
  other.pipeline.peak_threshold = 0.31f;
  CHECK(attention::config::pipeline_yaml(other.pipeline) != peaks);
}

TEST_CASE("the resolved system configuration of every shipped profile loads back to itself", "[provenance][system]")
{
  for (const auto& path : shipped_profiles())
  {
    CAPTURE(path.string());
    const AttentionSystem::Config cfg = system_config(ConfigLoader::load(path.string()));
    const std::string text = AttentionSystem::config_yaml(cfg);
    const AttentionSystem::Config again = system_config(ConfigLoader::parse(text, "resolved text"));
    CHECK(AttentionSystem::config_yaml(again) == text);
  }
}

TEST_CASE("the second stage's choices are keys of the profile", "[provenance][system]")
{
  AttentionSystem::Config cfg;
  AttentionSystem::apply_config_yaml(
      "behavior: object-ior\n"
      "ior: {radius: 45, strength: 0.9, decay: 0.7, object_cap: 2}\n"
      "identification: {confidence: 0.6, min_votes: 3, max_inspections: 4, dwell_frames: 2}\n"
      "controller: mog2\n"
      "processors: [roi-probe, region-descriptor]\n"
      "process_cadence: frame\n"
      "process_stride: 2\n"
      "process_repeat_frames: 5\n"
      "roi_margin: 0.1\n"
      "mog2_width: 160\n"
      "mog2_max_rois: 4\n",
      cfg);
  CHECK(cfg.behavior == "object-ior");
  CHECK(cfg.ior_params.ior_radius == 45.0f);
  CHECK(cfg.ior_params.ior_strength == 0.9f);
  CHECK(cfg.ior_params.ior_decay == 0.7f);
  CHECK(cfg.ior_params.object_cap == 2.0f);
  CHECK(cfg.identification_params.confidence == 0.6f);
  CHECK(cfg.identification_params.min_votes == 3);
  CHECK(cfg.identification_params.max_inspections == 4);
  CHECK(cfg.identification_params.dwell_frames == 2);
  CHECK(cfg.controller == AttentionSystem::Controller::Mog2);
  CHECK(cfg.processors == std::vector<std::string>{"roi-probe", "region-descriptor"});
  CHECK(cfg.processor_cadence == AttentionSystem::ProcessorCadence::EveryFrame);
  CHECK(cfg.process_stride == 2);
  CHECK(cfg.process_repeat_frames == 5);
  CHECK(cfg.roi_margin == 0.1f);
  CHECK(cfg.mog2_width == 160);
  CHECK(cfg.mog2_max_rois == 4);

  // ... and all of them are in the resolved text, which therefore differs from the default's.
  const std::string text = AttentionSystem::config_yaml(cfg);
  for (const char* line : {"  behavior: object-ior\n", "    radius: 45\n", "    object_cap: 2\n", "    min_votes: 3\n",
                           "  controller: mog2\n", "  processors: [roi-probe, region-descriptor]\n",
                           "  process_cadence: frame\n", "  process_stride: 2\n", "  process_repeat_frames: 5\n",
                           "  roi_margin: 0.1\n", "  mog2_width: 160\n", "  mog2_max_rois: 4\n"})
  {
    CAPTURE(line);
    CHECK_THAT(text, ContainsSubstring(line));
  }
  CHECK(text != AttentionSystem::config_yaml(AttentionSystem::Config{}));

  // The live demonstrator reads none of the keys that schedule processors, so its text has none.
  const std::string live = AttentionSystem::config_yaml(cfg, false);
  for (const char* key :
       {"controller", "process_cadence", "process_stride", "process_repeat_frames", "mog2_width", "mog2_max_rois"})
  {
    CAPTURE(key);
    CHECK_THAT(live, !ContainsSubstring(key));
  }
  CHECK_THAT(live, ContainsSubstring("  processors: [roi-probe, region-descriptor]\n"));
  CHECK_THAT(live, ContainsSubstring("  roi_margin: 0.1\n"));

  // The seed says which repetition a run is, not what the configuration is.
  AttentionSystem::Config seeded = cfg;
  seeded.random_seed = 99;
  CHECK(AttentionSystem::config_yaml(seeded) == text);

  AttentionSystem::Config bad;
  CHECK_THROWS_WITH(AttentionSystem::apply_config_yaml("controller: motion\n", bad), ContainsSubstring("mog2"));
  CHECK_THROWS_WITH(AttentionSystem::apply_config_yaml("process_cadence: always\n", bad), ContainsSubstring("dwell"));
  CHECK_THROWS_WITH(AttentionSystem::apply_config_yaml("processors: roi-probe\n", bad), ContainsSubstring("a list"));
  CHECK_THROWS_WITH(AttentionSystem::apply_config_yaml("ior: {radius: 45, reach: 3}\n", bad),
                    ContainsSubstring("reach"));
  // A behavior name is checked where it is used: by the constructor, with the list of names.
  AttentionSystem::apply_config_yaml("behavior: wander\n", bad);
  CHECK_THROWS_WITH(AttentionSystem(bad), ContainsSubstring("Unknown behavior 'wander'"));

  for (const auto controller : {AttentionSystem::Controller::Attention, AttentionSystem::Controller::None,
                                AttentionSystem::Controller::Mog2, AttentionSystem::Controller::RandomWindow})
  {
    CHECK(AttentionSystem::parse_controller(AttentionSystem::controller_name(controller)) == controller);
  }
  for (const auto cadence : {AttentionSystem::ProcessorCadence::PerDwell, AttentionSystem::ProcessorCadence::EveryFrame,
                             AttentionSystem::ProcessorCadence::FullFrame})
  {
    CHECK(AttentionSystem::parse_cadence(AttentionSystem::cadence_name(cadence)) == cadence);
  }
}

TEST_CASE("the loader records the keys a profile sets, and only those", "[provenance][config]")
{
  const ConfigLoader::Config loaded = ConfigLoader::parse(
      "pipeline:\n  selection: ior\n"
      "peaks:\n  threshold: 0.2\n"
      "attention_system:\n  behavior: greedy\n"
      "output:\n  display: false\n");
  CHECK(loaded.given == std::set<std::string>{"pipeline", "pipeline.selection", "peaks", "peaks.threshold",
                                              "attention_system", "attention_system.behavior", "output",
                                              "output.display"});
  CHECK(ConfigLoader::create_default().given.empty());
  CHECK(ConfigLoader::parse("").given.empty());
}

TEST_CASE("a key without effect in a mode is refused with its reason", "[provenance][config]")
{
  using attention::config::require_keys_take_effect;
  const std::set<std::string> given = {"pipeline", "pipeline.selection", "peaks", "peaks.threshold"};
  CHECK_NOTHROW(require_keys_take_effect(given, {{"attention_system", "second stage"}}, "a mode"));
  CHECK_NOTHROW(require_keys_take_effect({}, {{"peaks", "unused"}}, "a mode"));
  try
  {
    require_keys_take_effect(given, {{"peaks", "no peaks here"}, {"pipeline.selection", "no selection here"}},
                             "--attend");
    FAIL("expected a refusal");
  }
  catch (const std::runtime_error& e)
  {
    const std::string message = e.what();
    CHECK_THAT(message, ContainsSubstring("no effect under --attend"));
    CHECK_THAT(message, ContainsSubstring("peaks: no peaks here"));
    CHECK_THAT(message, ContainsSubstring("pipeline.selection: no selection here")); // every key, not the first only
  }
}

TEST_CASE("selection 'none' leaves the saliency map and selects nothing", "[provenance][selection]")
{
  const std::string image = (source_dir() / "data" / "test_images" / "input.png").string();
  ConfigLoader::Config with = ConfigLoader::create_default();
  with.pipeline.selection = "nms";
  attention::pipeline::AttentionPipeline nms(with.pipeline);
  nms.load_image(image);
  nms.process();
  REQUIRE_FALSE(nms.get_saliency_map().peaks.empty());

  ConfigLoader::Config without = ConfigLoader::create_default();
  without.pipeline.selection = "none";
  attention::pipeline::AttentionPipeline none(without.pipeline);
  none.load_image(image);
  none.process();
  CHECK(none.get_saliency_map().peaks.empty());
  CHECK(cv::norm(none.get_saliency_map().map, nms.get_saliency_map().map, cv::NORM_INF) == 0.0);
}

TEST_CASE("the provenance block names the build, the call and the configuration", "[provenance]")
{
  const std::string config = "pipeline:\n  fusion: \"a \\\"quoted\\\" name\"\n";
  const unsigned seed = 7;
  const std::string block = attention::io::provenance_json(config, &seed, "  ");

  CHECK(block.front() == '{');
  CHECK(block.back() == '}');
  CHECK_THAT(block, ContainsSubstring("\"git\": {\"revision\": \"" + std::string(attention::io::build_git_revision())));
  CHECK_THAT(block, ContainsSubstring("\"opencv\": \""));
  CHECK_THAT(block, ContainsSubstring("\"seed\": 7,"));
  CHECK_THAT(block, ContainsSubstring("\"sha256\": \"" + attention::util::sha256_hex(config) + "\""));
  CHECK(json_string_member(block, "resolved") == config); // the hash is of exactly the quoted text
  CHECK_THAT(attention::io::provenance_json(config, nullptr, ""), ContainsSubstring("\"seed\": null,"));

  // The revision is a commit hash, or says that there was none to read.
  const std::string revision = attention::io::build_git_revision();
  const bool is_hash = revision.size() == 40 && revision.find_first_not_of("0123456789abcdef") == std::string::npos;
  CHECK((is_hash || revision == "unknown"));
  CHECK_THAT(attention::io::build_json(), ContainsSubstring("\"revision\": \"" + revision + "\""));
}

TEST_CASE("the recorded command line hides the home directory and nothing else", "[provenance]")
{
  const char* before = std::getenv("HOME");
  const std::string saved = before != nullptr ? before : "";
  setenv("HOME", "/home/ann", 1);
  const char* argv[] = {"/home/ann/build/attention",
                        "--attend",
                        "/home/ann/data/clip.avi",
                        "--config",
                        "configs/attend.yaml",
                        "/home/anna/clip.avi", // shares the prefix, is not inside
                        "/home/ann"};
  attention::io::set_command_line(7, argv);
  const std::vector<std::string> recorded = attention::io::command_line();
  attention::io::set_command_line(0, nullptr); // the other tests write outputs without a command line
  if (before != nullptr)
  {
    setenv("HOME", saved.c_str(), 1);
  }
  else
  {
    unsetenv("HOME");
  }
  CHECK(recorded == std::vector<std::string>{"~/build/attention", "--attend", "~/data/clip.avi", "--config",
                                             "configs/attend.yaml", "/home/anna/clip.avi", "~"});
}

// The round trips above cannot see a key that is read but never printed: it
// would be missing from both texts. So every key a profile can set is set here
// to a value that is not its default, and has to show up.
TEST_CASE("every key a profile can set is part of the resolved text", "[provenance][config]")
{
  const std::string profile =
      "pipeline:\n  fusion: max\n  selection: neural-field\n  selection_params: {alpha: 0.4}\n"
      "features:\n  color: {weight: 1.5, params: {exclusivity: 1.2}}\n  intensity: {enabled: false}\n"
      "  edges: {type: orientation, weight: 0.5}\n"
      "peaks: {min_distance: 31, threshold: 0.31, max_count: 11, ior_radius: 51, ior_strength: 0.81}\n"
      "priority:\n  top_down_weight: 1.5\n  top_down_map: maps/prior.png\n  target_color: red\n"
      "  target_color_sigma: 26\n  object_value_weight: 0.6\n  location_history_weight: 0.2\n"
      "  location_history_decay: 0.9\n  location_history_radius: 41\n  object_value_per_selection: 0.3\n"
      "  object_value_decay: 0.97\n  top_down_factor: 0.5\n  top_down_weights: {color: 2.5}\n"
      "attention_system:\n  cluster_source: external\n  external_masks: masks/dir\n  external_identity: true\n"
      "  external_min_pixels: 51\n  camera_compensation: true\n  camera_max_shift: 0.3\n"
      "  segment_fraction: 0.36\n  segment_min: 0.11\n  min_cluster_size: 21\n  segment_close: 2\n"
      "  max_cluster_fraction: 0.4\n  proto_objects: true\n  proto_min_contrast: 41\n  proto_tolerance: 31\n"
      "  proto_window: 1.1\n"
      "  object_files: {correspondence: thesis, feature_tolerance: 0.06, feature_gate: 0.16,\n"
      "    merge_resolve_frames: 5, features_by_name: true, correspondence_radius: 31, max_inactive_age: 29,\n"
      "    motion_prediction: true, appearance_matching: true, appearance_weight: 0.4,\n"
      "    persistent_identity: true, reid_colour_gate: 26, reid_colour_veto: 61, gate_growth: 1.6}\n";
  const ConfigLoader::Config loaded = ConfigLoader::parse(profile);
  const std::string first = attention::config::pipeline_yaml(loaded.pipeline, Reader::Peaks);
  const std::string both = AttentionSystem::config_yaml(system_config(loaded));

  for (const char* line :
       {"  fusion: max\n", "  selection: neural-field\n", "    alpha: 0.4\n", "    weight: 1.5\n",
        "      exclusivity: 1.2\n", "  intensity:\n    type: intensity\n    enabled: false\n",
        "  edges:\n    type: orientation\n    enabled: true\n    weight: 0.5\n", "  min_distance: 31\n",
        "  threshold: 0.31\n", "  max_count: 11\n", "  ior_radius: 51\n", "  ior_strength: 0.81\n",
        "  top_down_weight: 1.5\n", "  top_down_map: maps/prior.png\n", "  target_color: red\n",
        "  target_color_sigma: 26\n", "  top_down_factor: 0.5\n", "  top_down_weights:\n    color: 2.5\n"})
  {
    CAPTURE(line);
    CHECK_THAT(first, ContainsSubstring(line));
  }
  for (const char* line : {"  object_value_weight: 0.6\n",
                           "  location_history_weight: 0.2\n",
                           "  location_history_decay: 0.9\n",
                           "  location_history_radius: 41\n",
                           "  object_value_per_selection: 0.3\n",
                           "  object_value_decay: 0.97\n",
                           "  cluster_source: external\n",
                           "  external_masks: masks/dir\n",
                           "  external_identity: true\n",
                           "  external_min_pixels: 51\n",
                           "  camera_compensation: true\n",
                           "  camera_max_shift: 0.3\n",
                           "  segment_fraction: 0.36\n",
                           "  segment_min: 0.11\n",
                           "  min_cluster_size: 21\n",
                           "  segment_close: 2\n",
                           "  max_cluster_fraction: 0.4\n",
                           "  proto_objects: true\n",
                           "  proto_min_contrast: 41\n",
                           "  proto_tolerance: 31\n",
                           "  proto_window: 1.1\n",
                           "    correspondence: thesis\n",
                           "    feature_tolerance: 0.06\n",
                           "    feature_gate: 0.16\n",
                           "    merge_resolve_frames: 5\n",
                           "    features_by_name: true\n",
                           "    correspondence_radius: 31\n",
                           "    max_inactive_age: 29\n",
                           "    motion_prediction: true\n",
                           "    appearance_matching: true\n",
                           "    appearance_weight: 0.4\n",
                           "    persistent_identity: true\n",
                           "    reid_colour_gate: 26\n",
                           "    reid_colour_veto: 61\n",
                           "    gate_growth: 1.6\n"})
  {
    CAPTURE(line);
    CHECK_THAT(both, ContainsSubstring(line));
  }
}

TEST_CASE("outputs carry the hash of the configuration that produced them", "[provenance][system]")
{
  const fs::path dir = fs::temp_directory_path() / "attention_provenance_test";
  fs::remove_all(dir);
  fs::create_directories(dir);

  // First stage.
  ConfigLoader::Config loaded = ConfigLoader::load((source_dir() / "configs" / "default.yaml").string());
  attention::pipeline::AttentionPipeline pipeline(loaded.pipeline);
  pipeline.load_image((source_dir() / "data" / "test_images" / "input.png").string());
  pipeline.process();
  attention::io::ResultWriter::write(pipeline, (dir / "result.json").string());
  const std::string result = read_file(dir / "result.json");
  const std::string first_stage = attention::config::pipeline_yaml(loaded.pipeline);
  CHECK_THAT(result, ContainsSubstring("\"sha256\": \"" + attention::util::sha256_hex(first_stage) + "\""));
  CHECK(json_string_member(result, "resolved") == first_stage);
  CHECK_THAT(result, ContainsSubstring("\"seed\": null"));

  // Second stage, with a shadow behavior that differs from the main one.
  AttentionSystem::Config cfg = system_config(ConfigLoader::load((source_dir() / "configs" / "attend.yaml").string()));
  cfg.behavior = "object-ior";
  cfg.random_seed = 11;
  AttentionSystem system(cfg);
  attention::system::IorBehavior::Params shadow_params;
  shadow_params.ior_radius = 17.0f;
  shadow_params.object_cap = 3.0f;
  system.add_shadow_behavior("wide", "spatial-ior", shadow_params);
  attention::pipeline::ImageListSource frames(
      attention::pipeline::collect_image_paths((source_dir() / "data" / "test_images" / "motion_seq").string()));
  system.process_stream(frames);

  attention::io::ScanpathWriter::write(system, (dir / "scanpath.json").string());
  const std::string scanpath = read_file(dir / "scanpath.json");
  const std::string main_config = AttentionSystem::config_yaml(system.config());
  CHECK_THAT(scanpath, ContainsSubstring("\"sha256\": \"" + attention::util::sha256_hex(main_config) + "\""));
  CHECK(json_string_member(scanpath, "resolved") == main_config);
  CHECK_THAT(scanpath, ContainsSubstring("\"seed\": 11,"));

  REQUIRE(system.shadow_runs().size() == 1);
  attention::io::ScanpathWriter::write_shadow(system, system.shadow_runs()[0], (dir / "shadow.json").string());
  const std::string shadow = json_string_member(read_file(dir / "shadow.json"), "resolved");
  CHECK(shadow != main_config); // the shadow's own behavior and parameters, not the main run's
  CHECK_THAT(shadow, ContainsSubstring("  behavior: spatial-ior\n"));
  CHECK_THAT(shadow, ContainsSubstring("    radius: 17\n"));
  CHECK_THAT(shadow, ContainsSubstring("    object_cap: 3\n"));
  CHECK_THAT(main_config, ContainsSubstring("  behavior: object-ior\n"));
  CHECK_THAT(main_config, ContainsSubstring("    radius: 60\n"));

  fs::remove_all(dir);
}
