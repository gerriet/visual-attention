#include "attention/system/attention_system.h"
#include "attention/config/canonical_yaml.h"
#include "attention/config/config_loader.h"
#include "attention/config/yaml_reader.h"
#include "attention/fusion/fusion_strategy.h"
#include "attention/selection/neural_field_selection.h"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace attention
{
namespace system
{

void AttentionSystem::apply_config_yaml(const std::string& yaml, Config& cfg)
{
  using attention::config::read_param;
  using attention::config::reject_unknown_keys;
  if (yaml.empty())
  {
    return;
  }
  const YAML::Node node = YAML::Load(yaml);
  if (node.IsNull())
  {
    return;
  }
  reject_unknown_keys(node,
                      {"behavior",
                       "ior",
                       "identification",
                       "belief",
                       "controller",
                       "processors",
                       "process_cadence",
                       "process_stride",
                       "process_repeat_frames",
                       "roi_margin",
                       "mog2_width",
                       "mog2_max_rois",
                       "cluster_source",
                       "external_masks",
                       "external_identity",
                       "external_min_pixels",
                       "camera_compensation",
                       "camera_max_shift",
                       "segment_fraction",
                       "segment_min",
                       "min_cluster_size",
                       "segment_close",
                       "max_cluster_fraction",
                       "proto_objects",
                       "proto_min_contrast",
                       "proto_tolerance",
                       "proto_window",
                       "object_files"},
                      "attention_system");
  // An unknown behavior or processor name is refused by the constructor, with
  // the list of known names; nothing is constructed while reading.
  read_param(node, "behavior", cfg.behavior);
  if (const YAML::Node ior = node["ior"])
  {
    reject_unknown_keys(ior, {"radius", "strength", "decay", "object_cap"}, "attention_system.ior");
    read_param(ior, "radius", cfg.ior_params.ior_radius);
    read_param(ior, "strength", cfg.ior_params.ior_strength);
    read_param(ior, "decay", cfg.ior_params.ior_decay);
    read_param(ior, "object_cap", cfg.ior_params.object_cap);
  }
  if (const YAML::Node identification = node["identification"])
  {
    reject_unknown_keys(identification, {"confidence", "min_votes", "max_inspections", "dwell_frames"},
                        "attention_system.identification");
    read_param(identification, "confidence", cfg.identification_params.confidence);
    read_param(identification, "min_votes", cfg.identification_params.min_votes);
    read_param(identification, "max_inspections", cfg.identification_params.max_inspections);
    read_param(identification, "dwell_frames", cfg.identification_params.dwell_frames);
  }
  if (const YAML::Node belief = node["belief"])
  {
    reject_unknown_keys(belief,
                        {"model", "vocabulary", "null_prior", "miss_rate", "hazard", "claim", "reliability",
                         "size_jump", "position_jump", "event_relaxation"},
                        "attention_system.belief");
    LabelBelief::Params& params = cfg.object_store.belief;
    if (belief["model"])
    {
      const std::string model = belief["model"].as<std::string>();
      if (model != "votes" && model != "posterior")
      {
        throw std::runtime_error("attention_system.belief.model: '" + model + "' (known: votes, posterior)");
      }
      params.enabled = model == "posterior";
    }
    read_param(belief, "vocabulary", params.vocabulary);
    read_param(belief, "null_prior", params.null_prior);
    read_param(belief, "miss_rate", params.miss_rate);
    read_param(belief, "hazard", params.hazard);
    read_param(belief, "claim", params.claim);
    read_param(belief, "reliability", params.reliability);
    read_param(belief, "size_jump", params.size_jump);
    read_param(belief, "position_jump", params.position_jump);
    // One number for every kind of event, or a map by kind; a kind the map
    // leaves out keeps its value.
    if (const YAML::Node relaxation = belief["event_relaxation"])
    {
      if (relaxation.IsMap())
      {
        std::set<std::string> kinds;
        for (int kind = 0; kind < kTrackingEventKinds; ++kind)
        {
          kinds.insert(ObjectFileStore::event_name(static_cast<TrackingEvent>(kind)));
        }
        reject_unknown_keys(relaxation, kinds, "attention_system.belief.event_relaxation");
        for (int kind = 0; kind < kTrackingEventKinds; ++kind)
        {
          read_param(relaxation, ObjectFileStore::event_name(static_cast<TrackingEvent>(kind)),
                     params.event_relaxation[static_cast<size_t>(kind)]);
        }
      }
      else if (relaxation.IsScalar())
      {
        params.event_relaxation.fill(relaxation.as<double>());
      }
      else
      {
        throw std::runtime_error(
            "attention_system.belief.event_relaxation: a number for every kind of event, "
            "or a map by kind");
      }
    }
    const auto in_unit = [](double v, bool open) { return open ? v > 0.0 && v < 1.0 : v >= 0.0 && v <= 1.0; };
    const bool relaxations_in_unit = std::all_of(params.event_relaxation.begin(), params.event_relaxation.end(),
                                                 [&](double v) { return in_unit(v, false); });
    if (params.vocabulary < 1 || !in_unit(params.null_prior, true) || !in_unit(params.miss_rate, true) ||
        !in_unit(params.hazard, false) || !in_unit(params.claim, false) || params.claim <= 0.5 ||
        !relaxations_in_unit || !(params.reliability > 0.0 && params.reliability <= 1.0))
    {
      // claim > 0.5: two states can then never both be claimed.
      throw std::runtime_error(
          "attention_system.belief: vocabulary >= 1; null_prior and miss_rate in (0, 1); "
          "hazard and event_relaxation in [0, 1]; claim in (0.5, 1]; reliability in (0, 1]");
    }
    // A size ratio of 1 or less would call every frame a jump. (Written so
    // that a value that is not a number is refused too.)
    if (!(params.size_jump == 0.0 || params.size_jump > 1.0) || !(params.position_jump >= 0.0))
    {
      throw std::runtime_error(
          "attention_system.belief: size_jump is 0 (off) or above 1; position_jump is 0 (off) "
          "or above");
    }
    // The prior is where a belief starts and where forgetting takes it back to.
    // If it already met the claim, a label would be held without evidence and
    // no amount of forgetting could give it up. With one label in the
    // vocabulary that is the case unless null_prior is raised: the prior then
    // says how likely a file is on an object of that one class at all.
    if ((1.0 - params.null_prior) / params.vocabulary >= params.claim || params.null_prior >= params.claim)
    {
      throw std::runtime_error(
          "attention_system.belief: the prior must claim nothing: (1 - null_prior) / vocabulary "
          "and null_prior have to be below claim");
    }
  }
  // The profile decides: a key that cannot take effect is an error, not a
  // silent default (docs/FIXES_2026-12.md, under SYS-1).
  if (const YAML::Node belief = node["belief"])
  {
    const bool posterior = cfg.object_store.belief.enabled;
    if (!posterior && belief.size() > (belief["model"] ? 1u : 0u))
    {
      throw std::runtime_error(
          "attention_system.belief: the parameters have no effect with model: votes. Set "
          "model: posterior, or remove them");
    }
  }
  // Asked of the configuration as it stands, not of this text alone: the model
  // may have been set by an earlier call on the same configuration.
  if (cfg.object_store.belief.enabled)
  {
    const YAML::Node identification = node["identification"];
    for (const char* key : {"confidence", "min_votes", "max_inspections"})
    {
      if (identification && identification[key])
      {
        throw std::runtime_error(std::string("attention_system.identification.") + key +
                                 ": has no effect with belief.model: posterior, where a file is settled by "
                                 "belief.claim. Remove it");
      }
    }
  }
  if (node["controller"])
  {
    cfg.controller = parse_controller(node["controller"].as<std::string>());
  }
  if (const YAML::Node processors = node["processors"])
  {
    if (!processors.IsSequence())
    {
      throw std::runtime_error("attention_system.processors: expected a list, e.g. [face, region-descriptor]");
    }
    cfg.processors.clear();
    for (const auto& name : processors)
    {
      cfg.processors.push_back(name.as<std::string>());
    }
  }
  if (node["process_cadence"])
  {
    cfg.processor_cadence = parse_cadence(node["process_cadence"].as<std::string>());
  }
  read_param(node, "process_stride", cfg.process_stride);
  read_param(node, "process_repeat_frames", cfg.process_repeat_frames);
  read_param(node, "roi_margin", cfg.roi_margin);
  read_param(node, "mog2_width", cfg.mog2_width);
  read_param(node, "mog2_max_rois", cfg.mog2_max_rois);
  if (node["cluster_source"])
  {
    const std::string source = node["cluster_source"].as<std::string>();
    if (source != "saliency" && source != "field" && source != "external")
    {
      throw std::runtime_error("attention_system.cluster_source: '" + source + "' (known: saliency, field, external)");
    }
    cfg.cluster_source = source == "field"      ? Config::ClusterSource::Field
                         : source == "external" ? Config::ClusterSource::External
                                                : Config::ClusterSource::Saliency;
  }
  read_param(node, "external_masks", cfg.external_masks);
  read_param(node, "external_identity", cfg.external_identity);
  read_param(node, "external_min_pixels", cfg.external_min_pixels);
  if (cfg.cluster_source == Config::ClusterSource::External && cfg.external_masks.empty())
  {
    throw std::runtime_error("attention_system.cluster_source: external needs external_masks: <directory>");
  }
  read_param(node, "camera_compensation", cfg.camera_compensation);
  read_param(node, "camera_max_shift", cfg.camera_max_shift);
  read_param(node, "segment_fraction", cfg.segment_fraction);
  read_param(node, "segment_min", cfg.segment_min);
  read_param(node, "min_cluster_size", cfg.min_cluster_size);
  read_param(node, "segment_close", cfg.segment_close);
  read_param(node, "max_cluster_fraction", cfg.max_cluster_fraction);
  read_param(node, "proto_objects", cfg.proto_objects);
  read_param(node, "proto_min_contrast", cfg.proto_min_contrast);
  read_param(node, "proto_tolerance", cfg.proto_tolerance);
  read_param(node, "proto_window", cfg.proto_window);

  const YAML::Node files = node["object_files"];
  if (!files)
  {
    return;
  }
  reject_unknown_keys(
      files,
      {"correspondence", "feature_tolerance", "feature_gate", "merge_resolve_frames", "correspondence_radius",
       "features_by_name", "max_inactive_age", "motion_prediction", "appearance_matching", "appearance_weight",
       "persistent_identity", "reid_colour_gate", "reid_colour_veto", "gate_growth"},
      "attention_system.object_files");
  ObjectFileStore::Config& store = cfg.object_store;
  if (files["correspondence"])
  {
    const std::string rule = files["correspondence"].as<std::string>();
    if (rule != "position" && rule != "thesis")
    {
      throw std::runtime_error("attention_system.object_files.correspondence: '" + rule +
                               "' (known: position, thesis)");
    }
    store.rule = rule == "thesis" ? ObjectFileStore::Rule::Thesis : ObjectFileStore::Rule::Position;
  }
  read_param(files, "feature_tolerance", store.feature_tolerance);
  read_param(files, "feature_gate", store.feature_gate);
  read_param(files, "merge_resolve_frames", store.merge_resolve_frames);
  read_param(files, "features_by_name", store.features_by_name);
  read_param(files, "correspondence_radius", store.correspondence_radius);
  read_param(files, "max_inactive_age", store.max_inactive_age);
  read_param(files, "motion_prediction", store.motion_prediction);
  read_param(files, "appearance_matching", store.appearance_matching);
  read_param(files, "appearance_weight", store.appearance_weight);
  read_param(files, "persistent_identity", store.persistent_identity);
  read_param(files, "reid_colour_gate", store.reid_colour_gate);
  read_param(files, "reid_colour_veto", store.reid_colour_veto);
  read_param(files, "gate_growth", store.gate_growth);
}

AttentionSystem::Controller AttentionSystem::parse_controller(const std::string& name)
{
  for (const Controller controller :
       {Controller::Attention, Controller::None, Controller::Mog2, Controller::RandomWindow})
  {
    if (name == controller_name(controller))
    {
      return controller;
    }
  }
  throw std::runtime_error("Unknown controller '" + name + "' (expected: attention, none, mog2, random-window)");
}

const char* AttentionSystem::controller_name(Controller controller)
{
  switch (controller)
  {
  case Controller::Attention:
    return "attention";
  case Controller::None:
    return "none";
  case Controller::Mog2:
    return "mog2";
  case Controller::RandomWindow:
    return "random-window";
  }
  return "attention";
}

AttentionSystem::ProcessorCadence AttentionSystem::parse_cadence(const std::string& name)
{
  for (const ProcessorCadence cadence :
       {ProcessorCadence::PerDwell, ProcessorCadence::EveryFrame, ProcessorCadence::FullFrame})
  {
    if (name == cadence_name(cadence))
    {
      return cadence;
    }
  }
  throw std::runtime_error("Unknown process cadence '" + name + "' (expected: dwell, frame, full-frame)");
}

const char* AttentionSystem::cadence_name(ProcessorCadence cadence)
{
  switch (cadence)
  {
  case ProcessorCadence::PerDwell:
    return "dwell";
  case ProcessorCadence::EveryFrame:
    return "frame";
  case ProcessorCadence::FullFrame:
    return "full-frame";
  }
  return "dwell";
}

std::string AttentionSystem::config_yaml(const Config& cfg, bool with_scheduling)
{
  config::CanonicalYaml out;
  out.append(config::pipeline_yaml(cfg.pipeline, config::Reader::SecondStage));

  out.open("attention_system");
  out.put("behavior", cfg.behavior);
  out.open("ior");
  out.put("radius", cfg.ior_params.ior_radius);
  out.put("strength", cfg.ior_params.ior_strength);
  out.put("decay", cfg.ior_params.ior_decay);
  out.put("object_cap", cfg.ior_params.object_cap);
  out.close();
  // The text holds the keys that are read. Which rule says a file is settled
  // depends on the belief model: the vote counter reads confidence, min_votes
  // and max_inspections, the posterior reads belief.claim; a profile that sets
  // the other model's keys is refused.
  const LabelBelief::Params& belief = cfg.object_store.belief;
  out.open("identification");
  if (!belief.enabled)
  {
    out.put("confidence", cfg.identification_params.confidence);
    out.put("min_votes", cfg.identification_params.min_votes);
    out.put("max_inspections", cfg.identification_params.max_inspections);
  }
  out.put("dwell_frames", cfg.identification_params.dwell_frames);
  out.close();
  out.open("belief");
  out.put("model", belief.enabled ? "posterior" : "votes");
  if (belief.enabled)
  {
    out.put("vocabulary", belief.vocabulary);
    out.put("null_prior", belief.null_prior);
    out.put("miss_rate", belief.miss_rate);
    out.put("hazard", belief.hazard);
    out.put("claim", belief.claim);
    out.put("reliability", belief.reliability);
    out.put("size_jump", belief.size_jump);
    out.put("position_jump", belief.position_jump);
    out.open("event_relaxation");
    for (int kind = 0; kind < kTrackingEventKinds; ++kind)
    {
      out.put(ObjectFileStore::event_name(static_cast<TrackingEvent>(kind)),
              belief.event_relaxation[static_cast<size_t>(kind)]);
    }
    out.close();
  }
  out.close();
  out.put("processors", cfg.processors);
  out.put("roi_margin", cfg.roi_margin);
  if (with_scheduling)
  {
    out.put("controller", controller_name(cfg.controller));
    out.put("process_cadence", cadence_name(cfg.processor_cadence));
    out.put("process_stride", cfg.process_stride);
    out.put("process_repeat_frames", cfg.process_repeat_frames);
    out.put("mog2_width", cfg.mog2_width);
    out.put("mog2_max_rois", cfg.mog2_max_rois);
  }

  out.put("cluster_source", cfg.cluster_source == Config::ClusterSource::Field      ? "field"
                            : cfg.cluster_source == Config::ClusterSource::External ? "external"
                                                                                    : "saliency");
  out.put("external_masks", cfg.external_masks);
  out.put("external_identity", cfg.external_identity);
  out.put("external_min_pixels", cfg.external_min_pixels);
  out.put("camera_compensation", cfg.camera_compensation);
  out.put("camera_max_shift", cfg.camera_max_shift);
  out.put("segment_fraction", cfg.segment_fraction);
  out.put("segment_min", cfg.segment_min);
  out.put("min_cluster_size", cfg.min_cluster_size);
  out.put("segment_close", cfg.segment_close);
  out.put("max_cluster_fraction", cfg.max_cluster_fraction);
  out.put("proto_objects", cfg.proto_objects);
  out.put("proto_min_contrast", cfg.proto_min_contrast);
  out.put("proto_tolerance", cfg.proto_tolerance);
  out.put("proto_window", cfg.proto_window);

  const ObjectFileStore::Config& store = cfg.object_store;
  out.open("object_files");
  out.put("correspondence", store.rule == ObjectFileStore::Rule::Thesis ? "thesis" : "position");
  out.put("feature_tolerance", store.feature_tolerance);
  out.put("feature_gate", store.feature_gate);
  out.put("merge_resolve_frames", store.merge_resolve_frames);
  out.put("features_by_name", store.features_by_name);
  out.put("correspondence_radius", store.correspondence_radius);
  out.put("max_inactive_age", store.max_inactive_age);
  out.put("motion_prediction", store.motion_prediction);
  out.put("appearance_matching", store.appearance_matching);
  out.put("appearance_weight", store.appearance_weight);
  out.put("persistent_identity", store.persistent_identity);
  out.put("reid_colour_gate", store.reid_colour_gate);
  out.put("reid_colour_veto", store.reid_colour_veto);
  out.put("gate_growth", store.gate_growth);
  out.close();
  out.close();
  return out.str();
}

namespace
{
// The history channels follow the pipeline's fusion convention: with a
// fixed-scale fusion they clamp instead of min-max renormalising.
fusion::PriorityConfig priority_for(const pipeline::PipelineConfig& pipeline)
{
  fusion::PriorityConfig priority = pipeline.priority;
  priority.fixed_scale = fusion::keeps_feature_scale(pipeline.fusion);
  return priority;
}

ObjectFileStore::Config store_config(const AttentionSystem::Config& config)
{
  ObjectFileStore::Config store = config.object_store;
  store.identity_from_clusters =
      config.cluster_source == AttentionSystem::Config::ClusterSource::External && config.external_identity;
  return store;
}

// The identification behavior judges "settled" by the belief the store keeps,
// so it gets the store's parameters and not a second copy to keep in step.
Identification::Params identification_config(const AttentionSystem::Config& config)
{
  Identification::Params params = config.identification_params;
  params.belief = config.object_store.belief;
  return params;
}
} // namespace

AttentionSystem::AttentionSystem(const Config& config)
  : config_(config),
    pipeline_(config.pipeline),
    object_store_(store_config(config)),
    behavior_(create_behavior(config.behavior, config.ior_params, identification_config(config), config.random_seed)),
    history_(priority_for(config.pipeline))
{
  for (const auto& name : config_.processors)
  {
    processors_.push_back(create_processor(name));
  }
  if (config_.process_stride < 1)
  {
    throw std::runtime_error("process_stride must be >= 1");
  }
  if (config_.controller == Controller::None && config_.processor_cadence != ProcessorCadence::FullFrame)
  {
    throw std::runtime_error("controller 'none' is the detector-only baseline: use --process-cadence full-frame");
  }
  if (config_.controller != Controller::Attention && config_.processor_cadence == ProcessorCadence::FullFrame &&
      config_.controller != Controller::None)
  {
    throw std::runtime_error("--process-cadence full-frame only combines with controller 'attention' or 'none'");
  }
  window_rng_.seed(config_.random_seed);
  if (config_.cluster_source == Config::ClusterSource::External &&
      !std::filesystem::is_directory(config_.external_masks))
  {
    throw std::runtime_error("attention_system.external_masks: '" + config_.external_masks + "' is not a directory");
  }
  if (config_.cluster_source == Config::ClusterSource::Field)
  {
    const pipeline::PipelineConfig& p = config_.pipeline;
    selection::SelectionParams shared;
    shared.min_distance = p.peak_min_distance;
    shared.threshold = p.peak_threshold;
    shared.max_count = p.peak_max_count;
    const bool own_params = !p.selection_params_yaml.empty();
    field_ = selection::create_selection_strategy("neural-field", shared,
                                                  own_params ? YAML::Load(p.selection_params_yaml) : YAML::Node());
  }
}

namespace
{
// Per-channel median colour of an 8-bit image: the frame's figure-ground
// estimate (objects rarely cover half the view).
cv::Vec3f median_colour(const cv::Mat& image)
{
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  cv::Vec3f median(0.0f, 0.0f, 0.0f);
  for (int c = 0; c < std::min(3, static_cast<int>(channels.size())); ++c)
  {
    int hist[256] = {0};
    for (int y = 0; y < channels[c].rows; ++y)
    {
      const uchar* row = channels[c].ptr<uchar>(y);
      for (int x = 0; x < channels[c].cols; ++x)
      {
        ++hist[row[x]];
      }
    }
    const int half = static_cast<int>(channels[c].total() / 2);
    int seen = 0;
    int v = 0;
    while (v < 255 && seen + hist[v] <= half)
    {
      seen += hist[v++];
    }
    median[c] = static_cast<float>(v);
  }
  return median;
}

// Per-pixel colour distance (L2, 0-255 scale) of `image` to `colour`.
cv::Mat colour_distance(const cv::Mat& image, const cv::Vec3f& colour)
{
  std::vector<cv::Mat> channels;
  cv::split(image, channels);
  cv::Mat sum = cv::Mat::zeros(image.size(), CV_32F);
  for (int c = 0; c < std::min(3, static_cast<int>(channels.size())); ++c)
  {
    cv::Mat diff;
    channels[c].convertTo(diff, CV_32F, 1.0, -colour[c]);
    sum += diff.mul(diff);
  }
  cv::sqrt(sum, sum);
  return sum;
}

cv::Vec3f mean_colour(const cv::Mat& image, const cv::Mat& mask)
{
  const cv::Scalar m = cv::mean(image, mask);
  return cv::Vec3f(static_cast<float>(m[0]), static_cast<float>(m[1]), static_cast<float>(m[2]));
}
} // namespace

std::vector<Cluster> AttentionSystem::proto_objects(const cv::Mat& region, const cv::Mat& image, const Cluster& cluster,
                                                    const cv::Vec3f& ground) const
{
  // A fill covering more than this share of its window has flooded the
  // background rather than traced an object.
  constexpr double kLeakFraction = 0.6;
  constexpr int kMaxObjectsPerCluster = 4;

  const int mx = static_cast<int>(config_.proto_window * cluster.bbox.width);
  const int my = static_cast<int>(config_.proto_window * cluster.bbox.height);
  const cv::Rect window =
      cv::Rect(cluster.bbox.x - mx, cluster.bbox.y - my, cluster.bbox.width + 2 * mx, cluster.bbox.height + 2 * my) &
      cv::Rect(0, 0, image.cols, image.rows);
  const cv::Mat distance = colour_distance(image, ground);
  cv::Mat remaining = region.clone();
  std::vector<Cluster> objects;
  bool untextured = false; // a figure seed that wouldn't grow (texture): keep the salient cluster
  for (int i = 0; i < kMaxObjectsPerCluster && cv::countNonZero(remaining) >= config_.min_cluster_size; ++i)
  {
    double contrast = 0.0;
    cv::Point seed;
    cv::minMaxLoc(distance, nullptr, &contrast, nullptr, &seed, remaining);
    if (contrast < config_.proto_min_contrast)
    {
      break; // nothing left that stands out from the ground
    }
    cv::Mat roi = image(window).clone(); // floodFill wants a mutable image even with MASK_ONLY
    cv::Mat fill = cv::Mat::zeros(window.height + 2, window.width + 2, CV_8U);
    const double t = config_.proto_tolerance;
    cv::floodFill(roi, fill, seed - window.tl(), cv::Scalar(), nullptr, cv::Scalar(t, t, t), cv::Scalar(t, t, t),
                  8 | cv::FLOODFILL_MASK_ONLY | cv::FLOODFILL_FIXED_RANGE | (255 << 8));
    const cv::Mat grown = fill(cv::Rect(1, 1, window.width, window.height));
    cv::Mat grown_full = cv::Mat::zeros(region.size(), CV_8U);
    grown.copyTo(grown_full(window));
    remaining.setTo(0, grown_full);
    remaining.at<uchar>(seed) = 0; // progress even if the fill were empty
    const int area = cv::countNonZero(grown);
    if (area > kLeakFraction * window.area())
    {
      continue; // flooded the window: background
    }
    if (area < config_.min_cluster_size)
    {
      untextured = true;
      continue;
    }
    Cluster object = cluster;
    const cv::Moments m = cv::moments(grown, true);
    object.size = area;
    object.bbox = cv::boundingRect(grown) + window.tl();
    object.centroid =
        cv::Point(static_cast<int>(m.m10 / m.m00 + 0.5) + window.x, static_cast<int>(m.m01 / m.m00 + 0.5) + window.y);
    object.appearance = mean_colour(image, grown_full);
    objects.push_back(object);
  }
  if (objects.empty() && untextured)
  {
    objects.push_back(cluster);
  }
  return objects;
}

std::vector<std::string> AttentionSystem::feature_names() const
{
  std::vector<std::string> names;
  names.reserve(pipeline_.get_features().size());
  for (const auto& feature : pipeline_.get_features())
  {
    names.push_back(feature.name);
  }
  return names;
}

std::vector<float> AttentionSystem::feature_means(const cv::Mat& region) const
{
  std::vector<float> means;
  for (const auto& feature : pipeline_.get_features())
  {
    if (feature.data.empty())
    {
      means.push_back(0.0f);
      continue;
    }
    cv::Mat mask = region;
    if (mask.size() != feature.data.size())
    {
      cv::resize(region, mask, feature.data.size(), 0, 0, cv::INTER_NEAREST);
    }
    means.push_back(static_cast<float>(cv::mean(feature.data, mask)[0]));
  }
  return means;
}

std::vector<float> AttentionSystem::feature_means(const cv::Mat& region_in_box, const cv::Rect& box,
                                                  const cv::Size& map_size) const
{
  // Same sums as feature_means(full-size mask): cv::mean visits the masked pixels in row-major
  // order either way, so restricting to the box only skips pixels that contribute nothing.
  std::vector<float> means;
  cv::Mat full_mask;
  for (const auto& feature : pipeline_.get_features())
  {
    if (feature.data.empty())
    {
      means.push_back(0.0f);
      continue;
    }
    if (feature.data.size() == map_size)
    {
      means.push_back(static_cast<float>(cv::mean(feature.data(box), region_in_box)[0]));
      continue;
    }
    // A feature map at another resolution: resample the mask, as the full-size path does
    if (full_mask.empty())
    {
      full_mask = cv::Mat::zeros(map_size, CV_8U);
      region_in_box.copyTo(full_mask(box));
    }
    cv::Mat mask;
    cv::resize(full_mask, mask, feature.data.size(), 0, 0, cv::INTER_NEAREST);
    means.push_back(static_cast<float>(cv::mean(feature.data, mask)[0]));
  }
  return means;
}

std::vector<Cluster> AttentionSystem::field_clusters(const cv::Mat& saliency)
{
  std::vector<Cluster> clusters;
  const auto* field = dynamic_cast<const selection::NeuralFieldSelection*>(field_.get());
  if (field == nullptr || saliency.empty())
  {
    return clusters;
  }
  const cv::Mat& image = pipeline_.get_frame().image;
  const bool have_image = !image.empty() && image.size() == saliency.size();
  const std::vector<std::string> names = feature_names();
  for (const auto& active : field->track(saliency, field_activity_))
  {
    Cluster cluster;
    cluster.centroid =
        cv::Point(static_cast<int>(active.centroid.x + 0.5f), static_cast<int>(active.centroid.y + 0.5f));
    cluster.centroid_exact = active.centroid;
    cluster.bbox = active.bbox;
    cluster.size = active.size;
    // Everything below is a mean over the cluster's mask: restricted to its bounding box, the
    // sums are the same and the work is the cluster's area instead of the frame's.
    const cv::Rect box = active.bbox & cv::Rect(0, 0, saliency.cols, saliency.rows);
    const cv::Mat mask_in_box = active.mask(box);
    cluster.mean_saliency = static_cast<float>(cv::mean(saliency(box), mask_in_box)[0]);
    if (have_image)
    {
      cluster.appearance = mean_colour(image(box), mask_in_box);
    }
    cluster.features = feature_means(mask_in_box, box, saliency.size());
    cluster.feature_names = names;
    clusters.push_back(cluster);
  }
  return clusters;
}

std::vector<Cluster> AttentionSystem::external_clusters(const cv::Mat& saliency, const std::string& frame_stem)
{
  std::vector<Cluster> clusters;
  if (saliency.empty() || frame_stem.empty())
  {
    return clusters;
  }
  const std::filesystem::path path = std::filesystem::path(config_.external_masks) / (frame_stem + ".png");
  if (!std::filesystem::exists(path))
  {
    return clusters; // no label image for this frame: no objects
  }
  cv::Mat ids = cv::imread(path.string(), cv::IMREAD_UNCHANGED);
  if (ids.empty() || ids.type() != CV_8UC1)
  {
    throw std::runtime_error("external mask " + path.string() +
                             " must be an 8-bit single-channel label image (palette PNGs read as colour)");
  }
  if (ids.size() != saliency.size())
  {
    cv::resize(ids, ids, saliency.size(), 0, 0, cv::INTER_NEAREST); // ids must not blend
  }
  const cv::Mat& image = pipeline_.get_frame().image;
  const bool have_image = !image.empty() && image.size() == saliency.size();
  std::vector<int> pixels(256, 0);
  for (int y = 0; y < ids.rows; ++y)
  {
    const uchar* row = ids.ptr<uchar>(y);
    for (int x = 0; x < ids.cols; ++x)
    {
      ++pixels[row[x]];
    }
  }
  const std::vector<std::string> names = feature_names();
  for (int id = 1; id < 256; ++id)
  {
    if (pixels[id] == 0 || pixels[id] < config_.external_min_pixels)
    {
      continue;
    }
    const cv::Mat region = (ids == id);
    const cv::Moments m = cv::moments(region, true);
    Cluster cluster;
    cluster.identity = id;
    cluster.size = pixels[id];
    cluster.bbox = cv::boundingRect(region);
    cluster.centroid_exact = cv::Point2f(static_cast<float>(m.m10 / m.m00), static_cast<float>(m.m01 / m.m00));
    cluster.centroid =
        cv::Point(static_cast<int>(cluster.centroid_exact.x + 0.5f), static_cast<int>(cluster.centroid_exact.y + 0.5f));
    cluster.mean_saliency = static_cast<float>(cv::mean(saliency, region)[0]);
    if (have_image)
    {
      cluster.appearance = mean_colour(image, region);
    }
    cluster.features = feature_means(region);
    cluster.feature_names = names; // as the other two sources: object_files.features_by_name needs them
    clusters.push_back(cluster);
  }
  return clusters;
}

std::vector<Cluster> AttentionSystem::segment(const cv::Mat& saliency) const
{
  return segment(saliency, pipeline_.get_frame().image);
}

std::vector<Cluster> AttentionSystem::segment(const cv::Mat& saliency, const cv::Mat& image) const
{
  std::vector<Cluster> clusters;
  if (saliency.empty())
  {
    return clusters;
  }

  double max_val = 0.0;
  cv::minMaxLoc(saliency, nullptr, &max_val);
  if (max_val <= 0.0)
  {
    return clusters; // nothing salient this frame
  }

  const double thresh = std::max(static_cast<double>(config_.segment_min), config_.segment_fraction * max_val);
  cv::Mat mask = saliency > thresh; // CV_8U
  if (config_.segment_close > 0)
  {
    // Bridge an object's fragments (e.g. a moving disk's leading and trailing
    // onset crescents) into one cluster, hence one object file.
    const int k = 2 * config_.segment_close + 1;
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k)));
  }
  const int max_area = config_.max_cluster_fraction > 0.0f
                           ? static_cast<int>(config_.max_cluster_fraction * static_cast<float>(mask.total()))
                           : std::numeric_limits<int>::max();

  // The native frame, at saliency resolution, gives each cluster an appearance
  // descriptor (mean colour) for identity-stable correspondence (M12) — computed
  // only over the already-selected regions, at no extra segmentation cost.
  const bool have_image = !image.empty() && image.size() == saliency.size();
  const bool proto = config_.proto_objects && have_image && image.depth() == CV_8U;
  const cv::Vec3f ground = proto ? median_colour(image) : cv::Vec3f();
  const std::vector<std::string> names = feature_names();

  cv::Mat labels, stats, centroids;
  const int num_labels = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8, CV_32S);
  for (int label = 1; label < num_labels; ++label) // 0 == background
  {
    const int area = stats.at<int>(label, cv::CC_STAT_AREA);
    if (area < config_.min_cluster_size || area > max_area)
    {
      continue; // too small to track, or too large to be an object
    }
    Cluster cluster;
    cluster.size = area;
    cluster.bbox = cv::Rect(stats.at<int>(label, cv::CC_STAT_LEFT), stats.at<int>(label, cv::CC_STAT_TOP),
                            stats.at<int>(label, cv::CC_STAT_WIDTH), stats.at<int>(label, cv::CC_STAT_HEIGHT));
    cluster.centroid = cv::Point(static_cast<int>(centroids.at<double>(label, 0) + 0.5),
                                 static_cast<int>(centroids.at<double>(label, 1) + 0.5));
    // Means over the component, evaluated inside its bounding box (same sums, area instead of frame)
    const cv::Rect box = cluster.bbox;
    const cv::Mat region_in_box = (labels(box) == label);
    cluster.mean_saliency = static_cast<float>(cv::mean(saliency(box), region_in_box)[0]);
    if (have_image)
    {
      cluster.appearance = mean_colour(image(box), region_in_box);
    }
    cluster.features = feature_means(region_in_box, box, saliency.size());
    cluster.feature_names = names;
    if (proto)
    {
      cv::Mat region = cv::Mat::zeros(saliency.size(), CV_8U); // the proto-object step wants the full-size mask
      region_in_box.copyTo(region(box));
      for (const auto& object : proto_objects(region, image, cluster, ground))
      {
        clusters.push_back(object);
      }
    }
    else
    {
      clusters.push_back(cluster);
    }
  }
  if (proto)
  {
    // Fragments of one object grow into the same proto-object: keep the most
    // salient of any heavily overlapping pair, or of a pair where one sits
    // mostly inside the other and looks the same (a partial growth). A
    // different-looking object inside another's box (a phone in a hand) stays.
    std::stable_sort(clusters.begin(), clusters.end(),
                     [](const Cluster& a, const Cluster& b) { return a.mean_saliency > b.mean_saliency; });
    std::vector<Cluster> kept;
    for (const auto& c : clusters)
    {
      const bool duplicate = std::any_of(
          kept.begin(), kept.end(),
          [&](const Cluster& k)
          {
            const double inter = (c.bbox & k.bbox).area();
            const double uni = c.bbox.area() + k.bbox.area() - inter;
            const double smaller = std::min(c.bbox.area(), k.bbox.area());
            const bool alike = cv::norm(c.appearance - k.appearance) < config_.object_store.reid_colour_gate;
            return (uni > 0.0 && inter / uni > 0.5) || (smaller > 0.0 && inter >= 0.8 * smaller && alike);
          });
      if (!duplicate)
      {
        kept.push_back(c);
      }
    }
    clusters = std::move(kept);
  }
  return clusters;
}

namespace
{
using SteadyClock = std::chrono::steady_clock;
long long ns_since(SteadyClock::time_point t)
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t).count();
}
} // namespace

void AttentionSystem::process_second_stage()
{
  stage2_timing_ = StageTimingNs();
  const auto t_total = SteadyClock::now();
  has_focus_ = false;
  if (config_.action_mode == ActionMode::Feature)
  {
    return; // saliency only
  }

  // M17: the map the second stage sees is the priority map — the pipeline's
  // (already top-down-adjusted) saliency plus the history/value channels.
  // With inactive channels this is the pipeline map untouched.
  auto t_stage = SteadyClock::now();
  compensate_camera();
  stage2_timing_.camera_ns = ns_since(t_stage);
  t_stage = SteadyClock::now();
  const cv::Mat priority = history_.apply(pipeline_.get_saliency_map().map, object_store_.active_files());
  std::vector<Cluster> clusters;
  switch (config_.cluster_source)
  {
  case Config::ClusterSource::Field:
    clusters = field_clusters(priority);
    break;
  case Config::ClusterSource::External:
    clusters = external_clusters(priority, std::filesystem::path(pipeline_.get_frame().source_path).stem().string());
    break;
  default:
    clusters = segment(priority);
  }
  stage2_timing_.clusters_ns = ns_since(t_stage);
  t_stage = SteadyClock::now();
  object_store_.update(clusters, frame_index_);
  object_store_.decay_values(config_.pipeline.priority.object_value_decay);
  stage2_timing_.update_ns = ns_since(t_stage);
  t_stage = SteadyClock::now();

  const ObjectFile* focus = behavior_->select_focus(object_store_, frame_index_);
  if (focus != nullptr)
  {
    current_focus_.frame = frame_index_;
    current_focus_.label = focus->label;
    current_focus_.location = focus->centroid;
    current_focus_.bbox = focus->bbox;
    current_focus_.saliency = focus->saliency;
    has_focus_ = true;
    scanpath_.push_back(current_focus_);
    // M17 facilitation: being selected accrues value on the object file
    // (rewards from a task arrive via ObjectFileStore::add_value).
    object_store_.add_value(focus->label, config_.pipeline.priority.object_value_per_selection);
  }
  for (auto& shadow : shadows_)
  {
    if (const ObjectFile* sf = shadow.behavior->select_focus(object_store_, frame_index_))
    {
      Focus entry;
      entry.frame = frame_index_;
      entry.label = sf->label;
      entry.location = sf->centroid;
      entry.bbox = sf->bbox;
      entry.saliency = sf->saliency;
      shadow.scanpath.push_back(entry);
    }
  }
  history_.decay_and_record(has_focus_ ? current_focus_.location : cv::Point(), priority.size(), has_focus_);
  stage2_timing_.behavior_ns = ns_since(t_stage);

  t_stage = SteadyClock::now();
  run_processors();
  stage2_timing_.processors_ns = ns_since(t_stage);
  stage2_timing_.total_ns = ns_since(t_total);
}

void AttentionSystem::compensate_camera()
{
  last_camera_shift_ = cv::Point2f(0, 0);
  if (!config_.camera_compensation)
  {
    return;
  }
  const cv::Mat& image = pipeline_.get_frame().image;
  if (image.empty())
  {
    return;
  }
  // Phase correlation at a reduced size gives the frame's global translation
  cv::Mat gray;
  if (image.channels() == 3)
  {
    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
  }
  else
  {
    gray = image;
  }
  const double factor = std::min(1.0, 256.0 / std::max(gray.cols, gray.rows));
  cv::Mat small;
  cv::resize(gray, small, cv::Size(), factor, factor, cv::INTER_AREA);
  small.convertTo(small, CV_32F);
  if (!previous_gray_.empty() && previous_gray_.size() == small.size())
  {
    cv::Mat window;
    cv::createHanningWindow(window, small.size(), CV_32F);
    // A scene point at p in the previous frame is at p + shift in this one
    const cv::Point2d shift = cv::phaseCorrelate(previous_gray_, small, window);
    const cv::Point2f in_image(static_cast<float>(shift.x / factor), static_cast<float>(shift.y / factor));
    const float limit = config_.camera_max_shift * std::max(image.cols, image.rows);
    if (std::abs(in_image.x) < limit && std::abs(in_image.y) < limit)
    {
      last_camera_shift_ = in_image;
      object_store_.displace(in_image);
      behavior_->displace(in_image);
      for (auto& shadow : shadows_)
      {
        shadow.behavior->displace(in_image);
      }
      history_.displace(in_image);
      if (!field_activity_.empty())
      {
        // The field is at its own resolution (the thesis's displacefield())
        const double field_factor = static_cast<double>(field_activity_.cols) / pipeline_.get_saliency_map().map.cols;
        const cv::Mat warp =
            (cv::Mat_<double>(2, 3) << 1, 0, in_image.x * field_factor, 0, 1, in_image.y * field_factor);
        cv::Mat moved;
        const cv::Scalar resting(field_activity_.at<float>(0, 0));
        cv::warpAffine(field_activity_, moved, warp, field_activity_.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                       resting);
        field_activity_ = moved;
      }
    }
  }
  previous_gray_ = small;
}

void AttentionSystem::fire_processors(const ObjectFile& object, const cv::Mat& image, const cv::Rect& box)
{
  const cv::Mat roi = box.area() > 0 ? image(box) : cv::Mat();
  for (const auto& processor : processors_)
  {
    Annotation annotation = run_processor(*processor, object, roi, box.tl(), frame_index_);
    annotation.roi = box; // the ROI sizes of one arm parameterise the random-window control of another
    record_annotation(annotation);
  }
}

void AttentionSystem::run_processors()
{
  if (processors_.empty())
  {
    return;
  }

  const cv::Mat& image = pipeline_.get_frame().image;
  if (image.empty())
  {
    return;
  }

  // The FullFrame baseline: every processor over the entire frame — what
  // recognition costs without attention gating (H2's comparison arm;
  // annotations carry object_label -1). process_stride thins it to every k-th
  // frame: the temporal-subsampling control.
  if (config_.processor_cadence == ProcessorCadence::FullFrame)
  {
    if (frame_index_ % config_.process_stride != 0)
    {
      return;
    }
    ObjectFile whole_frame;
    whole_frame.label = -1;
    whole_frame.bbox = cv::Rect(0, 0, image.cols, image.rows);
    fire_processors(whole_frame, image, whole_frame.bbox);
    return;
  }

  // Gated: processors see only the focus ROI. PerDwell fires when the focus
  // settles on an object (a new visit) and re-fires every process_repeat_frames
  // while the focus stays put — a continuously held focus is a sequence of
  // attentive computations, not one; EveryFrame re-fires every focused frame.
  if (!has_focus_)
  {
    last_processed_label_ = -1; // losing the focus ends the dwell
    return;
  }
  if (config_.processor_cadence == ProcessorCadence::PerDwell && current_focus_.label == last_processed_label_)
  {
    ++frames_since_processed_;
    if (frames_since_processed_ < std::max(1, config_.process_repeat_frames))
    {
      return;
    }
  }
  last_processed_label_ = current_focus_.label;
  frames_since_processed_ = 0;

  // Expand the tight object bbox by a margin — detectors want context around
  // the object (HOG's person window includes background around the person).
  const ObjectFile* focus = object_store_.find_active(current_focus_.label);
  if (focus == nullptr)
  {
    return;
  }
  cv::Rect box = focus->bbox;
  const int mx = static_cast<int>(box.width * config_.roi_margin);
  const int my = static_cast<int>(box.height * config_.roi_margin);
  box += cv::Point(-mx, -my);
  box += cv::Size(2 * mx, 2 * my);
  box &= cv::Rect(0, 0, image.cols, image.rows);
  fire_processors(*focus, image, box);
}

std::vector<cv::Rect> AttentionSystem::mog2_rois(const cv::Mat& image)
{
  // The standard fixed-camera gate: background model -> foreground mask ->
  // open (speckle) / close (fragments of one body) -> connected components.
  // Works at a reduced width, as deployments do, because MOG2 on full-size
  // frames would otherwise dominate the cost it is meant to save.
  if (mog2_.empty())
  {
    mog2_ = cv::createBackgroundSubtractorMOG2(500, 16.0, true);
  }
  const double scale = std::min(1.0, static_cast<double>(config_.mog2_width) / image.cols);
  cv::Mat small;
  if (scale < 1.0)
  {
    cv::resize(image, small, cv::Size(), scale, scale, cv::INTER_AREA);
  }
  else
  {
    small = image;
  }
  cv::Mat fg;
  mog2_->apply(small, fg);
  cv::threshold(fg, fg, 200, 255, cv::THRESH_BINARY); // 127 marks shadow: not foreground
  cv::morphologyEx(fg, fg, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
  cv::morphologyEx(fg, fg, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));

  // The same min-size policy as the attention arm (min_cluster_size native px).
  const int min_area = std::max(4, static_cast<int>(config_.min_cluster_size * scale * scale));
  cv::Mat labels, stats, centroids;
  const int n = cv::connectedComponentsWithStats(fg, labels, stats, centroids, 8, CV_32S);
  std::vector<std::pair<int, cv::Rect>> components;
  for (int i = 1; i < n; ++i)
  {
    const int area = stats.at<int>(i, cv::CC_STAT_AREA);
    if (area < min_area)
    {
      continue;
    }
    const cv::Rect small_box(stats.at<int>(i, cv::CC_STAT_LEFT), stats.at<int>(i, cv::CC_STAT_TOP),
                             stats.at<int>(i, cv::CC_STAT_WIDTH), stats.at<int>(i, cv::CC_STAT_HEIGHT));
    components.emplace_back(area, small_box);
  }
  std::stable_sort(components.begin(), components.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  if (static_cast<int>(components.size()) > config_.mog2_max_rois)
  {
    components.resize(config_.mog2_max_rois);
  }
  std::vector<cv::Rect> rois;
  for (const auto& component : components)
  {
    cv::Rect box(static_cast<int>(component.second.x / scale), static_cast<int>(component.second.y / scale),
                 static_cast<int>(component.second.width / scale), static_cast<int>(component.second.height / scale));
    const int mx = static_cast<int>(box.width * config_.roi_margin); // same margin policy as the attention arm
    const int my = static_cast<int>(box.height * config_.roi_margin);
    box += cv::Point(-mx, -my);
    box += cv::Size(2 * mx, 2 * my);
    box &= cv::Rect(0, 0, image.cols, image.rows);
    if (box.area() > 0)
    {
      rois.push_back(box);
    }
  }
  return rois;
}

std::vector<cv::Rect> AttentionSystem::window_rois(const cv::Mat& image)
{
  std::vector<cv::Rect> rois;
  for (const auto& w : config_.window_schedule)
  {
    if (w.frame != frame_index_)
    {
      continue;
    }
    const int width = std::min(w.width, image.cols);
    const int height = std::min(w.height, image.rows);
    std::uniform_int_distribution<int> px(0, image.cols - width);
    std::uniform_int_distribution<int> py(0, image.rows - height);
    const int x = px(window_rng_); // sequenced: argument evaluation order is unspecified
    const int y = py(window_rng_);
    rois.emplace_back(x, y, width, height);
  }
  return rois;
}

void AttentionSystem::process_stream_baseline(pipeline::FrameSource& source, const FocusCallback& on_frame)
{
  using Clock = std::chrono::steady_clock;
  mog2_.release();
  window_rng_.seed(config_.random_seed);
  core::Frame frame;
  while (source.next(frame))
  {
    const cv::Mat& image = frame.image;
    ++cost_.frames;
    cost_.frame_pixels += static_cast<long long>(image.total());
    std::vector<cv::Rect> rois;
    const auto t0 = Clock::now();
    switch (config_.controller)
    {
    case Controller::None:
      if (frame_index_ % config_.process_stride == 0)
      {
        rois.emplace_back(0, 0, image.cols, image.rows);
      }
      break;
    case Controller::Mog2:
      rois = mog2_rois(image);
      break;
    case Controller::RandomWindow:
      rois = window_rois(image);
      break;
    case Controller::Attention:
      break;
    }
    cost_.controller_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    ObjectFile none;
    none.label = -1;
    for (const auto& box : rois)
    {
      none.bbox = box;
      fire_processors(none, image, box);
    }
    if (on_frame)
    {
      on_frame(*this);
    }
    ++frame_index_;
  }
}

void AttentionSystem::record_annotation(const Annotation& annotation)
{
  if (annotation.object_label >= 0)
  {
    object_store_.record_result(annotation.object_label, annotation.class_label, annotation.confidence,
                                annotation.object_version);
  }
  // Keep the log bounded: a long-running live session records annotations
  // every frame and would otherwise grow without limit. Dropping the oldest
  // half keeps recent history; label memory and stats are unaffected.
  constexpr size_t kMaxAnnotationLog = 100000;
  if (annotations_.size() >= kMaxAnnotationLog)
  {
    annotations_.erase(annotations_.begin(), annotations_.begin() + kMaxAnnotationLog / 2);
  }
  annotations_.push_back(annotation);

  ProcessorStats& stats = processor_stats_[annotation.processor];
  stats.calls += 1;
  stats.pixels += annotation.pixels;
  stats.ms += annotation.ms;
  cost_.detector_calls += 1;
  cost_.detector_pixels += annotation.pixels;
  cost_.detector_ms += annotation.ms;
}

void AttentionSystem::add_shadow_behavior(const std::string& tag, const std::string& behavior,
                                          const IorBehavior::Params& ior_params)
{
  // A shadow runs on the same object files as the main behavior, so it reads
  // the same belief. Its other identification parameters are the defaults, as
  // before: a shadow has no keys of its own for them.
  Identification::Params identification;
  identification.belief = config_.object_store.belief;
  shadows_.push_back({tag, create_behavior(behavior, ior_params, identification), {}, ior_params});
}

void AttentionSystem::reset_stage2()
{
  object_store_.reset();
  behavior_->reset();
  for (auto& shadow : shadows_)
  {
    shadow.behavior->reset();
    shadow.scanpath.clear();
  }
  scanpath_.clear();
  has_focus_ = false;
  frame_index_ = 0;
  annotations_.clear();
  processor_stats_.clear();
  cost_ = RunCost{};
  last_processed_label_ = -1;
  frames_since_processed_ = 0;
  history_.reset();
  field_activity_ = cv::Mat();
  previous_gray_ = cv::Mat();
  last_camera_shift_ = cv::Point2f(0, 0);
}

void AttentionSystem::reset()
{
  pipeline_.reset_state();
  reset_stage2();
}

void AttentionSystem::process_frame(const cv::Mat& image, const std::string& source_name)
{
  pipeline_.load_image(image, source_name);
  pipeline_.process();
  process_second_stage();
  ++frame_index_;
}

namespace
{
// Times the gap between a frame being handed over and the pipeline callback:
// that gap is stage 1 (features -> fusion -> saliency), which the decode time
// of the source itself must not be charged to.
class TimedSource : public pipeline::FrameSource
{
 public:
  explicit TimedSource(pipeline::FrameSource& inner) : inner_(inner) {}
  bool next(core::Frame& frame) override
  {
    const bool ok = inner_.next(frame);
    returned_ = std::chrono::steady_clock::now();
    return ok;
  }
  std::chrono::steady_clock::time_point returned() const { return returned_; }

 private:
  pipeline::FrameSource& inner_;
  std::chrono::steady_clock::time_point returned_;
};
} // namespace

void AttentionSystem::process_stream(pipeline::FrameSource& source, const FocusCallback& on_frame)
{
  // pipeline_.process_stream resets the pipeline RunState itself; reset only
  // the second-stage state here.
  reset_stage2();

  if (config_.controller != Controller::Attention)
  {
    process_stream_baseline(source, on_frame);
    return;
  }

  using Clock = std::chrono::steady_clock;
  TimedSource timed(source);
  pipeline_.process_stream(
      timed,
      [&](pipeline::AttentionPipeline& /*p*/)
      {
        const auto t_stage1_done = Clock::now();
        const double detector_before = cost_.detector_ms;
        process_second_stage();
        const auto t_stage2_done = Clock::now();
        const double stage1 = std::chrono::duration<double, std::milli>(t_stage1_done - timed.returned()).count();
        const double stage2 = std::chrono::duration<double, std::milli>(t_stage2_done - t_stage1_done).count();
        // The processors run inside the second stage but are the detector's cost, not the controller's.
        cost_.controller_ms += stage1 + std::max(0.0, stage2 - (cost_.detector_ms - detector_before));
        ++cost_.frames;
        cost_.frame_pixels += static_cast<long long>(pipeline_.get_frame().image.total());
        if (on_frame)
        {
          on_frame(*this);
        }
        ++frame_index_;
      });
}

} // namespace system
} // namespace attention
