#include "attention/features/feature_registry.h"
#include "attention/config/yaml_reader.h"
#include "attention/features/boolean_map_feature.h"
#include "attention/features/color_feature.h"
#include "attention/features/eccentricity_feature.h"
#include "attention/features/face_feature.h"
#include "attention/features/frequency_tuned_feature.h"
#include "attention/features/image_signature_feature.h"
#include "attention/features/intensity_feature.h"
#include "attention/features/minimum_barrier_feature.h"
#include "attention/features/munsell_color_feature.h"
#include "attention/features/onset_feature.h"
#include "attention/features/orientation_feature.h"
#include "attention/features/phase_spectrum_feature.h"
#include "attention/features/spectral_residual_feature.h"
#include "attention/features/stereo_feature.h"
#include "attention/features/symmetry_feature.h"
#include <sstream>
#include <stdexcept>
#include <yaml-cpp/yaml.h>

namespace attention
{
namespace features
{

FeatureRegistry& FeatureRegistry::instance()
{
  static FeatureRegistry registry;
  return registry;
}

void FeatureRegistry::add(const std::string& type, Factory factory)
{
  factories_[type] = std::move(factory);
}

std::unique_ptr<FeatureExtractor> FeatureRegistry::create(const std::string& type, const YAML::Node& params) const
{
  auto it = factories_.find(type);
  if (it == factories_.end())
  {
    std::ostringstream msg;
    msg << "Unknown feature type '" << type << "'. Available features:";
    for (const auto& name : available())
    {
      msg << " " << name;
    }
    throw std::runtime_error(msg.str());
  }
  return it->second(params);
}

std::vector<std::string> FeatureRegistry::available() const
{
  std::vector<std::string> names;
  for (const auto& pair : factories_)
  {
    names.push_back(pair.first);
  }
  return names;
}

using config::read_param;
using config::reject_unknown_keys;

namespace
{

// `exclusivity: 1.1` (+ optional `exclusivity_mode: exponential | power`) —
// shared by the features that categorize their segments (thesis §5.5.3).
void read_exclusivity(const YAML::Node& params, Exclusivity& exclusivity)
{
  std::string mode;
  read_param(params, "exclusivity_mode", mode);
  if (!mode.empty())
  {
    exclusivity.mode = Exclusivity::parse_mode(mode);
    // "off" differs per mode (c = 1 vs p = 0)
    exclusivity.strength = exclusivity.mode == Exclusivity::Mode::Power ? 0.0f : 1.0f;
  }
  read_param(params, "exclusivity", exclusivity.strength);
}

} // namespace

void register_builtin_features()
{
  static bool registered = false;
  if (registered)
  {
    return;
  }
  registered = true;

  auto& registry = FeatureRegistry::instance();

  registry.add("color",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"pyramid_levels", "normalize_channels", "channel"},
                                     "features.color.params");
                 ColorFeature::Config config;
                 read_param(params, "pyramid_levels", config.pyramid_levels);
                 read_param(params, "normalize_channels", config.normalize_channels);
                 read_param(params, "channel", config.channel);
                 return std::make_unique<ColorFeature>(config);
               });

  // The dissertation's colour feature (MTM/Munsell segmentation contrast,
  // §5.3.2). `color` above is the reimplementation's Itti-Koch-style feature;
  // configs/thesis/thesis.yaml selects this one instead.
  registry.add("color-munsell",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(
                     params,
                     {"max_working_size", "threshold", "threshold_sigma", "attribute_threshold", "min_segment",
                      "max_segment", "max_contrast", "sigmoid_beta", "exclusivity", "exclusivity_mode"},
                     "features.color-munsell.params");
                 MunsellColorFeature::Config config;
                 read_param(params, "max_working_size", config.max_working_size);
                 read_param(params, "threshold", config.threshold);
                 read_param(params, "threshold_sigma", config.threshold_sigma);
                 read_param(params, "attribute_threshold", config.attribute_threshold);
                 read_param(params, "min_segment", config.min_segment);
                 read_param(params, "max_segment", config.max_segment);
                 read_param(params, "max_contrast", config.max_contrast);
                 read_param(params, "sigmoid_beta", config.sigmoid_beta);
                 read_exclusivity(params, config.exclusivity);
                 return std::make_unique<MunsellColorFeature>(config);
               });

  registry.add("intensity",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"pyramid_levels"}, "features.intensity.params");
                 IntensityFeature::Config config;
                 read_param(params, "pyramid_levels", config.pyramid_levels);
                 return std::make_unique<IntensityFeature>(config);
               });

  registry.add("orientation",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(
                     params, {"num_orientations", "wavelength", "bandwidth", "compute_at_scale", "only_orientation"},
                     "features.orientation.params");
                 OrientationFeature::Config config;
                 read_param(params, "num_orientations", config.num_orientations);
                 read_param(params, "wavelength", config.wavelength);
                 read_param(params, "bandwidth", config.bandwidth);
                 read_param(params, "compute_at_scale", config.compute_at_scale);
                 read_param(params, "only_orientation", config.only_orientation);
                 return std::make_unique<OrientationFeature>(config);
               });

  // Opt-in, modern track (docs/adr/0005): deliberately NOT in any default
  // profile — the replication profiles stay what the thesis described. H4's own
  // verdict names this channel as the cheap thing that would move its numbers,
  // since MIT1003 is full of faces that a bottom-up model cannot see.
  registry.add("face",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params,
                                     {"backend", "model_path", "scale_factor", "min_neighbors", "min_size",
                                      "sigma_frac", "score_threshold", "nms_threshold"},
                                     "features.face.params");
                 FaceFeature::Config config;
                 read_param(params, "backend", config.backend);
                 read_param(params, "model_path", config.model_path);
                 read_param(params, "scale_factor", config.scale_factor);
                 read_param(params, "min_neighbors", config.min_neighbors);
                 read_param(params, "min_size", config.min_size);
                 read_param(params, "sigma_frac", config.sigma_frac);
                 read_param(params, "score_threshold", config.score_threshold);
                 read_param(params, "nms_threshold", config.nms_threshold);
                 return std::make_unique<FaceFeature>(config);
               });

  registry.add("eccentricity",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(
                     params,
                     {"edge_threshold", "min_area", "max_area", "variance_threshold", "merge_mean_difference",
                      "merge_iterations", "connectivity", "equalize", "saliency_offset", "min_oriented",
                      "compute_at_scale", "max_working_size", "exclusivity", "exclusivity_mode",
                      "min_equalize_range"},
                     "features.eccentricity.params");
                 EccentricityFeature::Config config;
                 // Full resolution up to max_working_size, scaled down to it above
                 config.compute_at_scale = -1;
                 read_param(params, "edge_threshold", config.edge_threshold);
                 read_param(params, "min_area", config.min_area);
                 read_param(params, "max_area", config.max_area);
                 read_param(params, "variance_threshold", config.variance_threshold);
                 read_param(params, "merge_mean_difference", config.merge_mean_difference);
                 read_param(params, "merge_iterations", config.merge_iterations);
                 read_param(params, "connectivity", config.connectivity);
                 read_param(params, "equalize", config.equalize);
                 read_param(params, "min_equalize_range", config.min_equalize_range);
                 read_param(params, "saliency_offset", config.saliency_offset);
                 read_param(params, "min_oriented", config.min_oriented);
                 read_param(params, "compute_at_scale", config.compute_at_scale);
                 read_param(params, "max_working_size", config.max_working_size);
                 read_exclusivity(params, config.exclusivity);
                 return std::make_unique<EccentricityFeature>(config);
               });

  registry.add(
      "symmetry",
      [](const YAML::Node& params)
      {
        reject_unknown_keys(params,
                            {"num_orientations", "wavelength", "bandwidth", "use_multi_scale", "max_working_size",
                             "gabor_gain", "clip_offset", "band_bonus", "border_clear", "scales"},
                            "features.symmetry.params");
        // Defaults are the thesis's (Tab. 5.1): a 256-px working
        // image, three scales, radii 6-15 in bands of 3
        SymmetryFeature::Config config;
        read_param(params, "num_orientations", config.num_orientations);
        read_param(params, "wavelength", config.wavelength);
        read_param(params, "bandwidth", config.bandwidth);
        read_param(params, "use_multi_scale", config.use_multi_scale);
        read_param(params, "max_working_size", config.max_working_size);
        read_param(params, "gabor_gain", config.gabor_gain);
        read_param(params, "clip_offset", config.clip_offset);
        read_param(params, "band_bonus", config.band_bonus);
        read_param(params, "border_clear", config.border_clear);

        if (params && params["scales"])
        {
          config.scales.clear();
          for (const auto& scale : params["scales"])
          {
            reject_unknown_keys(scale, {"level", "min_radius", "max_radius", "radius_step", "width", "clip_offset"},
                                "features.symmetry.params.scales");
            SymmetryFeature::ScaleConfig sc;
            sc.pyramid_level = scale["level"].as<int>();
            read_param(scale, "min_radius", sc.min_radius);
            read_param(scale, "max_radius", sc.max_radius);
            read_param(scale, "radius_step", sc.radius_step);
            read_param(scale, "width", sc.width);
            read_param(scale, "clip_offset", sc.clip_offset);
            config.scales.push_back(sc);
          }
        }

        return std::make_unique<SymmetryFeature>(config);
      });

  registry.add("stereo",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params,
                                     {"num_orientations", "min_disparity", "max_disparity", "window_size",
                                      "variance_threshold", "gabor_wavelength", "gabor_bandwidth", "confidence_blur",
                                      "max_working_size", "exclusivity", "exclusivity_mode"},
                                     "features.stereo.params");
                 StereoFeature::Config config;
                 read_param(params, "num_orientations", config.num_orientations);
                 read_param(params, "min_disparity", config.min_disparity);
                 read_param(params, "max_disparity", config.max_disparity);
                 read_param(params, "window_size", config.window_size);
                 read_param(params, "variance_threshold", config.variance_threshold);
                 read_param(params, "gabor_wavelength", config.gabor_wavelength);
                 read_param(params, "gabor_bandwidth", config.gabor_bandwidth);
                 read_param(params, "confidence_blur", config.confidence_blur);
                 read_param(params, "max_working_size", config.max_working_size);
                 read_exclusivity(params, config.exclusivity);
                 return std::make_unique<StereoFeature>(config);
               });

  registry.add("onset",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"use_edges", "threshold", "blur_size", "min_full_scale"},
                                     "features.onset.params");
                 OnsetFeature::Config config;
                 read_param(params, "use_edges", config.use_edges);
                 read_param(params, "threshold", config.threshold);
                 read_param(params, "blur_size", config.blur_size);
                 read_param(params, "min_full_scale", config.min_full_scale);
                 return std::make_unique<OnsetFeature>(config);
               });

  // Alternative (non-thesis) saliency operators from the post-2004 literature.
  // Opt-in only: no default/thesis config names them, so the thesis feature set
  // stays the default. See docs/ALTERNATIVE_FEATURES.md and configs/alternative.yaml.

  registry.add("spectral-residual",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"input_size", "avg_filter_size", "gaussian_sigma"},
                                     "features.spectral-residual.params");
                 SpectralResidualFeature::Config config;
                 read_param(params, "input_size", config.input_size);
                 read_param(params, "avg_filter_size", config.avg_filter_size);
                 read_param(params, "gaussian_sigma", config.gaussian_sigma);
                 return std::make_unique<SpectralResidualFeature>(config);
               });

  registry.add("frequency-tuned",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"blur_size"}, "features.frequency-tuned.params");
                 FrequencyTunedFeature::Config config;
                 read_param(params, "blur_size", config.blur_size);
                 return std::make_unique<FrequencyTunedFeature>(config);
               });

  registry.add("boolean-map",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"working_size", "threshold_step", "blur_sigma"},
                                     "features.boolean-map.params");
                 BooleanMapFeature::Config config;
                 read_param(params, "working_size", config.working_size);
                 read_param(params, "threshold_step", config.threshold_step);
                 read_param(params, "blur_sigma", config.blur_sigma);
                 return std::make_unique<BooleanMapFeature>(config);
               });

  registry.add("image-signature",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"input_size", "gaussian_sigma"}, "features.image-signature.params");
                 ImageSignatureFeature::Config config;
                 read_param(params, "input_size", config.input_size);
                 read_param(params, "gaussian_sigma", config.gaussian_sigma);
                 return std::make_unique<ImageSignatureFeature>(config);
               });

  registry.add("phase-spectrum",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"input_size", "gaussian_sigma", "use_motion"},
                                     "features.phase-spectrum.params");
                 PhaseSpectrumFeature::Config config;
                 read_param(params, "input_size", config.input_size);
                 read_param(params, "gaussian_sigma", config.gaussian_sigma);
                 read_param(params, "use_motion", config.use_motion);
                 return std::make_unique<PhaseSpectrumFeature>(config);
               });

  registry.add("minimum-barrier",
               [](const YAML::Node& params)
               {
                 reject_unknown_keys(params, {"working_size", "num_passes", "blur_sigma"},
                                     "features.minimum-barrier.params");
                 MinimumBarrierFeature::Config config;
                 read_param(params, "working_size", config.working_size);
                 read_param(params, "num_passes", config.num_passes);
                 read_param(params, "blur_sigma", config.blur_sigma);
                 return std::make_unique<MinimumBarrierFeature>(config);
               });
}

} // namespace features
} // namespace attention
