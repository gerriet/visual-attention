#pragma once

#include "attention/core/feature_map.h"
#include <map>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace attention
{
namespace fusion
{

/**
 * FusionStrategy combines feature maps into a single saliency map.
 *
 * Implementations are selected by name via config ("pipeline: fusion: ...").
 * The classic thesis-era alternative to the weighted sum — neural-field
 * dynamics — lands here in roadmap M3.
 */
class FusionStrategy
{
 public:
  virtual ~FusionStrategy() = default;

  virtual std::string name() const = 0;

  /**
   * Fuse feature maps into a saliency map in [0, 1]: min-max normalized per
   * frame for "weighted-sum", on the features' own scale for "weighted-mean".
   * @param features Extracted feature maps (each CV_32F, frame-sized)
   * @param weights Per-feature weights keyed by feature name (missing = 1.0)
   * @param frame_size Expected map size; mismatching features are an error
   */
  virtual cv::Mat fuse(const std::vector<core::FeatureMap>& features, const std::map<std::string, float>& weights,
                       const cv::Size& frame_size) const = 0;
};

/**
 * Create a fusion strategy by name.
 * @param name "weighted-sum" (min-max normalized per frame; the default) or
 *        "weighted-mean" (fixed scale, see keeps_feature_scale)
 * @throws std::runtime_error for unknown names
 */
std::unique_ptr<FusionStrategy> create_fusion_strategy(const std::string& name);

/**
 * True for fusions that keep the features' absolute [0, 1] scale instead of
 * stretching each frame's map to its own min and max ("weighted-mean"). The
 * terms added after fusion (M20 top-down weights, M17 priority channels) then
 * combine without renormalising too — otherwise the first one would undo the
 * guarantee. Unknown names give false (create_fusion_strategy rejects them).
 */
bool keeps_feature_scale(const std::string& name);

} // namespace fusion
} // namespace attention
