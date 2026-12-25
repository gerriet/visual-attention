#include "attention/fusion/fusion_strategy.h"
#include <stdexcept>

namespace attention
{
namespace fusion
{

namespace
{

/**
 * Weighted linear sum of feature maps (weight * confidence * data), then
 * min-max normalization to [0, 1]. This is the classic v1 pipeline fusion.
 */
class WeightedSumFusion : public FusionStrategy
{
 public:
  std::string name() const override { return "weighted-sum"; }

  cv::Mat fuse(const std::vector<core::FeatureMap>& features, const std::map<std::string, float>& weights,
               const cv::Size& frame_size) const override
  {
    if (features.empty())
    {
      throw std::runtime_error("WeightedSumFusion: no features to fuse");
    }

    cv::Mat integrated = cv::Mat::zeros(frame_size, CV_32F);

    for (const auto& feature : features)
    {
      if (feature.data.empty())
      {
        throw std::runtime_error("Feature '" + feature.name + "' has empty data");
      }
      if (feature.data.size() != frame_size)
      {
        throw std::runtime_error("Feature '" + feature.name + "' size mismatch: expected " +
                                 std::to_string(frame_size.width) + "x" + std::to_string(frame_size.height) +
                                 " but got " + std::to_string(feature.data.cols) + "x" +
                                 std::to_string(feature.data.rows));
      }

      float weight = 1.0f;
      auto it = weights.find(feature.name);
      if (it != weights.end())
      {
        weight = it->second;
      }

      integrated += weight * feature.confidence * feature.data;
    }

    cv::normalize(integrated, integrated, 0.0f, 1.0f, cv::NORM_MINMAX);
    return integrated;
  }
};

/**
 * Weighted mean of the feature maps, kept on the features' own scale.
 *
 *   fused = clamp( sum_i w_i * c_i * f_i / sum_i w_i , 0, 1 )
 *
 * over the features applicable to this frame (w_i = weight, c_i = confidence,
 * which attenuates a feature rather than removing it from the denominator).
 * There is deliberately no per-frame rescaling: the features are on absolute
 * [0, 1] scales (the modern track), so a frame in which nothing responds must
 * stay empty instead of having its noise stretched to a peak. Consequences the
 * callers can rely on:
 *  - an all-zero input gives an all-zero map;
 *  - a single feature at 1.0 with weight w among total weight W gives w / W;
 *  - adding an object elsewhere in the frame never changes the value at the
 *    first one (the min-max fusion does).
 * Features with a weight <= 0 take no part (neither numerator nor
 * denominator); if no weight is left the map is zero.
 */
class WeightedMeanFusion : public FusionStrategy
{
 public:
  std::string name() const override { return "weighted-mean"; }

  cv::Mat fuse(const std::vector<core::FeatureMap>& features, const std::map<std::string, float>& weights,
               const cv::Size& frame_size) const override
  {
    if (features.empty())
    {
      throw std::runtime_error("WeightedMeanFusion: no features to fuse");
    }

    cv::Mat integrated = cv::Mat::zeros(frame_size, CV_32F);
    double total_weight = 0.0;

    for (const auto& feature : features)
    {
      if (feature.data.empty())
      {
        throw std::runtime_error("Feature '" + feature.name + "' has empty data");
      }
      if (feature.data.size() != frame_size)
      {
        throw std::runtime_error("Feature '" + feature.name + "' size mismatch: expected " +
                                 std::to_string(frame_size.width) + "x" + std::to_string(frame_size.height) +
                                 " but got " + std::to_string(feature.data.cols) + "x" +
                                 std::to_string(feature.data.rows));
      }

      float weight = 1.0f;
      auto it = weights.find(feature.name);
      if (it != weights.end())
      {
        weight = it->second;
      }
      if (weight <= 0.0f)
      {
        continue;
      }

      integrated += weight * feature.confidence * feature.data;
      total_weight += weight;
    }

    if (total_weight <= 0.0)
    {
      return cv::Mat::zeros(frame_size, CV_32F);
    }
    integrated /= total_weight;
    cv::min(integrated, 1.0, integrated);
    cv::max(integrated, 0.0, integrated);
    return integrated;
  }
};

} // namespace

bool keeps_feature_scale(const std::string& name)
{
  return name == "weighted-mean";
}

std::unique_ptr<FusionStrategy> create_fusion_strategy(const std::string& name)
{
  if (name == "weighted-sum")
  {
    return std::make_unique<WeightedSumFusion>();
  }
  if (name == "weighted-mean")
  {
    return std::make_unique<WeightedMeanFusion>();
  }
  throw std::runtime_error("Unknown fusion strategy '" + name + "'. Available: weighted-sum, weighted-mean");
}

} // namespace fusion
} // namespace attention
