// Fixed-scale fusion ("weighted-mean"): the fused map keeps the features'
// absolute scale, so a frame with nothing in it stays empty. The tests pin the
// scale properties (not a particular profile's numbers) and the opt-in rule
// (the default fusion is untouched; its goldens live in test_characterization).

#include "attention/config/config_loader.h"
#include "attention/features/eccentricity_feature.h"
#include "attention/fusion/fusion_strategy.h"
#include "attention/fusion/priority_map.h"
#include "attention/fusion/top_down_weights.h"
#include "attention/pipeline/attention_pipeline.h"
#include "attention/system/attention_system.h"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <opencv2/opencv.hpp>

using namespace attention;
using Catch::Approx;

namespace
{

core::FeatureMap blob(const std::string& name, const cv::Rect& at, float value, cv::Size size = {60, 40})
{
  cv::Mat data = cv::Mat::zeros(size, CV_32F);
  data(at).setTo(value);
  return core::FeatureMap(name, data);
}

double value_at(const cv::Mat& map, cv::Point p)
{
  return map.at<float>(p);
}

// 320x240 mid-grey with +-1 grey level of deterministic noise; optionally one
// saturated red disk. The frame of docs/FIXED_SCALE_FUSION.md.
cv::Mat noise_frame(bool with_object)
{
  cv::Mat frame(240, 320, CV_8UC3, cv::Scalar(128, 128, 128));
  cv::RNG rng(0);
  for (int y = 0; y < frame.rows; ++y)
  {
    for (int x = 0; x < frame.cols; ++x)
    {
      for (int c = 0; c < 3; ++c)
      {
        frame.at<cv::Vec3b>(y, x)[c] = static_cast<uchar>(127 + rng.uniform(0, 3));
      }
    }
  }
  if (with_object)
  {
    cv::circle(frame, cv::Point(220, 120), 18, cv::Scalar(40, 40, 220), cv::FILLED);
  }
  return frame;
}

std::string config_path(const char* name)
{
  return (std::filesystem::path(ATTENTION_SOURCE_DIR) / "configs" / name).string();
}

pipeline::AttentionPipeline run(const char* config_name, const cv::Mat& frame)
{
  pipeline::AttentionPipeline pipeline(config::ConfigLoader::load(config_path(config_name)).pipeline);
  pipeline.load_image(frame);
  pipeline.process();
  return pipeline;
}

} // namespace

TEST_CASE("weighted-mean: all-zero features give an all-zero map", "[fixed_scale]")
{
  const auto fusion = fusion::create_fusion_strategy("weighted-mean");
  const std::vector<core::FeatureMap> features = {blob("a", cv::Rect(0, 0, 1, 1), 0.0f),
                                                  blob("b", cv::Rect(0, 0, 1, 1), 0.0f)};
  const cv::Mat fused = fusion->fuse(features, {{"a", 3.0f}}, cv::Size(60, 40));
  double hi = 1.0;
  cv::minMaxLoc(fused, nullptr, &hi);
  CHECK(hi == 0.0);
}

TEST_CASE("weighted-mean: one feature at 1.0 with weight w among total W gives w / W", "[fixed_scale]")
{
  const auto fusion = fusion::create_fusion_strategy("weighted-mean");
  const std::vector<core::FeatureMap> features = {blob("a", cv::Rect(10, 10, 8, 8), 1.0f),
                                                  blob("b", cv::Rect(0, 0, 1, 1), 0.0f),
                                                  blob("c", cv::Rect(0, 0, 1, 1), 0.0f)};
  const cv::Mat fused = fusion->fuse(features, {{"a", 2.0f}, {"b", 1.0f}, {"c", 1.0f}}, cv::Size(60, 40));
  CHECK(value_at(fused, {12, 12}) == Approx(0.5f)); // 2 / 4
  CHECK(value_at(fused, {40, 30}) == Approx(0.0f));
}

TEST_CASE("weighted-mean: a second, stronger object does not change the value at the first", "[fixed_scale]")
{
  const cv::Rect first(5, 5, 8, 8);
  const cv::Rect second(40, 25, 8, 8);
  const std::map<std::string, float> weights = {{"a", 1.0f}, {"b", 1.0f}};

  auto fused_at_first = [&](const char* strategy, bool with_second)
  {
    cv::Mat a = cv::Mat::zeros(40, 60, CV_32F);
    a(first).setTo(0.2f);
    if (with_second)
    {
      a(second).setTo(1.0f);
    }
    const std::vector<core::FeatureMap> features = {core::FeatureMap("a", a), blob("b", cv::Rect(0, 0, 1, 1), 0.0f)};
    return value_at(fusion::create_fusion_strategy(strategy)->fuse(features, weights, cv::Size(60, 40)), {8, 8});
  };

  CHECK(fused_at_first("weighted-mean", true) == Approx(fused_at_first("weighted-mean", false)));
  // The reason for the option: min-max rescales the first object by the second.
  CHECK(fused_at_first("weighted-sum", true) != Approx(fused_at_first("weighted-sum", false)));
}

TEST_CASE("weighted-mean: weights of zero or less take no part; no weight left gives zeros", "[fixed_scale]")
{
  const auto fusion = fusion::create_fusion_strategy("weighted-mean");
  const std::vector<core::FeatureMap> features = {blob("a", cv::Rect(0, 0, 10, 10), 1.0f),
                                                  blob("b", cv::Rect(0, 0, 10, 10), 0.4f)};
  CHECK(value_at(fusion->fuse(features, {{"a", 0.0f}, {"b", 1.0f}}, cv::Size(60, 40)), {3, 3}) == Approx(0.4f));
  CHECK(value_at(fusion->fuse(features, {{"a", 0.0f}, {"b", 0.0f}}, cv::Size(60, 40)), {3, 3}) == Approx(0.0f));
}

TEST_CASE("fusion names: both known, unknown still rejected with the list", "[fixed_scale]")
{
  CHECK(fusion::create_fusion_strategy("weighted-sum")->name() == "weighted-sum");
  CHECK(fusion::create_fusion_strategy("weighted-mean")->name() == "weighted-mean");
  CHECK_THROWS_WITH(fusion::create_fusion_strategy("weighted-median"),
                    Catch::Matchers::ContainsSubstring("Unknown fusion strategy 'weighted-median'") &&
                        Catch::Matchers::ContainsSubstring("weighted-mean"));
  CHECK(fusion::keeps_feature_scale("weighted-mean"));
  CHECK_FALSE(fusion::keeps_feature_scale("weighted-sum"));
}

TEST_CASE("the default fusion still min-max normalises", "[fixed_scale]")
{
  const std::vector<core::FeatureMap> features = {blob("a", cv::Rect(10, 10, 8, 8), 0.2f)};
  const cv::Mat fused = fusion::create_fusion_strategy("weighted-sum")->fuse(features, {}, cv::Size(60, 40));
  CHECK(value_at(fused, {12, 12}) == Approx(1.0f)); // the weak response is stretched: the documented v1 behaviour
}

TEST_CASE("fixed-scale top-down weights: nothing responding stays empty, and the mix needs no stretching",
          "[fixed_scale]")
{
  fusion::TopDownWeightConfig config;
  config.weights = {{"hot", 4.0f}, {"cold", 0.25f}};
  config.factor = 0.5f;
  config.fixed_scale = true;
  const fusion::TopDownWeights weights(config);
  const cv::Mat zero = cv::Mat::zeros(40, 60, CV_32F);

  // Empty frame: S_td = 0 and S_bu = 0.
  const std::vector<core::FeatureMap> empty = {core::FeatureMap("hot", zero), core::FeatureMap("cold", zero)};
  double hi = 1.0;
  cv::minMaxLoc(weights.apply(zero, empty), nullptr, &hi);
  CHECK(hi == 0.0);

  // hot = 1 on a patch: E = 4, divisor 4, S_td = 1 there; bottom-up 0.3 there.
  cv::Mat bottom_up = cv::Mat::zeros(40, 60, CV_32F);
  bottom_up(cv::Rect(10, 10, 8, 8)).setTo(0.3f);
  const std::vector<core::FeatureMap> present = {blob("hot", cv::Rect(10, 10, 8, 8), 1.0f),
                                                 core::FeatureMap("cold", zero)};
  const cv::Mat mixed = weights.apply(bottom_up, present);
  CHECK(value_at(mixed, {12, 12}) == Approx(0.5f * 0.3f + 0.5f * 1.0f));
  // Inhibition subtracts and the result is clamped at 0.
  const std::vector<core::FeatureMap> inhibited = {core::FeatureMap("hot", zero),
                                                   blob("cold", cv::Rect(10, 10, 8, 8), 1.0f)};
  CHECK(value_at(weights.top_down_map(bottom_up, inhibited), {12, 12}) == Approx(0.0f));
}

TEST_CASE("fixed-scale priority channels: clamp, never rescale", "[fixed_scale]")
{
  fusion::PriorityConfig config;
  config.fixed_scale = true;
  config.top_down_weight = 0.5f;
  config.target_color = "red";
  const fusion::TopDownChannel channel(config);

  // A frame with no target-coloured pixel and an empty bottom-up map stays empty.
  const cv::Mat frame(40, 60, CV_8UC3, cv::Scalar(20, 20, 20));
  double hi = 1.0;
  cv::minMaxLoc(channel.apply(cv::Mat::zeros(40, 60, CV_32F), frame), nullptr, &hi);
  CHECK(hi < 1e-3); // the similarity to red is ~0 (a Gaussian tail, not exactly 0)

  // The weak bottom-up 0.1 is not stretched to 1.
  cv::Mat weak(40, 60, CV_32F, cv::Scalar(0.1f));
  const cv::Mat out = channel.apply(weak, frame);
  cv::minMaxLoc(out, nullptr, &hi);
  CHECK(hi < 0.2);

  fusion::PriorityConfig history_config;
  history_config.fixed_scale = true;
  history_config.location_history_weight = 0.5f;
  fusion::HistoryChannels history(history_config);
  const cv::Mat none = history.apply(cv::Mat::zeros(40, 60, CV_32F), {});
  cv::minMaxLoc(none, nullptr, &hi);
  CHECK(hi == 0.0); // nothing selected yet: nothing boosted
  history.decay_and_record(cv::Point(30, 20), cv::Size(60, 40), true);
  const cv::Mat boosted = history.apply(cv::Mat::zeros(40, 60, CV_32F), {});
  CHECK(value_at(boosted, {30, 20}) == Approx(0.5f)); // the weight, in saliency units
}

TEST_CASE("modern fixed-scale profile: a noise-only frame gives no peaks; with an object, the object first",
          "[fixed_scale][pipeline]")
{
  const auto empty = run("modern_fixed_scale.yaml", noise_frame(false));
  CHECK(empty.get_saliency_map().peaks.empty());

  const auto with_object = run("modern_fixed_scale.yaml", noise_frame(true));
  REQUIRE_FALSE(with_object.get_saliency_map().peaks.empty());
  CHECK(cv::norm(with_object.get_saliency_map().peaks.front().location - cv::Point(220, 120)) < 25.0);
}

TEST_CASE("the min-max profile does emit peaks on the noise frame (the defect the option fixes)",
          "[fixed_scale][pipeline]")
{
  const auto empty = run("modern.yaml", noise_frame(false));
  CHECK_FALSE(empty.get_saliency_map().peaks.empty());
}

TEST_CASE("attend fixed-scale profile: a noise-only frame produces no clusters", "[fixed_scale][pipeline]")
{
  for (const char* name : {"attend.yaml", "attend_fixed_scale.yaml"})
  {
    const auto config = config::ConfigLoader::load(config_path(name));
    system::AttentionSystem::Config system_config;
    system_config.pipeline = config.pipeline;
    system::AttentionSystem system(system_config);
    const cv::Mat frame = noise_frame(false);
    system.process_frame(frame);
    const bool fixed = std::string(name) == "attend_fixed_scale.yaml";
    INFO(name);
    CHECK((system.current_focus() == nullptr) == fixed);
  }
}

TEST_CASE("eccentricity: equalisation of a near-blank frame is opt-out, default unchanged",
          "[fixed_scale][eccentricity]")
{
  const cv::Mat noise = []
  {
    cv::Mat g(256, 256, CV_8UC1);
    cv::RNG rng(1);
    rng.fill(g, cv::RNG::UNIFORM, 127, 130);
    return g;
  }();

  features::EccentricityFeature::Config on; // default: always equalise, as the original does
  features::EccentricityFeature::Config guarded = on;
  guarded.min_equalize_range = 16;

  auto max_saliency = [&](const features::EccentricityFeature::Config& config)
  {
    double hi = 0.0;
    cv::minMaxLoc(features::EccentricityFeature(config).evaluate(noise).saliency, nullptr, &hi);
    return hi;
  };
  CHECK(max_saliency(on) > 0.3);       // noise stretched to full contrast reads as texture
  CHECK(max_saliency(guarded) == 0.0); // not equalised: still noise, no segment survives

  // A real picture (range 40..200) is equalised either way: identical result.
  cv::Mat picture(256, 256, CV_8UC1, cv::Scalar(40));
  cv::rectangle(picture, cv::Rect(40, 60, 120, 30), cv::Scalar(200), cv::FILLED);
  cv::Mat a = features::EccentricityFeature(on).evaluate(picture).saliency;
  cv::Mat b = features::EccentricityFeature(guarded).evaluate(picture).saliency;
  CHECK(cv::countNonZero(a != b) == 0);
}

TEST_CASE("eccentricity::evaluate leaves the caller's image alone", "[fixed_scale][eccentricity]")
{
  cv::Mat g(64, 64, CV_8UC1);
  cv::RNG rng(2);
  rng.fill(g, cv::RNG::UNIFORM, 100, 110);
  const cv::Mat before = g.clone();
  features::EccentricityFeature(features::EccentricityFeature::Config()).evaluate(g);
  CHECK(cv::countNonZero(g != before) == 0);
}
