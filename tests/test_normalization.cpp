// Tests for the normalization selection backend (docs/SELECTION_BACKENDS.md, D):
// divisive-normalization competition as an alternative to the neural field. The
// centerpiece is input-scale invariance — the field's worst tuning problem, gone.

#include "attention/config/config_loader.h"
#include "attention/core/run_state.h"
#include "attention/pipeline/attention_pipeline.h"
#include "attention/selection/normalization_selection.h"
#include "attention/selection/selection_strategy.h"
#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <yaml-cpp/yaml.h>

using namespace attention;

namespace
{
cv::Mat blob_map(cv::Size size, const std::vector<cv::Point>& centers, int radius = 12)
{
  cv::Mat m = cv::Mat::zeros(size, CV_32F);
  for (const auto& c : centers)
  {
    cv::circle(m, c, radius, cv::Scalar(1.0), -1);
  }
  if (!centers.empty())
  {
    cv::GaussianBlur(m, m, cv::Size(0, 0), radius / 2.0);
    cv::normalize(m, m, 0.0, 1.0, cv::NORM_MINMAX);
  }
  return m;
}

bool has_peak_near(const std::vector<core::Peak>& peaks, cv::Point p, double tol = 18.0)
{
  for (const auto& peak : peaks)
  {
    if (cv::norm(peak.location - p) <= tol)
    {
      return true;
    }
  }
  return false;
}

// 320x240 mid-grey with +-1 grey level of deterministic noise; optionally one
// saturated red disk. The frame of docs/FIXED_SCALE_FUSION.md, as in
// test_fixed_scale.cpp.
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

pipeline::PipelineConfig shipped(const char* name)
{
  return config::ConfigLoader::load((std::filesystem::path(ATTENTION_SOURCE_DIR) / "configs" / name).string()).pipeline;
}

// The fixations of one frame through features, fusion and selection.
std::vector<core::Peak> fixations(const pipeline::PipelineConfig& config, const cv::Mat& frame)
{
  pipeline::AttentionPipeline pipeline(config);
  pipeline.load_image(frame);
  pipeline.process();
  return pipeline.get_saliency_map().peaks;
}
} // namespace

TEST_CASE("normalization localizes multiple blobs on a still frame", "[selection][normalization]")
{
  cv::Mat m = blob_map({200, 200}, {{50, 50}, {150, 50}, {100, 150}});
  selection::NormalizationSelection sel;
  core::RunState state;

  auto peaks = sel.select(m, state);
  CHECK(peaks.size() == 3);
  CHECK(has_peak_near(peaks, {50, 50}));
  CHECK(has_peak_near(peaks, {150, 50}));
  CHECK(has_peak_near(peaks, {100, 150}));
}

TEST_CASE("normalization's surround suppression beats raw winner-take-all", "[selection][normalization]")
{
  // The real, non-trivial property of divisive normalization: it responds to
  // contrast against the surround, not absolute brightness. A small, isolated
  // blob (low surround pool) should out-compete a larger, brighter region
  // (high self-pool). Raw WTA (nms) instead just picks the brightest pixel — so
  // the two strategies disagree, which is exactly what makes this meaningful.
  cv::Mat m = cv::Mat::zeros(cv::Size(200, 200), CV_32F);
  cv::circle(m, {50, 50}, 7, cv::Scalar(0.8), -1);    // small, isolated  -> A
  cv::circle(m, {140, 140}, 26, cv::Scalar(1.0), -1); // large, brightest -> B
  cv::GaussianBlur(m, m, cv::Size(0, 0), 3.0);

  // Test the pure divisive response (no response smoothing, which would spread
  // the small blob's sharp peak and mask the effect).
  selection::NormalizationSelection::Params p;
  p.smooth_factor = 0.0f;
  core::RunState s1;
  auto norm_peaks = selection::NormalizationSelection(selection::SelectionParams{}, p).select(m, s1);
  REQUIRE_FALSE(norm_peaks.empty());
  CHECK(cv::norm(norm_peaks[0].location - cv::Point(50, 50)) < 15); // A wins

  // Sanity: plain NMS picks the brighter B first (so the test isn't tautological).
  core::RunState s2;
  auto nms_peaks =
      selection::create_selection_strategy("nms", selection::SelectionParams{}, YAML::Node())->select(m, s2);
  REQUIRE_FALSE(nms_peaks.empty());
  CHECK(cv::norm(nms_peaks[0].location - cv::Point(140, 140)) < 15); // B wins
}

TEST_CASE("the normalization selector rejects a map that is below the threshold everywhere",
          "[selection][normalization]")
{
  // The selector alone, on a map nobody has stretched. Whether a near-empty
  // *frame* is rejected is a property of the pipeline and is tested below.
  selection::NormalizationSelection sel;
  core::RunState s1;
  CHECK(sel.select(cv::Mat::zeros(100, 100, CV_32F), s1).empty());

  // The contrast normalization must not lift values that the absolute gate
  // has already refused.
  cv::Mat noise(100, 100, CV_32F);
  cv::randu(noise, 0.0, 0.05); // max 0.05 << threshold 0.3
  core::RunState s2;
  CHECK(sel.select(noise, s2).empty());
}

// "A near-empty frame is rejected, not amplified" (normalization_selection.h)
// is a claim about frames. For the shipped profile it does not hold: the
// fusion stretches every frame to [0, 1] before the selector's absolute gate
// sees it, so the noise of an empty frame arrives at full scale
// (docs/FIXED_SCALE_FUSION.md, "Left unconverted"). The next two tests keep
// that visible. The first states the claim and is expected to fail; it trips
// when the defect is fixed. The second pins what happens instead, so that the
// expected failure cannot be met by a profile that no longer loads or runs.

TEST_CASE("normalization profile as shipped: a noise-only frame gives no fixation",
          "[selection][normalization][pipeline][!shouldfail]")
{
  CHECK(fixations(shipped("normalization.yaml"), noise_frame(false)).empty());
}

TEST_CASE("normalization profile as shipped: a noise-only frame is fixated (the open defect)",
          "[selection][normalization][pipeline]")
{
  CHECK_FALSE(fixations(shipped("normalization.yaml"), noise_frame(false)).empty());
}

TEST_CASE("normalization behind a fixed-scale first stage: a noise-only frame gives no fixation",
          "[selection][normalization][pipeline]")
{
  // Where the claim does hold: the fused map must keep an absolute scale, which
  // takes the fixed-scale fusion and features that do not stretch their own
  // maps. That is the first stage of modern_fixed_scale.yaml; only its
  // selection is exchanged for the shipped normalization one. (Changing the
  // fusion of normalization.yaml alone is not enough: its Itti-Koch colour
  // feature min-max normalises internally.)
  pipeline::PipelineConfig config = shipped("modern_fixed_scale.yaml");
  const pipeline::PipelineConfig normalization = shipped("normalization.yaml");
  config.selection = normalization.selection;
  config.selection_params_yaml = normalization.selection_params_yaml;
  REQUIRE(config.selection == "normalization");
  REQUIRE(config.fusion == "weighted-mean");

  CHECK(fixations(config, noise_frame(false)).empty());

  // And the gate does not simply refuse everything: the object is found first.
  const auto with_object = fixations(config, noise_frame(true));
  REQUIRE_FALSE(with_object.empty());
  CHECK(cv::norm(with_object.front().location - cv::Point(220, 120)) < 25.0);
}

TEST_CASE("normalization cross-frame IOR suppresses revisits to a static object", "[selection][normalization]")
{
  cv::Mat m = blob_map({120, 120}, {{60, 60}});

  auto count_selections = [&](float ior_decay)
  {
    selection::NormalizationSelection::Params p;
    p.ior_decay = ior_decay;
    selection::NormalizationSelection sel(selection::SelectionParams{}, p);
    core::RunState state;
    int selected = 0;
    for (int f = 0; f < 6; ++f)
    {
      state.frame_index = f;
      if (!sel.select(m, state).empty())
      {
        ++selected;
      }
    }
    return selected;
  };

  const int no_ior = count_selections(0.0f);   // per-frame only -> selected every frame
  const int with_ior = count_selections(0.9f); // decaying space-based IOR

  CHECK(no_ior == 6);
  CHECK(with_ior < no_ior);
  CHECK(with_ior >= 1);
}

TEST_CASE("normalization is reachable through the selection registry", "[selection][normalization][registry]")
{
  auto strategy = selection::create_selection_strategy("normalization", selection::SelectionParams{}, YAML::Node());
  REQUIRE(strategy != nullptr);
  CHECK(strategy->name() == "normalization");
}
