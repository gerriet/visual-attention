// H2 control arms (docs/H2_CONTROLS_REDONE.md): the random behavior, the
// strided full-frame detector, the MOG2 gate and the random-window replay.
// Every one is a *control*, so what must hold is reproducibility per seed,
// sensitivity to the seed, and the cost-accounting contract — not accuracy.

#include "attention/system/attention_system.h"
#include "attention/system/behavior.h"
#include <catch2/catch_test_macros.hpp>
#include <opencv2/opencv.hpp>
#include <set>

using namespace attention;
using system::AttentionSystem;

namespace
{
// A FrameSource over prebuilt images.
class VectorSource : public pipeline::FrameSource
{
 public:
  explicit VectorSource(std::vector<cv::Mat> frames) : frames_(std::move(frames)) {}
  bool next(core::Frame& frame) override
  {
    if (next_ >= frames_.size())
    {
      return false;
    }
    frame.image = frames_[next_++];
    return true;
  }

 private:
  std::vector<cv::Mat> frames_;
  size_t next_ = 0;
};

std::vector<cv::Mat> blank_frames(int n, int w = 160, int h = 120)
{
  return std::vector<cv::Mat>(n, cv::Mat(h, w, CV_8UC3, cv::Scalar(90, 90, 90)));
}

// Five object files on a store, so a random draw has something to choose from.
system::ObjectFileStore store_with_objects(int count)
{
  system::ObjectFileStore store;
  std::vector<system::Cluster> clusters;
  for (int i = 0; i < count; ++i)
  {
    system::Cluster c;
    c.centroid = cv::Point(30 + 60 * i, 50);
    c.bbox = cv::Rect(c.centroid.x - 10, 40, 20, 20);
    c.size = 400;
    c.mean_saliency = 0.5f;
    c.appearance = cv::Vec3f(100.0f + 30.0f * i, 0, 0);
    clusters.push_back(c);
  }
  store.update(clusters, 0);
  return store;
}

std::vector<int> draw_sequence(unsigned seed, int steps)
{
  auto store = store_with_objects(6);
  system::RandomChoice::Params params;
  params.seed = seed;
  system::RandomChoice random(params);
  std::vector<int> labels;
  for (int frame = 0; frame < steps; ++frame)
  {
    const auto* focus = random.select_focus(store, frame);
    labels.push_back(focus ? focus->label : -1);
  }
  return labels;
}

AttentionSystem::Config baseline_config(AttentionSystem::Controller controller)
{
  AttentionSystem::Config cfg;
  cfg.controller = controller;
  cfg.processors = {"roi-probe"};
  cfg.processor_cadence = AttentionSystem::ProcessorCadence::EveryFrame;
  return cfg;
}
} // namespace

TEST_CASE("random behavior: reproducible per seed, different across seeds, dwells like exploration",
          "[system][h2-controls]")
{
  const auto a = draw_sequence(1, 60);
  const auto a_again = draw_sequence(1, 60);
  const auto b = draw_sequence(2, 60);
  CHECK(a == a_again);
  CHECK(a != b);
  CHECK(std::set<int>(a.begin(), a.end()).size() > 1); // actually moves between objects

  // Held for dwell_frames (3) before the next draw.
  for (size_t i = 0; i + 2 < a.size(); i += 3)
  {
    CHECK(a[i] == a[i + 1]);
    CHECK(a[i] == a[i + 2]);
  }

  // reset() re-seeds: a second pass over the same store replays the first.
  auto store = store_with_objects(6);
  system::RandomChoice::Params params;
  params.seed = 7;
  system::RandomChoice random(params);
  std::vector<int> first, second;
  for (int f = 0; f < 30; ++f)
  {
    first.push_back(random.select_focus(store, f)->label);
  }
  random.reset();
  for (int f = 0; f < 30; ++f)
  {
    second.push_back(random.select_focus(store, f)->label);
  }
  CHECK(first == second);
}

TEST_CASE("strided full-frame runs the detector on ceil(N/k) frames, with no controller cost",
          "[system][h2-controls]")
{
  const int n = 50;
  for (int k : {1, 3, 8, 16, 32})
  {
    auto cfg = baseline_config(AttentionSystem::Controller::None);
    cfg.processor_cadence = AttentionSystem::ProcessorCadence::FullFrame;
    cfg.process_stride = k;
    AttentionSystem sys(cfg);
    VectorSource source(blank_frames(n));
    sys.process_stream(source);
    CHECK(sys.cost().detector_calls == (n + k - 1) / k);
    CHECK(sys.cost().frames == n);
    CHECK(sys.cost().detector_pixels == sys.cost().detector_calls * 160 * 120);
    // Nothing but a timer around an empty switch: far below a millisecond a frame.
    CHECK(sys.cost().controller_ms < 5.0);
    CHECK(sys.annotations().front().frame == 0);
  }
}

TEST_CASE("controller 'none' without full-frame cadence is refused", "[system][h2-controls]")
{
  auto cfg = baseline_config(AttentionSystem::Controller::None);
  CHECK_THROWS(AttentionSystem(cfg));
}

TEST_CASE("MOG2 gate produces an ROI on a moving blob and none on a static scene", "[system][h2-controls]")
{
  std::vector<cv::Mat> moving;
  for (int f = 0; f < 60; ++f)
  {
    cv::Mat image(240, 320, CV_8UC3, cv::Scalar(80, 80, 80));
    cv::rectangle(image, cv::Rect(10 + 4 * f, 100, 40, 40), cv::Scalar(230, 230, 230), cv::FILLED);
    moving.push_back(image);
  }
  AttentionSystem sys(baseline_config(AttentionSystem::Controller::Mog2));
  VectorSource source(moving);
  sys.process_stream(source);

  int late_hits = 0;
  for (const auto& annotation : sys.annotations())
  {
    if (annotation.frame >= 30)
    {
      const cv::Point blob_centre(10 + 4 * annotation.frame + 20, 120);
      late_hits += annotation.roi.contains(blob_centre) ? 1 : 0;
      CHECK(annotation.roi.width < 160); // a blob-sized ROI, not the frame
    }
  }
  CHECK(late_hits >= 20);
  CHECK(sys.cost().controller_ms > 0.0);

  AttentionSystem quiet(baseline_config(AttentionSystem::Controller::Mog2));
  VectorSource still(blank_frames(40, 320, 240));
  quiet.process_stream(still);
  CHECK(quiet.annotations().empty());
}

TEST_CASE("random-window replays the schedule at seed-dependent, reproducible positions", "[system][h2-controls]")
{
  auto run = [](unsigned seed)
  {
    auto cfg = baseline_config(AttentionSystem::Controller::RandomWindow);
    cfg.random_seed = seed;
    for (int f = 0; f < 20; ++f)
    {
      cfg.window_schedule.push_back({f, 30, 50});
    }
    AttentionSystem sys(cfg);
    VectorSource source(blank_frames(20));
    sys.process_stream(source);
    std::vector<cv::Rect> rois;
    for (const auto& a : sys.annotations())
    {
      rois.push_back(a.roi);
    }
    return rois;
  };
  const auto a = run(1);
  REQUIRE(a.size() == 20);
  CHECK(run(1) == a);
  CHECK(run(2) != a);
  for (const auto& r : a)
  {
    CHECK(r.width == 30);
    CHECK(r.height == 50);
    CHECK((r & cv::Rect(0, 0, 160, 120)) == r); // inside the frame
  }
}

TEST_CASE("attention arm charges stage 1 and stage 2 to the controller and the processors to the detector",
          "[system][h2-controls]")
{
  AttentionSystem::Config cfg;
  cfg.processors = {"roi-probe"};
  cfg.processor_cadence = AttentionSystem::ProcessorCadence::EveryFrame;
  AttentionSystem sys(cfg);
  std::vector<cv::Mat> frames;
  for (int f = 0; f < 6; ++f)
  {
    cv::Mat image(120, 160, CV_8UC3, cv::Scalar(60, 60, 60));
    cv::circle(image, cv::Point(30 + 10 * f, 60), 14, cv::Scalar(40, 40, 250), cv::FILLED);
    frames.push_back(image);
  }
  VectorSource source(frames);
  sys.process_stream(source);
  CHECK(sys.cost().frames == 6);
  CHECK(sys.cost().controller_ms > 0.0);
  CHECK(sys.cost().detector_ms >= 0.0);
  CHECK(sys.cost().detector_ms == sys.processor_stats().at("roi-probe").ms);
  CHECK(sys.cost().total_ms() == sys.cost().controller_ms + sys.cost().detector_ms);
}
