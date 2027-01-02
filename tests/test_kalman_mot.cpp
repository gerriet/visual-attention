// Tests for the kalman-mot selection backend (docs/SELECTION_BACKENDS.md, B):
// detection + Kalman tracking as an alternative to the neural field. Behavioral
// checks — still-image detection, tracking of a moving blob (position, identity
// across frames, prediction through an occlusion), object-based IOR — plus the
// registry path.

#include "attention/core/run_state.h"
#include "attention/selection/kalman_mot_selection.h"
#include "attention/selection/selection_strategy.h"
#include <catch2/catch_test_macros.hpp>
#include <cstdlib>
#include <opencv2/opencv.hpp>
#include <vector>
#include <yaml-cpp/yaml.h>

using namespace attention;

namespace
{
// A normalized saliency map (CV_32F, [0,1]) with a soft blob at each center.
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
} // namespace

TEST_CASE("kalman-mot detects multiple blobs on a still frame", "[selection][kalman-mot]")
{
  cv::Mat m = blob_map({200, 200}, {{40, 40}, {160, 40}, {100, 160}});
  selection::KalmanMotSelection sel;
  core::RunState state; // frame_index == 0

  auto peaks = sel.select(m, state);
  CHECK(peaks.size() == 3);
  CHECK(has_peak_near(peaks, {40, 40}));
  CHECK(has_peak_near(peaks, {160, 40}));
  CHECK(has_peak_near(peaks, {100, 160}));
}

TEST_CASE("kalman-mot returns nothing on an empty map", "[selection][kalman-mot]")
{
  selection::KalmanMotSelection sel;
  core::RunState state;
  CHECK(sel.select(cv::Mat::zeros(100, 100, CV_32F), state).empty());
}

// The three tests below need the tracker. A position within the blob's radius,
// which is all an earlier test asked for, is also met by a filter without a
// velocity term and by a tracker that starts a new track on every frame. Each
// test here fails for at least one of those two.

TEST_CASE("kalman-mot reports a moving blob where it is, not where it was", "[selection][kalman-mot]")
{
  // The reported position is the filter's state. Without the velocity term it
  // trails a blob moving 8 px per frame by 5 px after one frame and by 11 px
  // after four. The constant-velocity filter has the velocity after its first
  // association (large initial velocity variance) and is on the blob from then.
  selection::KalmanMotSelection::Params p;
  p.object_ior = false; // keep the blob selectable every frame for the check
  selection::KalmanMotSelection sel(selection::SelectionParams{}, p);
  core::RunState state;

  for (int f = 0; f < 6; ++f)
  {
    const int cx = 30 + 8 * f;
    cv::Mat m = blob_map({200, 120}, {{cx, 60}});
    state.frame_index = f;
    auto peaks = sel.select(m, state);
    REQUIRE(peaks.size() == 1);
    INFO("frame " << f);
    CHECK(std::abs(peaks[0].location.x - cx) <= 1); // rounding to the pixel grid, no more
    CHECK(std::abs(peaks[0].location.y - 60) <= 1);
  }
}

TEST_CASE("kalman-mot inhibition of return follows a moving blob", "[selection][kalman-mot]")
{
  // The inhibition tag sits on the track, so it says whether the blob of this
  // frame is the track of the last one. Returns the frames on which the blob
  // was selected.
  auto selected_frames = [](double max_assoc_dist)
  {
    selection::KalmanMotSelection::Params p;
    p.object_ior = true;
    p.ior_frames = 4;
    p.max_assoc_dist = max_assoc_dist;
    selection::KalmanMotSelection sel(selection::SelectionParams{}, p);
    core::RunState state;
    std::vector<int> frames;
    for (int f = 0; f < 9; ++f)
    {
      cv::Mat m = blob_map({200, 120}, {{30 + 8 * f, 60}});
      state.frame_index = f;
      const auto peaks = sel.select(m, state);
      REQUIRE(peaks.size() <= 1);
      if (!peaks.empty())
      {
        frames.push_back(f);
      }
    }
    return frames;
  };

  // One track over 64 px of travel: selected, inhibited for the refractory
  // window, selected again.
  CHECK(selected_frames(40.0) == std::vector<int>{0, 4, 8});

  // The control: with a gate below the 8 px step nothing is associated, every
  // frame starts a track that has never been selected, and the blob is
  // fixated on all nine. So the pattern above is the association's doing.
  CHECK(selected_frames(4.0) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8});
}

TEST_CASE("kalman-mot re-acquires a hidden moving blob where its velocity carried it", "[selection][kalman-mot]")
{
  // A blob moving 12 px per frame is seen on frames 0-3, hidden on 4-7 and
  // back on frame 8. By then it is 60 px from where it was last seen, outside
  // the 40 px gate: only a track that coasted on at the blob's velocity is
  // there to take it. The inhibition tag, longer than the sequence, shows
  // which happened: the old track is still inhibited, a new one is not.
  selection::KalmanMotSelection::Params p;
  p.object_ior = true;
  p.ior_frames = 30;
  p.max_assoc_dist = 40.0;
  p.max_age = 15;
  const cv::Size size(220, 120);
  const cv::Mat hidden = cv::Mat::zeros(size, CV_32F);

  // Returns the selection on frame 8, with the blob back at `return_x`.
  auto on_return = [&](int return_x)
  {
    selection::KalmanMotSelection sel(selection::SelectionParams{}, p);
    core::RunState state;
    for (int f = 0; f < 4; ++f)
    {
      state.frame_index = f;
      const auto peaks = sel.select(blob_map(size, {{30 + 12 * f, 60}}), state);
      REQUIRE(peaks.size() == (f == 0 ? 1u : 0u)); // selected once, then inhibited while it moves
    }
    for (int f = 4; f < 8; ++f)
    {
      state.frame_index = f;
      REQUIRE(sel.select(hidden, state).empty());
    }
    state.frame_index = 8;
    return sel.select(blob_map(size, {{return_x, 60}}), state);
  };

  // On its course (30 + 12 * 8): the coasting track takes it, still inhibited.
  CHECK(on_return(126).empty());

  // The control: back where it was last seen, as if it had stopped behind the
  // occluder. The track has moved on by 60 px, so this is a new object and is
  // fixated. Without it, "nothing selected" would also pass for a tracker
  // that takes back any blob anywhere.
  const auto stopped = on_return(66);
  REQUIRE(stopped.size() == 1);
  CHECK(std::abs(stopped[0].location.x - 66) <= 1);
}

TEST_CASE("kalman-mot object-based IOR suppresses revisits to a static object", "[selection][kalman-mot]")
{
  cv::Mat m = blob_map({120, 120}, {{60, 60}});

  auto count_selections = [&](bool object_ior, int ior_frames)
  {
    selection::KalmanMotSelection::Params p;
    p.object_ior = object_ior;
    p.ior_frames = ior_frames;
    selection::KalmanMotSelection sel(selection::SelectionParams{}, p);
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

  const int without_ior = count_selections(false, 3);
  const int with_ior = count_selections(true, 3);

  CHECK(without_ior == 6);       // no IOR: fixated every frame
  CHECK(with_ior < without_ior); // object IOR: revisits suppressed
  CHECK(with_ior >= 2);          // and it recovers (frames 0 and 3)
}

TEST_CASE("kalman-mot coasts through a brief occlusion (track survives)", "[selection][kalman-mot]")
{
  // The object is selected on frame 0, then disappears for two frames, then
  // returns. If the track survived the gap (coasting), it keeps its IOR tag and
  // stays suppressed on return; if it had died and been reborn, it would be
  // selected again. So "not selected on return" proves the track coasted.
  selection::KalmanMotSelection::Params p;
  p.object_ior = true;
  p.ior_frames = 6;
  p.max_age = 15;
  selection::KalmanMotSelection sel(selection::SelectionParams{}, p);
  core::RunState state;

  cv::Mat present = blob_map({120, 120}, {{60, 60}});
  cv::Mat empty = cv::Mat::zeros(120, 120, CV_32F);

  state.frame_index = 0;
  CHECK(sel.select(present, state).size() == 1); // selected, IOR tag set to 0
  state.frame_index = 1;
  sel.select(empty, state); // occluded — coast
  state.frame_index = 2;
  sel.select(empty, state); // occluded — coast
  state.frame_index = 3;
  auto on_return = sel.select(present, state); // within the refractory window
  CHECK(on_return.empty());                    // still inhibited -> the same track re-acquired
}

TEST_CASE("kalman-mot is reachable through the selection registry", "[selection][kalman-mot][registry]")
{
  auto strategy = selection::create_selection_strategy("kalman-mot", selection::SelectionParams{}, YAML::Node());
  REQUIRE(strategy != nullptr);
  CHECK(strategy->name() == "kalman-mot");
}
