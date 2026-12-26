#include "attention/features/symmetry_feature.h"
#include "attention/core/constants.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <stdexcept>
#include <thread>
#include <vector>

namespace
{
// Runs body(Range(i, i + 1)) for every i in [0, count) on its own thread.
//
// Why not cv::parallel_for_: OpenCV runs a parallel_for_ serially whenever any
// other thread of the process is inside one (a process-wide flag meant for
// nested loops). The pipeline extracts features on one thread each, and most
// of them call OpenCV functions that open short parallel regions, so this
// feature's loop over orientations lost that race in most runs and executed
// serially: 20 ms where 4 ms was available.
//
// Precondition: the iterations are independent and each writes only its own
// slot. With one OpenCV thread configured the loop stays sequential, so a
// single-thread run is unchanged.
//
// An exception must not leave a worker thread (that is std::terminate), so
// each iteration's is caught, every thread is joined, and the first one in
// index order is rethrown on the calling thread, as parallel_for_ would.
template <typename Body>
void for_each_index_concurrently(int count, const Body& body)
{
  if (count <= 1 || cv::getNumThreads() <= 1)
  {
    body(cv::Range(0, count));
    return;
  }
  std::vector<std::exception_ptr> errors(static_cast<size_t>(count));
  const auto run = [&body, &errors](int i)
  {
    try
    {
      body(cv::Range(i, i + 1));
    }
    catch (...)
    {
      errors[static_cast<size_t>(i)] = std::current_exception();
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(count - 1));
  for (int i = 1; i < count; ++i)
  {
    workers.emplace_back(run, i);
  }
  run(0);
  for (std::thread& worker : workers)
  {
    worker.join();
  }
  for (const std::exception_ptr& error : errors)
  {
    if (error)
    {
      std::rethrow_exception(error);
    }
  }
}
} // namespace

namespace attention
{
namespace features
{

namespace
{

// The quadrature pair (even, odd) of one Gabor orientation; same envelope as
// the shared bank (Frame::create_gabor_kernel).
std::pair<cv::Mat, cv::Mat> gabor_pair(double wavelength, double bandwidth, double theta)
{
  int size = static_cast<int>(std::ceil(wavelength * constants::GABOR_KERNEL_SIZE_FACTOR));
  if (size % 2 == 0)
  {
    ++size;
  }
  const double sigma = wavelength * bandwidth / M_PI;
  const double gamma = constants::GABOR_ASPECT_RATIO;
  cv::Mat even = cv::getGaborKernel(cv::Size(size, size), sigma, theta, wavelength, gamma, 0.0, CV_32F);
  cv::Mat odd = cv::getGaborKernel(cv::Size(size, size), sigma, theta, wavelength, gamma, M_PI * 0.5, CV_32F);
  // A uniform area must give no edge energy: remove the even kernel's DC part
  even -= cv::mean(even)[0];
  return {even, odd};
}

cv::Mat quadrature_energy(const cv::Mat& gray, const std::pair<cv::Mat, cv::Mat>& kernels)
{
  cv::Mat even, odd, energy;
  cv::filter2D(gray, even, CV_32F, kernels.first, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
  cv::filter2D(gray, odd, CV_32F, kernels.second, cv::Point(-1, -1), 0, cv::BORDER_REPLICATE);
  cv::magnitude(even, odd, energy);
  return energy;
}

} // namespace

// dst(x, y) = sum over taps of weight * src(x + dx, y + dy), samples outside the
// image counting as zero: filter2D's correlation with BORDER_CONSTANT.
void SymmetryFeature::accumulate_taps(const cv::Mat& src, const std::vector<Tap>& taps, cv::Mat& dst)
{
  dst = cv::Mat::zeros(src.size(), CV_32F);
  for (const Tap& tap : taps)
  {
    const int x0 = std::max(0, -tap.dx);
    const int x1 = std::min(src.cols, src.cols - tap.dx);
    const int y0 = std::max(0, -tap.dy);
    const int y1 = std::min(src.rows, src.rows - tap.dy);
    for (int y = y0; y < y1; ++y)
    {
      float* d = dst.ptr<float>(y);
      const float* s = src.ptr<float>(y + tap.dy) + tap.dx;
      for (int x = x0; x < x1; ++x)
      {
        d[x] += tap.weight * s[x];
      }
    }
  }
}

SymmetryFeature::SymmetryFeature(const Config& config) : config_(config)
{
  if (config_.num_orientations < 2)
  {
    throw std::invalid_argument("SymmetryFeature: needs at least 2 orientations");
  }
  if (config_.scales.empty())
  {
    throw std::invalid_argument("SymmetryFeature: needs at least one scale");
  }
  for (int o = 0; o < config_.num_orientations; ++o)
  {
    gabor_kernels_.push_back(gabor_pair(config_.wavelength, config_.bandwidth, o * M_PI / config_.num_orientations));
  }
  const float delta_alpha = 180.0f / config_.num_orientations;
  for (const ScaleConfig& scale : config_.scales)
  {
    band_kernels_.emplace_back();
    for (int radius = scale.min_radius; radius <= scale.max_radius; radius += std::max(1, scale.radius_step))
    {
      band_kernels_.back().emplace_back(config_.num_orientations);
      for (int o = 0; o < config_.num_orientations; ++o)
      {
        BandKernel& bk = band_kernels_.back().back()[o];
        const cv::Mat dense = box_kernel(o * delta_alpha, radius, scale.radius_step, scale.width, bk.normalization);
        const int anchor = dense.rows / 2; // filter2D's default anchor: the kernel centre
        for (int y = 0; y < dense.rows; ++y)
        {
          for (int x = 0; x < dense.cols; ++x)
          {
            const float w = dense.at<float>(y, x);
            if (w != 0.0f)
            {
              bk.taps.push_back({x - anchor, y - anchor, w});
            }
          }
        }
      }
    }
  }

  // Absolute scale: the energy of a full-contrast vertical step edge is 1.
  cv::Mat step = cv::Mat::zeros(64, 64, CV_32F);
  step(cv::Rect(32, 0, 32, 64)).setTo(1.0f);
  const cv::Mat response = quadrature_energy(step, gabor_pair(config_.wavelength, config_.bandwidth, 0.0));
  double peak = 0.0;
  cv::minMaxLoc(response(cv::Rect(16, 16, 32, 32)), nullptr, &peak);
  energy_calibration_ = peak > 0.0 ? static_cast<float>(1.0 / peak) : 1.0f;
}

std::vector<cv::Mat> SymmetryFeature::edge_energy(const cv::Mat& gray_float) const
{
  std::vector<cv::Mat> energy(config_.num_orientations);
  const int border = std::min(config_.border_clear, std::min(gray_float.cols, gray_float.rows) / 4);
  // The orientations are independent (each writes its own slot), so running
  // them concurrently gives bit-identical maps. The big-kernel filters go
  // through a DFT that OpenCV does not itself spread over threads.
  for_each_index_concurrently(config_.num_orientations,
                              [&](const cv::Range& range)
                              {
                                for (int o = range.start; o < range.end; ++o)
                                {
                                  cv::Mat e = quadrature_energy(gray_float, gabor_kernels_[o]);
                                  e *= energy_calibration_ * config_.gabor_gain;
                                  cv::min(e, 1.0f, e); // the original clips the Gabor magnitude (at 255)
                                  if (border > 0)
                                  {
                                    // Filter responses at the image border are artefacts of the padding
                                    e.rowRange(0, border).setTo(0.0f);
                                    e.rowRange(e.rows - border, e.rows).setTo(0.0f);
                                    e.colRange(0, border).setTo(0.0f);
                                    e.colRange(e.cols - border, e.cols).setTo(0.0f);
                                  }
                                  energy[o] = e;
                                }
                              });
  return energy;
}

cv::Mat SymmetryFeature::box_kernel(float orientation_degrees, int radius, int step, int width,
                                    float& normalization) const
{
  // Geometry of the original symmetry_intern (note its 180 - alpha): the boxes
  // sit at +-(ax, ay) from the point, box_length along the tangent.
  const float alpha = (180.0f - orientation_degrees) * static_cast<float>(M_PI) / 180.0f;
  const float cos_a = std::cos(alpha);
  const float sin_a = std::sin(alpha);
  const int box_length = static_cast<int>(M_PI * (radius + step) / config_.num_orientations);
  const int box_width = width;
  const int ax = -static_cast<int>(cos_a * (radius + step / 2.0f));
  const int ay = static_cast<int>(sin_a * (radius + step / 2.0f));
  const int area = static_cast<int>(
      std::sqrt(static_cast<float>((box_length + 1) * (box_length + 1) + (box_width + 1) * (box_width + 1))));

  const int reach = std::max(std::abs(ax), std::abs(ay)) + area;
  cv::Mat kernel = cv::Mat::zeros(2 * reach + 1, 2 * reach + 1, CV_32F);
  int count = 0;
  for (int x = -area; x < area; ++x)
  {
    for (int y = -area; y < area; ++y)
    {
      const float w = sin_a * y + cos_a * x;
      const float l = cos_a * y - sin_a * x;
      if (std::abs(2 * w) <= box_width && std::abs(2 * l) <= box_length)
      {
        // One box on each side of the point, point-mirrored
        kernel.at<float>(reach + ay + y, reach + ax + x) += 1.0f;
        kernel.at<float>(reach - ay - y, reach - ax - x) += 1.0f;
        ++count;
      }
    }
  }
  normalization = std::max(1.0f, count * config_.num_orientations / 2.0f);
  return kernel;
}

cv::Mat SymmetryFeature::symmetry_at_scale(const std::vector<cv::Mat>& energy, std::size_t scale_index) const
{
  const ScaleConfig& scale = config_.scales[scale_index];
  const cv::Size size = energy.front().size();
  const float offset = scale.clip_offset >= 0.0f ? scale.clip_offset : config_.clip_offset;

  cv::Mat result = cv::Mat::zeros(size, CV_32F);
  int band_index = 0;
  std::vector<cv::Mat> summed(config_.num_orientations);
  for (int radius = scale.min_radius; radius <= scale.max_radius;
       radius += std::max(1, scale.radius_step), ++band_index)
  {
    // The boxes must fit into the image for a band to mean anything
    if (2 * (radius + scale.radius_step) >= std::min(size.width, size.height))
    {
      break;
    }
    const std::vector<BandKernel>& kernels = band_kernels_[scale_index][band_index];
    // Filter the orientations concurrently, then add them in orientation order:
    // float addition is not associative, and this keeps the sums bit-identical
    // to the sequential loop.
    for_each_index_concurrently(config_.num_orientations,
                                [&](const cv::Range& range)
                                {
                                  for (int o = range.start; o < range.end; ++o)
                                  {
                                    cv::Mat filtered;
                                    accumulate_taps(energy[o], kernels[o].taps, filtered);
                                    summed[o] = filtered / kernels[o].normalization;
                                  }
                                });
    cv::Mat band = cv::Mat::zeros(size, CV_32F);
    for (int o = 0; o < config_.num_orientations; ++o)
    {
      band += summed[o];
    }
    // Larger radii get a small bonus (original: + index * step), then the
    // offset that removes one-sided responses
    band += band_index * scale.radius_step * config_.band_bonus - offset;
    cv::max(result, band, result);
  }
  cv::min(result, 1.0f, result);
  cv::max(result, 0.0f, result);
  return result;
}

cv::Mat SymmetryFeature::evaluate(const cv::Mat& gray) const
{
  if (gray.empty() || gray.channels() != 1)
  {
    throw std::runtime_error("SymmetryFeature::evaluate: needs a non-empty single-channel image");
  }
  cv::Mat base;
  if (gray.depth() == CV_8U)
  {
    gray.convertTo(base, CV_32F, 1.0 / 255.0);
  }
  else
  {
    gray.convertTo(base, CV_32F);
  }

  cv::Mat combined = cv::Mat::zeros(base.size(), CV_32F);
  const std::size_t scale_count = config_.use_multi_scale ? config_.scales.size() : 1;
  for (std::size_t s = 0; s < scale_count; ++s)
  {
    const ScaleConfig& scale = config_.scales[s];
    if (scale.pyramid_level < 0)
    {
      continue;
    }
    cv::Mat level = base;
    for (int i = 0; i < scale.pyramid_level; ++i)
    {
      cv::Mat half;
      cv::pyrDown(level, half);
      level = half;
    }
    if (std::min(level.cols, level.rows) < 4 * scale.min_radius)
    {
      continue; // too small for even the first radius band
    }
    cv::Mat at_scale = symmetry_at_scale(edge_energy(level), s);
    if (at_scale.size() != combined.size())
    {
      cv::resize(at_scale, at_scale, combined.size(), 0, 0, cv::INTER_LINEAR);
    }
    // Coarser scales count more (original: factor = 0.5 + 0.5 * which)
    const float weight = config_.use_multi_scale ? 0.5f + 0.5f * scale.pyramid_level : 1.0f;
    at_scale *= weight;
    cv::min(at_scale, 1.0f, at_scale);
    cv::max(combined, at_scale, combined);
  }
  return combined;
}

core::FeatureMap SymmetryFeature::extract(const core::Frame& frame) const
{
  DebugContext no_debug;
  return extract(frame, no_debug);
}

core::FeatureMap SymmetryFeature::extract(const core::Frame& frame, DebugContext& debug) const
{
  const auto start = std::chrono::high_resolution_clock::now();
  if (frame.empty())
  {
    throw std::runtime_error("SymmetryFeature: Cannot extract from empty frame");
  }
  if (!frame.pyramids_computed || frame.gray_pyramid.empty())
  {
    throw std::runtime_error("SymmetryFeature: Grayscale pyramid not computed");
  }

  // The radii are defined on a working image of at most max_working_size
  cv::Mat working = frame.gray_pyramid[0];
  const int long_side = std::max(working.cols, working.rows);
  if (config_.max_working_size > 0 && long_side > config_.max_working_size)
  {
    const double factor = static_cast<double>(config_.max_working_size) / long_side;
    cv::resize(frame.gray_pyramid[0], working, cv::Size(), factor, factor, cv::INTER_AREA);
  }

  cv::Mat symmetry = evaluate(working);
  cv::Mat result;
  if (symmetry.size() != frame.size())
  {
    cv::resize(symmetry, result, frame.size(), 0, 0, cv::INTER_LINEAR);
  }
  else
  {
    result = symmetry;
  }

  if (debug.enabled)
  {
    const auto end = std::chrono::high_resolution_clock::now();
    debug.add_timing("total_time", std::chrono::duration<double, std::milli>(end - start).count());
    debug.add_annotation("num_orientations", std::to_string(config_.num_orientations));
    debug.add_annotation("working_size", std::to_string(working.cols) + "x" + std::to_string(working.rows));
    debug.add_annotation("clip_offset", std::to_string(config_.clip_offset));
    if (debug.is_level(DebugContext::Level::Basic))
    {
      debug.add_image("symmetry_before_resize", symmetry);
    }
  }

  return core::FeatureMap("symmetry", result, 1.0f);
}

} // namespace features
} // namespace attention
