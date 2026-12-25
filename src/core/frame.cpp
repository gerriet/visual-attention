#include "attention/core/frame.h"
#include "attention/core/constants.h"
#include <stdexcept>

namespace attention
{
namespace core
{

void Frame::compute_pyramids(int levels)
{
  if (pyramids_computed)
    return; // Already computed

  if (image.empty())
    return;

  // Compute RGB pyramid (if color image)
  if (channels() == 3)
  {
    cv::Mat rgb_float;
    image.convertTo(rgb_float, CV_32F, 1.0 / 255.0);
    rgb_pyramid.clear();
    rgb_pyramid.push_back(rgb_float.clone());

    cv::Mat current = rgb_float;
    for (int i = 1; i < levels; ++i)
    {
      cv::Mat downsampled;
      cv::pyrDown(current, downsampled);
      rgb_pyramid.push_back(downsampled);
      current = downsampled;
    }
  }

  // Compute grayscale pyramid (always)
  cv::Mat gray;
  if (channels() == 1)
  {
    image.convertTo(gray, CV_32F, 1.0 / 255.0);
  }
  else
  {
    cv::Mat gray_temp;
    cv::cvtColor(image, gray_temp, cv::COLOR_BGR2GRAY);
    gray_temp.convertTo(gray, CV_32F, 1.0 / 255.0);
  }

  gray_pyramid.clear();
  gray_pyramid.push_back(gray.clone());

  cv::Mat current = gray;
  for (int i = 1; i < levels; ++i)
  {
    cv::Mat downsampled;
    cv::pyrDown(current, downsampled);
    gray_pyramid.push_back(downsampled);
    current = downsampled;
  }

  pyramids_computed = true;
}

void Frame::compute_gabor_bank(int levels, int num_orientations, double wavelength, double bandwidth, int min_level)
{
  if (!pyramids_computed)
  {
    compute_pyramids(levels);
  }

  const int actual_levels = std::min(levels, static_cast<int>(gray_pyramid.size()));
  const int first_level = std::max(0, std::min(min_level, actual_levels));
  GaborBankKey key{num_orientations, wavelength, bandwidth};

  // Note: no incremental "extend with more orientations" path. Orientation
  // angles are spaced 180°/num_orientations, so a bank with a different
  // count is a different bank (see GaborBankKey). Levels, in contrast, are
  // independent: a request fills in only the levels still missing.
  GaborBank& bank = gabor_banks[key];
  // Levels not computed keep one empty Mat per orientation, so that a consumer
  // indexing [level][orientation] (the orientation feature transposes the bank)
  // sees the same shape as for a full bank
  while (static_cast<int>(bank.size()) < actual_levels)
  {
    bank.emplace_back(num_orientations);
  }

  auto has_level = [&](int level)
  { return static_cast<int>(bank[level].size()) == num_orientations && !bank[level][0].empty(); };

  struct Task
  {
    int level;
    int orient;
  };
  std::vector<Task> tasks;
  for (int level = first_level; level < actual_levels; ++level)
  {
    if (has_level(level))
    {
      continue;
    }
    for (int orient = 0; orient < num_orientations; ++orient)
    {
      tasks.push_back({level, orient});
    }
  }
  if (tasks.empty())
  {
    return;
  }

  // The kernel depends on the orientation only: build each once, not once per level
  std::vector<cv::Mat> kernels(num_orientations);
  for (int orient = 0; orient < num_orientations; ++orient)
  {
    kernels[orient] = create_gabor_kernel(wavelength, M_PI * orient / num_orientations, bandwidth);
  }

  // Every (level, orientation) filter is independent and writes its own slot, so
  // running them concurrently leaves the responses bit-identical. This runs
  // before the feature threads start, so nothing else is competing for cores.
  cv::parallel_for_(cv::Range(0, static_cast<int>(tasks.size())),
                    [&](const cv::Range& range)
                    {
                      for (int t = range.start; t < range.end; ++t)
                      {
                        const Task& task = tasks[t];
                        cv::Mat response;
                        cv::filter2D(gray_pyramid[task.level], response, CV_32F, kernels[task.orient]);
                        bank[task.level][task.orient] = cv::abs(response); // magnitude
                      }
                    });
}

const Frame::GaborBank& Frame::gabor_bank(int num_orientations, double wavelength, double bandwidth) const
{
  auto it = gabor_banks.find(GaborBankKey{num_orientations, wavelength, bandwidth});
  if (it == gabor_banks.end())
  {
    throw std::runtime_error("Frame: no Gabor bank for " + std::to_string(num_orientations) + " orientations, " +
                             "wavelength " + std::to_string(wavelength) +
                             " — it must be precomputed via compute_gabor_bank() (the pipeline does this from "
                             "FeatureExtractor::gabor_requirement())");
  }
  return it->second;
}

cv::Mat Frame::create_gabor_kernel(double wavelength, double theta, double bandwidth) const
{
  // Kernel size based on wavelength
  int kernel_size = static_cast<int>(std::ceil(wavelength * constants::GABOR_KERNEL_SIZE_FACTOR));
  if (kernel_size % 2 == 0)
    kernel_size++; // Ensure odd size

  // Sigma (spatial extent) from bandwidth
  double sigma = wavelength * bandwidth / M_PI;

  // Standard OpenCV Gabor parameters
  double psi = constants::GABOR_PHASE_OFFSET;   // Phase offset (M_PI * 0.5)
  double gamma = constants::GABOR_ASPECT_RATIO; // Spatial aspect ratio

  // Create Gabor kernel using OpenCV
  cv::Mat kernel = cv::getGaborKernel(cv::Size(kernel_size, kernel_size), sigma, theta, wavelength, gamma, psi, CV_32F);

  return kernel;
}

} // namespace core
} // namespace attention
