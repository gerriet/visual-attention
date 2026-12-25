#include "attention/pipeline/frame_source.h"
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include <stdexcept>

namespace fs = std::filesystem;

namespace attention
{
namespace pipeline
{

ImageListSource::ImageListSource(std::vector<std::string> paths) : paths_(std::move(paths)) {}

bool ImageListSource::next(core::Frame& frame)
{
  if (index_ >= paths_.size())
  {
    return false;
  }

  // Advance before loading so a throwing entry is not retried when the
  // caller's error handler continues the stream
  const std::string path = paths_[index_];
  const int frame_number = static_cast<int>(index_);
  ++index_;

  cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
  if (image.empty())
  {
    throw std::runtime_error("Failed to load image: " + path);
  }

  frame = core::Frame(image, path);
  frame.frame_number = frame_number;
  return true;
}

namespace
{
// Natural ordering of file names: digit runs compare by value, so frame_2
// precedes frame_10. Equal values fall back to the plain comparison, which
// keeps the order total and deterministic ("01" vs "1").
bool natural_less(const std::string& a, const std::string& b)
{
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size())
  {
    if (std::isdigit(static_cast<unsigned char>(a[i])) && std::isdigit(static_cast<unsigned char>(b[j])))
    {
      size_t ie = i, je = j;
      while (ie < a.size() && std::isdigit(static_cast<unsigned char>(a[ie])))
      {
        ++ie;
      }
      while (je < b.size() && std::isdigit(static_cast<unsigned char>(b[je])))
      {
        ++je;
      }
      size_t is = i, js = j; // skip leading zeros for the value comparison
      while (is + 1 < ie && a[is] == '0')
      {
        ++is;
      }
      while (js + 1 < je && b[js] == '0')
      {
        ++js;
      }
      if (ie - is != je - js)
      {
        return ie - is < je - js;
      }
      const int cmp = a.compare(is, ie - is, b, js, je - js);
      if (cmp != 0)
      {
        return cmp < 0;
      }
      i = ie;
      j = je;
    }
    else
    {
      if (a[i] != b[j])
      {
        return a[i] < b[j];
      }
      ++i;
      ++j;
    }
  }
  const size_t rest_a = a.size() - i, rest_b = b.size() - j;
  if (rest_a != rest_b) // one is a prefix of the other: the shorter first
  {
    return rest_a < rest_b;
  }
  return a < b;
}

// The digit runs of a file stem, by value: "left_007" -> {"7"}. Left and right
// frames of a pair may differ in their words but not in their numbers.
std::vector<std::string> stem_numbers(const std::string& path)
{
  const std::string stem = fs::path(path).stem().string();
  std::vector<std::string> numbers;
  for (size_t i = 0; i < stem.size();)
  {
    if (std::isdigit(static_cast<unsigned char>(stem[i])))
    {
      size_t e = i;
      while (e < stem.size() && std::isdigit(static_cast<unsigned char>(stem[e])))
      {
        ++e;
      }
      size_t s = i;
      while (s + 1 < e && stem[s] == '0')
      {
        ++s;
      }
      numbers.push_back(stem.substr(s, e - s));
      i = e;
    }
    else
    {
      ++i;
    }
  }
  return numbers;
}
} // namespace

StereoImageSource::StereoImageSource(std::vector<std::string> left_paths, std::vector<std::string> right_paths)
  : left_paths_(std::move(left_paths)), right_paths_(std::move(right_paths))
{
  if (left_paths_.size() != right_paths_.size())
  {
    throw std::runtime_error("StereoImageSource: left and right path lists differ in length");
  }
  // Equal counts are not enough: lists that sort differently pair frames of
  // different moments and every temporal feature then runs on garbage.
  for (size_t i = 0; i < left_paths_.size(); ++i)
  {
    const std::string left_stem = fs::path(left_paths_[i]).stem().string();
    const std::string right_stem = fs::path(right_paths_[i]).stem().string();
    const auto left_numbers = stem_numbers(left_paths_[i]);
    const bool corresponds =
        left_numbers.empty() ? left_stem == right_stem : left_numbers == stem_numbers(right_paths_[i]);
    if (!corresponds)
    {
      throw std::runtime_error("StereoImageSource: pair " + std::to_string(i) + " does not correspond: '" +
                               fs::path(left_paths_[i]).filename().string() + "' / '" +
                               fs::path(right_paths_[i]).filename().string() + "'");
    }
  }
}

bool StereoImageSource::next(core::Frame& frame)
{
  if (index_ >= left_paths_.size())
  {
    return false;
  }

  // Advance before loading so a throwing entry is not retried on continue.
  const std::string left_path = left_paths_[index_];
  const std::string right_path = right_paths_[index_];
  const int frame_number = static_cast<int>(index_);
  ++index_;

  cv::Mat left = cv::imread(left_path, cv::IMREAD_COLOR);
  if (left.empty())
  {
    throw std::runtime_error("Failed to load left image: " + left_path);
  }
  cv::Mat right = cv::imread(right_path, cv::IMREAD_COLOR);
  if (right.empty())
  {
    throw std::runtime_error("Failed to load right image: " + right_path);
  }

  frame = core::Frame(left, left_path);
  frame.stereo_right = right;
  frame.frame_number = frame_number;
  return true;
}

VideoFrameSource::VideoFrameSource(const std::string& path) : path_(path)
{
  if (!capture_.open(path))
  {
    throw std::runtime_error("Failed to open video: " + path);
  }
}

bool VideoFrameSource::next(core::Frame& frame)
{
  cv::Mat image;
  if (!capture_.read(image) || image.empty())
  {
    return false; // end of stream
  }

  frame = core::Frame(image, path_ + "#" + std::to_string(index_));
  frame.frame_number = index_;
  ++index_;
  return true;
}

VideoSource::VideoSource(const std::string& source) : source_(source)
{
  const bool all_digits = !source.empty() && source.find_first_not_of("0123456789") == std::string::npos;
  bool opened = false;
  if (all_digits)
  {
    is_camera_ = true;
    try
    {
      opened = capture_.open(std::stoi(source));
    }
    catch (const std::exception&)
    {
      opened = false; // implausibly large index -> clean open failure below
    }
  }
  else
  {
    opened = capture_.open(source);
  }
  if (!opened)
  {
    throw std::runtime_error("Failed to open video source: " + source + (all_digits ? " (camera device)" : " (file)"));
  }
}

bool VideoSource::next(core::Frame& frame)
{
  cv::Mat image;
  if (!capture_.read(image) || image.empty())
  {
    return false; // end of file, or camera stopped
  }
  frame = core::Frame(image, source_ + "#" + std::to_string(index_));
  frame.frame_number = index_;
  ++index_;
  return true;
}

bool LimitedFrameSource::next(core::Frame& frame)
{
  if (remaining_ == 0) // -1 = unlimited, never reaches zero
  {
    return false;
  }
  if (!source_.next(frame))
  {
    return false;
  }
  if (remaining_ > 0)
  {
    --remaining_;
  }
  return true;
}

std::vector<std::string> collect_image_paths(const std::string& directory)
{
  std::vector<std::string> image_paths;

  for (const auto& entry : fs::directory_iterator(directory))
  {
    if (entry.is_regular_file())
    {
      std::string ext = entry.path().extension().string();
      std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
      if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
      {
        image_paths.push_back(entry.path().string());
      }
    }
  }

  std::sort(image_paths.begin(), image_paths.end(), natural_less);
  return image_paths;
}

} // namespace pipeline
} // namespace attention
