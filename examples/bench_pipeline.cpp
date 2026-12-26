// bench_pipeline - per-stage timing of the attention pipeline (and, with
// --attend, of the second stage), at a fixed thread configuration.
//
// Why this exists: the pipeline's own PipelineTiming is integer milliseconds
// and omits the Gabor banks, the thread spawn and the logging; every stage
// under 1 ms reads as 0. This tool reports nanosecond-resolution medians and
// minima over many frames, so a before/after comparison is possible on a noisy
// machine. scripts: tools/bench_all.py drives it for the full report.

#include "attention/config/config_loader.h"
#include "attention/pipeline/attention_pipeline.h"
#include "attention/pipeline/frame_source.h"
#include "attention/system/attention_system.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <sys/resource.h>

namespace fs = std::filesystem;
using SteadyClock = std::chrono::steady_clock;

namespace
{

void print_help(const char* argv0)
{
  std::cout << "bench_pipeline - per-stage timing of the attention pipeline\n\n"
               "Usage: "
            << argv0
            << " --input <image|video|dir> [options]\n\n"
               "Input:\n"
               "  --input <path>      image (processed repeatedly, state reset before each run: the\n"
               "                      still-image case), video file or image directory (processed as a\n"
               "                      stream: onset, field activity and object files carry over)\n"
               "  --config <yaml>     configuration (default: built-in default feature set)\n"
               "  --size WxH          resize every frame to WxH before timing (INTER_LINEAR / CUBIC up)\n"
               "  --crop WxH          then take a WxH crop from the frame centre (ROI-cost experiments)\n"
               "  --only a,b          run only the features with these instance names or types (a type\n"
               "                      the config does not list is added with default parameters)\n"
               "Measurement:\n"
               "  --frames N          stream frames to use (default 100) / repetitions for a still (default 30)\n"
               "  --warmup N          leading frames/repetitions discarded (default 3)\n"
               "  --runs N            repeat the whole stream N times, state reset between runs (default 1)\n"
               "  --attend            drive the AttentionSystem (second stage + behaviour) and time it too\n"
               "  --cv-threads T      cv::setNumThreads(T); 0 = OpenCV default (set OMP_NUM_THREADS in the\n"
               "                      environment for OpenMP)\n"
               "  --serial-features   extract features one after another, no per-feature thread\n"
               "  --frame-diff        no timing: print, as JSON, the fraction of pixels (and of 16x16 tiles,\n"
               "                      dilated by one tile) whose grey value changes between consecutive frames\n"
               "                      by more than 4/8/16/32 levels: the upper bound for tile-wise recomputation\n"
               "  --stdout            keep the pipeline's console log on stdout (default: sent to /dev/null)\n"
               "Output:\n"
               "  --json <path>       write the result as JSON (otherwise a table on stdout)\n"
               "  --hash              also print FNV-1a hashes of every feature map, the saliency map, the\n"
               "                      peaks (and with --attend the scanpath), over all frames: the\n"
               "                      bit-identity evidence for before/after comparisons\n"
               "  --help, -h          this text\n";
}

struct Stat
{
  std::vector<double> v; // milliseconds

  void add(long long ns) { v.push_back(static_cast<double>(ns) * 1e-6); }
  double median() const
  {
    if (v.empty())
      return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const size_t n = s.size();
    return n % 2 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
  }
  double min() const { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); }
  double mean() const
  {
    if (v.empty())
      return 0.0;
    double sum = 0;
    for (double x : v)
      sum += x;
    return sum / static_cast<double>(v.size());
  }
  double p90() const
  {
    if (v.empty())
      return 0.0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    return s[std::min(s.size() - 1, static_cast<size_t>(0.9 * static_cast<double>(s.size())))];
  }
};

struct Hasher
{
  uint64_t h = 1469598103934665603ULL;
  void bytes(const void* p, size_t n)
  {
    const unsigned char* c = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i)
    {
      h ^= c[i];
      h *= 1099511628211ULL;
    }
  }
  void mat(const cv::Mat& m)
  {
    const int dims[3] = {m.rows, m.cols, m.type()};
    bytes(dims, sizeof(dims));
    for (int y = 0; y < m.rows; ++y)
    {
      bytes(m.ptr(y), m.cols * m.elemSize());
    }
  }
};

// CPU time of the whole process (all threads, user + system), ns. Under a
// loaded machine wall time inflates with queueing while CPU time mostly does
// not, so it is the steadier number for before/after comparisons.
long long process_cpu_ns()
{
  rusage ru{};
  getrusage(RUSAGE_SELF, &ru);
  auto to_ns = [](const timeval& t) { return static_cast<long long>(t.tv_sec) * 1000000000LL + t.tv_usec * 1000LL; };
  return to_ns(ru.ru_utime) + to_ns(ru.ru_stime);
}

std::string hex(uint64_t v)
{
  std::ostringstream o;
  o << std::hex << std::setw(16) << std::setfill('0') << v;
  return o.str();
}

bool parse_wxh(const std::string& s, cv::Size& out)
{
  int w = 0, h = 0;
  if (std::sscanf(s.c_str(), "%dx%d", &w, &h) != 2 || w <= 0 || h <= 0)
    return false;
  out = cv::Size(w, h);
  return true;
}

std::string json_escape(const std::string& s)
{
  std::string o;
  for (char c : s)
  {
    if (c == '"' || c == '\\')
      o += '\\';
    o += c;
  }
  return o;
}

std::vector<std::string> split_csv(const std::string& s)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty())
      out.push_back(item);
  return out;
}

// Load every frame of the input up front so decoding is not in the timed region.
std::vector<cv::Mat> load_frames(const std::string& path, int max_frames, bool& is_still)
{
  std::vector<cv::Mat> frames;
  is_still = false;
  if (fs::is_directory(path))
  {
    attention::pipeline::ImageListSource src(attention::pipeline::collect_image_paths(path));
    attention::pipeline::LimitedFrameSource lim(src, max_frames);
    attention::core::Frame f;
    while (lim.next(f))
      frames.push_back(f.image.clone());
    return frames;
  }
  std::string ext = fs::path(path).extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
  if (ext == ".avi" || ext == ".mp4" || ext == ".mov" || ext == ".mkv")
  {
    attention::pipeline::VideoFrameSource src(path);
    attention::pipeline::LimitedFrameSource lim(src, max_frames);
    attention::core::Frame f;
    while (lim.next(f))
      frames.push_back(f.image.clone());
    return frames;
  }
  cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
  if (img.empty())
    throw std::runtime_error("cannot read " + path);
  frames.push_back(img);
  is_still = true;
  return frames;
}

} // namespace

int main(int argc, char** argv)
{
  std::string input, config_path, json_path, only_csv;
  cv::Size resize_to, crop_to;
  int frames = -1, warmup = 3, runs = 1, cv_threads = 0;
  bool attend = false, serial = false, keep_stdout = false, do_hash = false, frame_diff = false;

  for (int i = 1; i < argc; ++i)
  {
    const std::string a = argv[i];
    auto need = [&](const char* what) -> std::string
    {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string(what) + " needs a value");
      return argv[++i];
    };
    try
    {
      if (a == "--help" || a == "-h")
      {
        print_help(argv[0]);
        return 0;
      }
      else if (a == "--input")
        input = need("--input");
      else if (a == "--config")
        config_path = need("--config");
      else if (a == "--size")
      {
        if (!parse_wxh(need("--size"), resize_to))
          throw std::runtime_error("--size expects WxH");
      }
      else if (a == "--crop")
      {
        if (!parse_wxh(need("--crop"), crop_to))
          throw std::runtime_error("--crop expects WxH");
      }
      else if (a == "--only")
        only_csv = need("--only");
      else if (a == "--frames")
        frames = std::stoi(need("--frames"));
      else if (a == "--warmup")
        warmup = std::stoi(need("--warmup"));
      else if (a == "--runs")
        runs = std::stoi(need("--runs"));
      else if (a == "--cv-threads")
        cv_threads = std::stoi(need("--cv-threads"));
      else if (a == "--json")
        json_path = need("--json");
      else if (a == "--attend")
        attend = true;
      else if (a == "--serial-features")
        serial = true;
      else if (a == "--stdout")
        keep_stdout = true;
      else if (a == "--hash")
        do_hash = true;
      else if (a == "--frame-diff")
        frame_diff = true;
      else
        throw std::runtime_error("unknown option " + a + " (see --help)");
    }
    catch (const std::exception& e)
    {
      std::cerr << "Error: " << e.what() << std::endl;
      return 1;
    }
  }
  if (input.empty())
  {
    std::cerr << "Usage: " << argv[0] << " --input <image|video|dir> [options]  (--help for details)" << std::endl;
    return 1;
  }

  try
  {
    if (cv_threads > 0)
      cv::setNumThreads(cv_threads);

    attention::config::ConfigLoader::Config cfg = config_path.empty()
                                                      ? attention::config::ConfigLoader::create_default()
                                                      : attention::config::ConfigLoader::load(config_path);
    if (!only_csv.empty())
    {
      const std::vector<std::string> keep = split_csv(only_csv);
      // A name that matches no configured feature is added by type with default
      // parameters, so any registered feature can be measured alone.
      for (const auto& name : keep)
      {
        const bool known = std::any_of(cfg.pipeline.features.begin(), cfg.pipeline.features.end(),
                                       [&](const auto& f) { return f.type == name || f.name == name; });
        if (!known)
          cfg.pipeline.features.emplace_back(name);
      }
      for (auto& spec : cfg.pipeline.features)
      {
        const bool hit = std::find(keep.begin(), keep.end(), spec.type) != keep.end() ||
                         std::find(keep.begin(), keep.end(), spec.name) != keep.end();
        spec.enabled = spec.enabled && hit;
      }
    }

    bool is_still = false;
    const int load_n = frames > 0 ? frames + warmup : 0;
    std::vector<cv::Mat> src_frames = load_frames(input, load_n, is_still);
    if (src_frames.empty())
      throw std::runtime_error("no frames in " + input);
    for (auto& f : src_frames)
    {
      if (resize_to.width > 0)
        cv::resize(f, f, resize_to, 0, 0, resize_to.width > f.cols ? cv::INTER_CUBIC : cv::INTER_LINEAR);
      if (crop_to.width > 0)
      {
        const cv::Rect r((f.cols - crop_to.width) / 2, (f.rows - crop_to.height) / 2, crop_to.width, crop_to.height);
        if (r.x < 0 || r.y < 0)
          throw std::runtime_error("--crop larger than the frame");
        f = f(r).clone();
      }
    }
    if (frame_diff)
    {
      const int thr[4] = {4, 8, 16, 32};
      std::vector<double> px[4], tl[4];
      for (size_t k = 1; k < src_frames.size(); ++k)
      {
        cv::Mat g0, g1, d;
        cv::cvtColor(src_frames[k - 1], g0, cv::COLOR_BGR2GRAY);
        cv::cvtColor(src_frames[k], g1, cv::COLOR_BGR2GRAY);
        cv::absdiff(g0, g1, d);
        for (int t = 0; t < 4; ++t)
        {
          cv::Mat m = d > thr[t];
          px[t].push_back(static_cast<double>(cv::countNonZero(m)) / static_cast<double>(m.total()));
          cv::Mat tiles;
          cv::resize(m, tiles, cv::Size(m.cols / 16, m.rows / 16), 0, 0, cv::INTER_AREA);
          tiles = tiles > 0; // any changed pixel marks its tile
          cv::dilate(tiles, tiles, cv::Mat::ones(3, 3, CV_8U));
          tl[t].push_back(static_cast<double>(cv::countNonZero(tiles)) / static_cast<double>(tiles.total()));
        }
      }
      auto med = [](std::vector<double> v)
      {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
      };
      auto avg = [](const std::vector<double>& v)
      {
        double s = 0;
        for (double x : v)
          s += x;
        return v.empty() ? 0.0 : s / static_cast<double>(v.size());
      };
      std::cout << "{\"frames\": " << src_frames.size() << ", \"levels\": {";
      for (int t = 0; t < 4; ++t)
        std::cout << (t ? ", " : "") << "\"" << thr[t] << "\": {\"pixels_median\": " << med(px[t])
                  << ", \"pixels_mean\": " << avg(px[t]) << ", \"tiles16_dilated_median\": " << med(tl[t])
                  << ", \"tiles16_dilated_mean\": " << avg(tl[t]) << "}";
      std::cout << "}}\n";
      return 0;
    }
    const int reps = is_still ? (frames > 0 ? frames : 30) : static_cast<int>(src_frames.size());
    const int n_frames = is_still ? reps : static_cast<int>(src_frames.size());

    // The pipeline logs every frame to std::cout; keep that out of the way
    // unless the log itself is under study (its cost is timed either way).
    std::ofstream null_out("/dev/null");
    std::streambuf* old_buf = std::cout.rdbuf();
    if (!keep_stdout)
      std::cout.rdbuf(null_out.rdbuf());

    std::map<std::string, Stat> stage;          // stage name -> ms per frame
    std::map<std::string, Stat> feat;           // feature name -> ms per frame
    std::map<std::string, Hasher> feature_hash; // per feature
    Hasher saliency_hash, peaks_hash, scan_hash;
    std::string size_str;
    int measured = 0;

    attention::system::AttentionSystem::Config sys_cfg;
    std::unique_ptr<attention::system::AttentionSystem> sys;
    std::unique_ptr<attention::pipeline::AttentionPipeline> pipe;
    if (attend)
    {
      attention::system::AttentionSystem::apply_config_yaml(cfg.attention_system_yaml, sys_cfg);
      sys_cfg.pipeline = cfg.pipeline;
      sys = std::make_unique<attention::system::AttentionSystem>(sys_cfg);
    }
    else
    {
      pipe = std::make_unique<attention::pipeline::AttentionPipeline>(cfg.pipeline);
      pipe->set_serial_features(serial);
    }
    // The attend path owns its pipeline; the serial knob needs a handle to it.
    auto pipeline_of = [&]() -> const attention::pipeline::AttentionPipeline&
    { return attend ? sys->pipeline() : *pipe; };
    if (attend && serial)
      std::cerr << "note: --serial-features is ignored with --attend (the system owns its pipeline)\n";

    for (int run = 0; run < runs; ++run)
    {
      if (attend)
        sys->reset();
      else
        pipe->reset_state();

      for (int k = 0; k < n_frames; ++k)
      {
        const cv::Mat& img = is_still ? src_frames[0] : src_frames[k];
        if (is_still)
        {
          // An independent still: no onset history, fresh selection state.
          if (attend)
            sys->reset();
          else
            pipe->reset_state();
        }

        const long long cpu0 = process_cpu_ns();
        const auto t0 = SteadyClock::now();
        if (attend)
          sys->process_frame(img, "bench");
        else
        {
          pipe->load_image(img, "bench");
          pipe->process();
        }
        const long long wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(SteadyClock::now() - t0).count();

        const long long cpu_ns = process_cpu_ns() - cpu0;
        const attention::pipeline::AttentionPipeline& p = pipeline_of();
        const auto& t = p.get_timing();
        size_str = std::to_string(img.cols) + "x" + std::to_string(img.rows);

        // Hash every frame (including warmup, so a before/after pair sees the same data).
        if (do_hash)
        {
          for (const auto& f : p.get_features())
            feature_hash[f.name].mat(f.data);
          saliency_hash.mat(p.get_saliency_map().map);
          for (const auto& pk : p.get_saliency_map().peaks)
          {
            peaks_hash.bytes(&pk.location.x, sizeof(int));
            peaks_hash.bytes(&pk.location.y, sizeof(int));
            peaks_hash.bytes(&pk.value, sizeof(float));
          }
          if (attend && sys->current_focus() != nullptr)
          {
            const auto* fo = sys->current_focus();
            const int v[7] = {fo->frame,  fo->label,  fo->location.x, fo->location.y,
                              fo->bbox.x, fo->bbox.y, fo->bbox.width};
            scan_hash.bytes(v, sizeof(v));
            scan_hash.bytes(&fo->saliency, sizeof(float));
          }
        }

        const int idx = is_still ? k : k;
        if (idx < warmup)
          continue;
        ++measured;

        long long accounted = t.ns.pyramid_ns + t.ns.gabor_ns + t.ns.features_ns + t.ns.fusion_ns + t.ns.selection_ns +
                              t.ns.log_ns + t.ns.tail_ns;
        stage["pyramid"].add(t.ns.pyramid_ns);
        stage["gabor_banks"].add(t.ns.gabor_ns);
        stage["features_block"].add(t.ns.features_ns);
        stage["fusion"].add(t.ns.fusion_ns);
        stage["selection"].add(t.ns.selection_ns);
        stage["log_output"].add(t.ns.log_ns);
        stage["tail_prev_gray"].add(t.ns.tail_ns);
        stage["stage1_in_process"].add(t.ns.total_ns);
        stage["stage1_unaccounted"].add(t.ns.total_ns - accounted);
        long long stage2 = 0;
        if (attend)
        {
          const auto& s2 = sys->second_stage_timing();
          stage["s2_camera"].add(s2.camera_ns);
          stage["s2_clusters"].add(s2.clusters_ns);
          stage["s2_objectfile_update"].add(s2.update_ns);
          stage["s2_behavior_history"].add(s2.behavior_ns);
          stage["s2_processors"].add(s2.processors_ns);
          stage["s2_total"].add(s2.total_ns);
          stage2 = s2.total_ns;
        }
        stage["wall_per_frame"].add(wall_ns);
        stage["cpu_per_frame"].add(cpu_ns);
        stage["outside_timed_stages"].add(wall_ns - accounted - stage2);
        for (const auto& kv : t.ns.feature_ns)
          feat[kv.first].add(kv.second);
      }
    }
    std::cout.rdbuf(old_buf);

    // ---- report ----
    const char* omp_env = std::getenv("OMP_NUM_THREADS");
    const char* cvf_env = std::getenv("OPENCV_FOR_THREADS_NUM");
    if (!json_path.empty())
    {
      std::ofstream js(json_path);
      js << std::fixed << std::setprecision(4);
      js << "{\n  \"config\": \"" << json_escape(config_path) << "\",\n  \"input\": \"" << json_escape(input)
         << "\",\n  \"frame_size\": \"" << size_str << "\",\n  \"mode\": \"" << (attend ? "attend" : "pipeline")
         << "\",\n  \"stream\": " << (is_still ? "false" : "true") << ",\n  \"measured_frames\": " << measured
         << ",\n  \"cv_threads_arg\": " << cv_threads << ",\n  \"cv_threads_effective\": " << cv::getNumThreads()
         << ",\n  \"omp_num_threads_env\": \"" << (omp_env ? omp_env : "") << "\",\n  \"opencv_for_threads_env\": \""
         << (cvf_env ? cvf_env : "") << "\",\n  \"serial_features\": " << (serial ? "true" : "false")
         << ",\n  \"stages_ms\": {\n";
      bool first = true;
      for (const auto& kv : stage)
      {
        js << (first ? "" : ",\n") << "    \"" << kv.first << "\": {\"median\": " << kv.second.median()
           << ", \"min\": " << kv.second.min() << ", \"mean\": " << kv.second.mean() << ", \"p90\": " << kv.second.p90()
           << "}";
        first = false;
      }
      js << "\n  },\n  \"features_ms\": {\n";
      first = true;
      for (const auto& kv : feat)
      {
        js << (first ? "" : ",\n") << "    \"" << json_escape(kv.first) << "\": {\"median\": " << kv.second.median()
           << ", \"min\": " << kv.second.min() << ", \"mean\": " << kv.second.mean() << "}";
        first = false;
      }
      js << "\n  }";
      if (do_hash)
      {
        js << ",\n  \"hashes\": {\n    \"saliency\": \"" << hex(saliency_hash.h) << "\",\n    \"peaks\": \""
           << hex(peaks_hash.h) << "\",\n    \"scanpath\": \"" << hex(scan_hash.h) << "\",\n    \"features\": {";
        first = true;
        for (const auto& kv : feature_hash)
        {
          js << (first ? "" : ", ") << "\"" << json_escape(kv.first) << "\": \"" << hex(kv.second.h) << "\"";
          first = false;
        }
        js << "}\n  }";
      }
      js << "\n}\n";
    }
    else
    {
      std::cout << "config: " << (config_path.empty() ? "(default)" : config_path) << "   input: " << input << "   "
                << size_str << "   " << (is_still ? "still x" : "stream, frames ") << measured
                << "   cv-threads: " << cv::getNumThreads() << (serial ? "   serial features" : "") << "\n";
      std::cout << std::fixed << std::setprecision(3);
      std::cout << std::left << std::setw(26) << "stage" << std::right << std::setw(11) << "median ms" << std::setw(11)
                << "min ms" << std::setw(11) << "mean ms" << "\n";
      for (const auto& kv : stage)
        std::cout << std::left << std::setw(26) << kv.first << std::right << std::setw(11) << kv.second.median()
                  << std::setw(11) << kv.second.min() << std::setw(11) << kv.second.mean() << "\n";
      std::cout << "-- features (concurrent: they overlap in wall time)\n";
      for (const auto& kv : feat)
        std::cout << std::left << std::setw(26) << kv.first << std::right << std::setw(11) << kv.second.median()
                  << std::setw(11) << kv.second.min() << std::setw(11) << kv.second.mean() << "\n";
      if (do_hash)
      {
        std::cout << "-- hashes\nsaliency " << hex(saliency_hash.h) << "\npeaks    " << hex(peaks_hash.h)
                  << "\nscanpath " << hex(scan_hash.h) << "\n";
        for (const auto& kv : feature_hash)
          std::cout << "feature " << kv.first << " " << hex(kv.second.h) << "\n";
      }
    }
    return 0;
  }
  catch (const std::exception& e)
  {
    std::cerr << "Error: " << e.what() << std::endl;
    return 1;
  }
}
