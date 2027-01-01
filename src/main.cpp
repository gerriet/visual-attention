// Main entry point for the Attention Framework
// Phase 1: Minimal working system

#include "attention/config/config_loader.h"
#include "attention/fusion/top_down_weights.h"
#include "attention/io/provenance.h"
#include "attention/io/result_writer.h"
#include "attention/io/scanpath_writer.h"
#include "attention/io/trace_writer.h"
#include "attention/pipeline/attention_pipeline.h"
#include "attention/system/attention_system.h"
#include "attention/system/live_demonstrator.h"
#include "attention/visualization/visualizer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

// Add a feature the CLI mode wants (stereo, onset) unless the config already
// mentions it: a weight, or `enabled: false`, from --config stands.
// --print-config: every mode resolves its configuration as usual, prints it
// instead of running, and stops. Set once in main() before any mode starts.
bool g_print_config = false;
// The configuration the running mode resolved to, as print_config_and_stop() last saw it.
std::string g_resolved_config;

/**
 * Call where a mode has its final configuration and has not yet done any work.
 * @return true if the mode should stop: the text was printed to stdout, and
 *         nothing else was, so the output can be piped into `shasum -a 256` (the
 *         config hash of the outputs) or saved as a profile.
 */
bool print_config_and_stop(const std::string& resolved_config)
{
  g_resolved_config = resolved_config;
  if (g_print_config)
  {
    std::cout << resolved_config;
  }
  return g_print_config;
}

/**
 * For a mode that writes pictures into a directory: the run's provenance as
 * <directory>/attention_run.json. A picture cannot say what produced it, so the
 * directory does. The object is the one the JSON outputs carry
 * (docs/INTERCHANGE_FORMAT.md, "Provenance"), with the configuration
 * --print-config prints for the same arguments.
 *
 * Precondition: print_config_and_stop() was called, which every mode does once
 * its configuration is final.
 * A directory that cannot be written gets a warning and not an error: the
 * pictures the mode is about to write there fail the same way, on their own.
 */
void record_run(const fs::path& directory, const unsigned* seed = nullptr)
{
  std::error_code ignored;
  fs::create_directories(directory, ignored);
  const fs::path path = directory / "attention_run.json";
  std::ofstream out(path.string());
  out << "{\n  \"schema\": \"attention-run/v1\",\n  \"provenance\": "
      << attention::io::provenance_json(g_resolved_config, seed, "  ") << "\n}\n";
  if (!out)
  {
    std::cerr << "Warning: could not write the run record " << path.string() << std::endl;
  }
}

void add_feature_if_absent(attention::pipeline::PipelineConfig& config, const std::string& type, float weight)
{
  for (auto& spec : config.features)
  {
    if (spec.type == type)
    {
      return;
    }
  }
  attention::pipeline::FeatureSpec spec(type, weight);
  config.features.push_back(spec);
}

// A right image is only read by the stereo feature. Supplying one to a run
// without an enabled stereo feature used to produce a monocular result under a
// stereo name, so say it instead.
void require_stereo_feature(const attention::pipeline::PipelineConfig& config, const std::string& mode)
{
  for (const auto& spec : config.features)
  {
    if (spec.type == "stereo" && spec.enabled)
    {
      return;
    }
  }
  throw std::runtime_error(mode +
                           ": a right image was given but no stereo feature is enabled in the config, so it "
                           "would be ignored. Add a 'stereo' feature (see configs/demo_stereo.yaml) or drop the "
                           "right image.");
}

// A mode's option loop ends here for anything it does not take: a typo, or an
// option without its value, must not run as if it had not been written.
[[noreturn]] void reject_argument(const std::string& mode, const std::string& arg)
{
  throw std::runtime_error("unknown option or missing value: '" + arg + "' (" + mode + "; see --help)");
}

// Save the per-frame outputs of a stream (saliency, scan path) into a
// per-frame subdirectory. Shared by batch and sequence modes.
void save_frame_outputs(attention::pipeline::AttentionPipeline& p, const fs::path& output_dir)
{
  fs::create_directories(output_dir);
  const auto& frame = p.get_frame();
  cv::imwrite((output_dir / "00_original.png").string(), frame.image);
  int idx = 1;
  for (const auto& feature : p.get_features())
  {
    cv::Mat feature_vis = attention::visualization::visualize_feature_map(feature);
    cv::imwrite((output_dir / ("0" + std::to_string(idx) + "_" + feature.name + ".png")).string(), feature_vis);
    idx++;
  }
  cv::Mat saliency_vis =
      attention::visualization::visualize_saliency_map(p.get_saliency_map(), frame.image, "", true, false);
  cv::imwrite((output_dir / "99_saliency.png").string(), saliency_vis);
  cv::Mat scan_path_vis = attention::visualization::visualize_scan_path(p.get_saliency_map(), frame.image);
  cv::imwrite((output_dir / "98_scan_path.png").string(), scan_path_vis);
}

// Process a temporal sequence (image directory or video file). Unlike batch
// mode, RunState is NOT reset between frames — onset/motion and neural-field
// dynamics carry across the stream (M5).
void process_sequence(const std::string& path, attention::pipeline::PipelineConfig& config,
                      const std::string& output_base)
{
  add_feature_if_absent(config, "onset", 1.0f);
  attention::pipeline::AttentionPipeline pipeline(config);

  std::unique_ptr<attention::pipeline::FrameSource> source;
  std::vector<std::string> image_paths;
  if (fs::is_directory(path))
  {
    image_paths = attention::pipeline::collect_image_paths(path);
    std::cout << "Sequence: " << image_paths.size() << " frames from directory " << path << std::endl;
    source = std::make_unique<attention::pipeline::ImageListSource>(image_paths);
  }
  else
  {
    std::cout << "Sequence: video " << path << std::endl;
    source = std::make_unique<attention::pipeline::VideoFrameSource>(path);
  }

  const std::string out_base = output_base.empty() ? "results/sequence" : output_base;
  record_run(out_base);
  size_t processed = 0;
  pipeline.process_stream(
      *source,
      [&](attention::pipeline::AttentionPipeline& p)
      {
        std::ostringstream name;
        name << "frame_" << std::setw(4) << std::setfill('0') << p.get_frame().frame_number;
        fs::path output_dir = fs::path(out_base) / name.str();
        save_frame_outputs(p, output_dir);
        ++processed;
        std::cout << "  [" << processed << "] " << name.str() << ": " << p.get_saliency_map().peaks.size()
                  << " peaks -> " << output_dir.string() << std::endl;
        // NOTE: no reset_state() — this is a temporal stream.
      },
      [](const std::exception& e)
      {
        std::cerr << "  ✗ Error: " << e.what() << std::endl;
        return true;
      });

  std::cout << "Sequence processing complete (" << processed << " frames)." << std::endl;
}

// Draw the object files annotated as in the thesis figures: white = current
// focus, red = never selected, blue = previously selected; plus the focus box.
cv::Mat annotate_objects(const attention::system::AttentionSystem& sys)
{
  const auto& frame = sys.pipeline().get_frame();
  cv::Mat vis;
  if (frame.image.channels() == 1)
  {
    cv::cvtColor(frame.image, vis, cv::COLOR_GRAY2BGR);
  }
  else
  {
    vis = frame.image.clone();
  }
  const auto* focus = sys.current_focus();
  for (const auto& obj : sys.active_files())
  {
    cv::Scalar color = obj.ever_selected() ? cv::Scalar(255, 0, 0) : cv::Scalar(0, 0, 255); // BGR: blue / red
    if (focus && obj.label == focus->label)
    {
      color = cv::Scalar(255, 255, 255); // white = current focus
    }
    cv::rectangle(vis, obj.bbox, color, 2);
    cv::putText(vis, std::to_string(obj.label), obj.centroid, cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
  }
  return vis;
}

// Options of the --attend mode (second stage + behavior over a stream).
struct AttendOptions
{
  std::string output_dir;
  std::string emit_scanpath;
  bool user_config = false;
  // The options from here to mog2_max_rois override a key of the profile's
  // attention_system: section. Unset (empty, negative, not given) keeps what
  // the profile says, so that a profile alone can describe a run.
  std::string behavior;
  float ior_radius = -1.0f;
  float ior_decay = -1.0f;
  bool motion_prediction = false;
  bool appearance_matching = false;
  std::string system_yaml;             // the config's attention_system: section (M19)
  std::set<std::string> given;         // the keys the profile sets (ConfigLoader::Config::given)
  bool processors_given = false;       // --processors, also with an empty list
  std::vector<std::string> processors; // recognition processors on attended ROIs (M13)
  std::string process_cadence;         // dwell | frame | full-frame
  float roi_margin = -1.0f;
  std::string controller; // attention | none | mog2 | random-window (H2 controls)
  int process_stride = 0; // full-frame detector on every k-th frame
  int mog2_max_rois = 0;
  // Not configuration: which repetition this run is, and what it is fed.
  unsigned seed = 0;                // random behavior / random-window generator
  std::string window_schedule;      // CSV frame,w,h for --controller random-window
  int max_frames = 0;               // 0 = whole stream
  bool save_frames = true;          // per-frame objects.png (off for sweeps)
  std::string right_dir;            // stereo: the right images of the pair sequence
  std::string emit_trace;           // per-frame trace directory (attention-trace/v1)
  std::vector<std::string> shadows; // --shadow tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C]
  std::string shadow_dir;           // --shadow-dir: one scanpath JSON per shadow behavior
};

// Parse "tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C]" and attach it as a
// shadow behavior (several inhibition settings scored on one first-stage pass).
void add_shadow(attention::system::AttentionSystem& sys, const std::string& spec,
                const attention::system::IorBehavior::Params& defaults)
{
  const auto eq = spec.find('=');
  if (eq == std::string::npos || eq == 0)
  {
    throw std::runtime_error("--shadow expects tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C], got '" + spec +
                             "'");
  }
  const std::string tag = spec.substr(0, eq);
  std::stringstream rest(spec.substr(eq + 1));
  std::string part;
  std::getline(rest, part, ',');
  const std::string behavior = part;
  attention::system::IorBehavior::Params params = defaults;
  while (std::getline(rest, part, ','))
  {
    const auto kv = part.find('=');
    if (kv == std::string::npos)
    {
      throw std::runtime_error("--shadow: bad option '" + part + "' in '" + spec + "'");
    }
    const std::string key = part.substr(0, kv);
    const float value = std::stof(part.substr(kv + 1));
    if (key == "radius")
    {
      params.ior_radius = value;
    }
    else if (key == "strength")
    {
      params.ior_strength = value;
    }
    else if (key == "decay")
    {
      params.ior_decay = value;
    }
    else if (key == "cap")
    {
      params.object_cap = value;
    }
    else
    {
      throw std::runtime_error("--shadow: unknown option '" + key + "' (radius, strength, decay, cap)");
    }
  }
  if (behavior == "exploration" || behavior == "identification")
  {
    throw std::runtime_error("--shadow supports the IOR family only (greedy, spatial-ior, spatial-ior-mc, object-ior)");
  }
  sys.add_shadow_behavior(tag, behavior, params);
}

// --attend and --live select the focus from object files through a behavior.
// The first stage's own selection has no reader there: its strategy, its
// parameters and the peak budget change no scanpath, no object file and no
// frame (checked key by key, docs/FIXES_2026-12.md under SYS-1). A profile
// that sets them looks like an arm it is not, which is how the random control
// of H2 ran as plain attention, so they are refused.
//
// Two values stay legal because they claim nothing: "none", and "nms", which
// the profiles written before "none" existed use as the cheap placeholder
// (configs/thesis/attend*.yaml, which are frozen). With nothing set the first
// stage selects nothing.
//
// @param field_clusters attention_system.cluster_source is field: the second
//        stage then reads selection_params as its own field's parameters.
void resolve_first_stage_selection(attention::pipeline::PipelineConfig& pipeline, const std::set<std::string>& given,
                                   bool field_clusters, const std::string& mode)
{
  std::vector<attention::config::InertKey> inert;
  const std::string selection = pipeline.effective_selection();
  const bool selection_given = given.count("pipeline.selection") > 0 || pipeline.enable_ior;
  if (selection_given && selection != "nms" && selection != "none")
  {
    std::string reason = "'selection: " + selection +
                         "' cannot take effect here, the focus is chosen by the behavior from object files and the "
                         "pipeline's peaks are not used. Leave it out or write none.";
    if (selection == "random")
    {
      reason +=
          " The random controls of this mode are --behavior random (a random object file) and --controller "
          "random-window (see configs/control_random_roi.yaml).";
    }
    else if (selection == "ior")
    {
      reason += " Inhibition of return in this mode is attention_system.behavior: spatial-ior or object-ior.";
    }
    else if (selection == "neural-field" || selection == "neural-field-3d")
    {
      reason +=
          " A neural field in this mode is attention_system.cluster_source: field, which takes its "
          "parameters from selection_params.";
    }
    inert.push_back({given.count("pipeline.selection") > 0 ? "pipeline.selection" : "peaks.enable_ior", reason});
  }
  if (!field_clusters)
  {
    inert.push_back({"pipeline.selection_params",
                     "parameters of the first stage's selection, which is not used here. Only "
                     "attention_system.cluster_source: field reads them, as its field's parameters."});
  }
  inert.push_back({"peaks",
                   "the peak budget limits the first stage's peaks, which are not used here. What becomes an "
                   "object is set by attention_system: segment_fraction, segment_min, min_cluster_size."});
  attention::config::require_keys_take_effect(given, inert, mode);
  if (!selection_given)
  {
    pipeline.selection = "none";
  }
}

// The modes that stop after the first stage (single image, --stereo, --batch,
// --sequence) never build a second stage, so nothing in them reads the
// attention_system section or the priority channels that live on object files
// and on the focus history. A profile written for --attend would run here as
// its first stage alone and be taken for the whole.
void require_first_stage_profile(const std::set<std::string>& given, const std::string& mode)
{
  const std::string second_stage = "read by the second stage only, which this mode does not run (--attend does).";
  attention::config::require_keys_take_effect(given,
                                              {{"attention_system", second_stage},
                                               {"priority.object_value_weight", second_stage},
                                               {"priority.object_value_per_selection", second_stage},
                                               {"priority.object_value_decay", second_stage},
                                               {"priority.location_history_weight", second_stage},
                                               {"priority.location_history_decay", second_stage},
                                               {"priority.location_history_radius", second_stage}},
                                              mode);
}

std::vector<attention::system::AttentionSystem::ScheduledWindow> read_window_schedule(const std::string& path)
{
  std::ifstream in(path);
  if (!in)
  {
    throw std::runtime_error("--window-schedule: cannot read " + path);
  }
  std::vector<attention::system::AttentionSystem::ScheduledWindow> schedule;
  std::string line;
  while (std::getline(in, line))
  {
    if (line.empty() || line[0] == '#')
    {
      continue;
    }
    attention::system::AttentionSystem::ScheduledWindow w;
    char c1 = 0, c2 = 0;
    std::istringstream row(line);
    if (!(row >> w.frame >> c1 >> w.width >> c2 >> w.height) || c1 != ',' || c2 != ',')
    {
      throw std::runtime_error("--window-schedule: expected 'frame,width,height', got '" + line + "'");
    }
    schedule.push_back(w);
  }
  return schedule;
}

// Run the AttentionSystem (second stage + behavior) over a temporal sequence
// (image directory or video) and emit its scanpath.
void process_attend(const std::string& path, attention::pipeline::PipelineConfig& pipeline_config,
                    const AttendOptions& opt)
{
  if (!opt.right_dir.empty())
  {
    require_stereo_feature(pipeline_config, "--attend --right");
  }
  if (!opt.user_config)
  {
    add_feature_if_absent(pipeline_config, "onset", 1.0f); // motion helps track objects
  }

  attention::system::AttentionSystem::Config cfg;
  attention::system::AttentionSystem::apply_config_yaml(opt.system_yaml, cfg); // the config's attention_system:
  resolve_first_stage_selection(pipeline_config, opt.given,
                                cfg.cluster_source == attention::system::AttentionSystem::Config::ClusterSource::Field,
                                "--attend");
  cfg.pipeline = pipeline_config;
  // The CLI tracking flags switch the aids on; they never switch a config's off.
  cfg.object_store.motion_prediction = cfg.object_store.motion_prediction || opt.motion_prediction;
  cfg.object_store.appearance_matching = cfg.object_store.appearance_matching || opt.appearance_matching;
  if (!opt.behavior.empty())
  {
    cfg.behavior = opt.behavior; // dynamic-IOR ablation: greedy / spatial-ior / object-ior / exploration
  }
  if (opt.ior_radius > 0.0f)
  {
    cfg.ior_params.ior_radius = opt.ior_radius;
  }
  if (opt.ior_decay > 0.0f)
  {
    cfg.ior_params.ior_decay = opt.ior_decay;
  }
  if (opt.processors_given)
  {
    cfg.processors = opt.processors;
  }
  if (!opt.process_cadence.empty())
  {
    cfg.processor_cadence = attention::system::AttentionSystem::parse_cadence(opt.process_cadence);
  }
  if (opt.roi_margin >= 0.0f)
  {
    cfg.roi_margin = opt.roi_margin;
  }
  if (!opt.controller.empty())
  {
    cfg.controller = attention::system::AttentionSystem::parse_controller(opt.controller);
  }
  if (opt.process_stride > 0)
  {
    cfg.process_stride = opt.process_stride;
  }
  if (opt.mog2_max_rois > 0)
  {
    cfg.mog2_max_rois = opt.mog2_max_rois;
  }
  cfg.random_seed = opt.seed;
  if (print_config_and_stop(attention::system::AttentionSystem::config_yaml(cfg)))
  {
    return;
  }
  if (cfg.controller == attention::system::AttentionSystem::Controller::RandomWindow)
  {
    if (opt.window_schedule.empty())
    {
      throw std::runtime_error("--controller random-window needs --window-schedule <csv>");
    }
    cfg.window_schedule = read_window_schedule(opt.window_schedule);
  }
  attention::system::AttentionSystem sys(cfg);
  for (const auto& spec : opt.shadows)
  {
    add_shadow(sys, spec, cfg.ior_params);
  }

  std::unique_ptr<attention::pipeline::FrameSource> source;
  if (!opt.right_dir.empty())
  {
    // A stereo stream: the depth feature needs a right image per frame, so the
    // two directories are read in lock step (StereoImageSource).
    if (!fs::is_directory(path) || !fs::is_directory(opt.right_dir))
    {
      throw std::runtime_error("--attend with --right needs two directories of images");
    }
    std::vector<std::string> left = attention::pipeline::collect_image_paths(path);
    std::vector<std::string> right = attention::pipeline::collect_image_paths(opt.right_dir);
    if (left.empty())
    {
      throw std::runtime_error("--attend: no images in " + path);
    }
    if (left.size() != right.size())
    {
      throw std::runtime_error("--attend --right: " + std::to_string(left.size()) + " left images but " +
                               std::to_string(right.size()) + " right ones");
    }
    std::cout << "Attend: " << left.size() << " stereo pairs from " << path << " + " << opt.right_dir << std::endl;
    source = std::make_unique<attention::pipeline::StereoImageSource>(std::move(left), std::move(right));
  }
  else if (fs::is_directory(path))
  {
    std::vector<std::string> frames = attention::pipeline::collect_image_paths(path);
    std::cout << "Attend: " << frames.size() << " frames from directory " << path << std::endl;
    source = std::make_unique<attention::pipeline::ImageListSource>(frames);
  }
  else
  {
    std::cout << "Attend: video " << path << std::endl;
    source = std::make_unique<attention::pipeline::VideoFrameSource>(path);
  }
  attention::pipeline::LimitedFrameSource limited(*source, opt.max_frames);

  const std::string out_base = opt.output_dir.empty() ? "results/attend" : opt.output_dir;
  // The per-frame picture shows the object files on the pipeline's frame. The
  // baseline controllers run neither, so there is nothing to draw: without this
  // they stopped with an OpenCV assertion unless --no-save-frames was given.
  const bool save_frames =
      opt.save_frames && cfg.controller == attention::system::AttentionSystem::Controller::Attention;
  if (opt.save_frames && !save_frames)
  {
    std::cout << "Attend: --controller " << attention::system::AttentionSystem::controller_name(cfg.controller)
              << " builds no object files; no per-frame objects.png is written" << std::endl;
  }
  if (save_frames)
  {
    const unsigned seed = cfg.random_seed;
    record_run(out_base, &seed);
  }
  std::unique_ptr<attention::io::TraceWriter> trace;
  if (!opt.emit_trace.empty())
  {
    trace = std::make_unique<attention::io::TraceWriter>(opt.emit_trace);
  }
  sys.process_stream(limited,
                     [&](attention::system::AttentionSystem& s)
                     {
                       if (trace)
                       {
                         trace->write_frame(s);
                       }
                       std::ostringstream name;
                       name << "frame_" << std::setw(4) << std::setfill('0') << s.frame_index();
                       if (save_frames)
                       {
                         fs::path dir = fs::path(out_base) / name.str();
                         fs::create_directories(dir);
                         cv::imwrite((dir / "objects.png").string(), annotate_objects(s));
                       }
                       const auto* focus = s.current_focus();
                       std::cout << "  " << name.str() << ": " << s.active_files().size() << " objects";
                       if (focus)
                       {
                         std::cout << ", focus #" << focus->label << " at (" << focus->location.x << ","
                                   << focus->location.y << ")";
                       }
                       std::cout << std::endl;
                     });

  if (trace)
  {
    trace->finish(sys);
    std::cout << "✓ Saved trace: " << opt.emit_trace << " (" << trace->frames_written() << " frames)" << std::endl;
  }
  std::cout << "Attend complete: " << sys.scanpath().size() << " foci over " << sys.frame_index() << " frames."
            << std::endl;
  for (const auto& entry : sys.processor_stats())
  {
    const auto& s = entry.second;
    std::cout << "  processor " << entry.first << ": " << s.calls << " calls, " << s.pixels << " px, " << std::fixed
              << std::setprecision(1) << s.ms << " ms" << std::endl;
  }

  if (!opt.emit_scanpath.empty())
  {
    attention::io::ScanpathWriter::write(sys, opt.emit_scanpath);
    std::cout << "✓ Saved scanpath: " << opt.emit_scanpath << std::endl;
  }
  if (!opt.shadow_dir.empty())
  {
    for (const auto& shadow : sys.shadow_runs())
    {
      attention::io::ScanpathWriter::write_shadow(sys, shadow,
                                                  (fs::path(opt.shadow_dir) / (shadow.tag + ".json")).string());
    }
  }
}

std::vector<std::string> split_csv(const std::string& s)
{
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
  {
    if (!item.empty())
    {
      out.push_back(item);
    }
  }
  return out;
}

// Live demonstrator (M8): attention on a webcam / video / frame directory with
// object-file plugins running on attended ROIs, drawn as an overlay. Interactive
// (imshow, ESC to quit) or headless (save annotated frames).
void process_live(const std::string& source, attention::system::LiveDemonstrator::Config cfg, bool display,
                  int max_frames, const std::string& output_dir)
{
  std::unique_ptr<attention::pipeline::FrameSource> src;
  if (fs::is_directory(source))
  {
    src = std::make_unique<attention::pipeline::ImageListSource>(attention::pipeline::collect_image_paths(source));
    std::cout << "Live: frame directory " << source << std::endl;
  }
  else
  {
    src = std::make_unique<attention::pipeline::VideoSource>(source);
    std::cout << "Live: " << source << std::endl;
  }

  attention::system::LiveDemonstrator demo(cfg);
  demo.reset();

  const std::string window = "Attention (live) - ESC to quit";
  if (display)
  {
    cv::namedWindow(window, cv::WINDOW_AUTOSIZE);
  }
  const std::string out_base = output_dir.empty() ? "results/live" : output_dir;
  if (!display)
  {
    record_run(out_base);
  }

  attention::core::Frame frame;
  int count = 0;
  while (src->next(frame))
  {
    cv::Mat annotated = demo.process(frame.image);
    const auto* focus = demo.system().current_focus();

    if (display)
    {
      cv::imshow(window, annotated);
      if (cv::waitKey(1) == 27) // ESC
      {
        break;
      }
    }
    else
    {
      fs::create_directories(out_base);
      std::ostringstream name;
      name << "frame_" << std::setw(4) << std::setfill('0') << count << ".png";
      cv::imwrite((fs::path(out_base) / name.str()).string(), annotated);
    }

    std::cout << "  frame " << count << ": " << demo.system().active_files().size() << " objects, "
              << demo.annotations().size() << " annotations";
    if (focus)
    {
      std::cout << ", focus #" << focus->label;
    }
    std::cout << std::endl;

    ++count;
    if (max_frames > 0 && count >= max_frames)
    {
      break;
    }
  }
  if (display)
  {
    cv::destroyAllWindows();
  }
  std::cout << "Live complete: " << count << " frames." << std::endl;
}

void process_batch(const std::string& directory, const attention::pipeline::PipelineConfig& config,
                   const std::string& output_base = "")
{
  std::vector<std::string> image_paths = attention::pipeline::collect_image_paths(directory);

  std::cout << "Found " << image_paths.size() << " images in " << directory << std::endl;
  std::cout << "Processing batch..." << std::endl;
  std::cout << std::endl;

  attention::pipeline::AttentionPipeline pipeline(config);

  // Statistics tracking with overflow prevention
  struct Stats
  {
    long min = LONG_MAX;
    long max = 0;
    double sum = 0.0; // Use double to prevent overflow
    int count = 0;

    void add(long value)
    {
      if (value < min)
        min = value;
      if (value > max)
        max = value;
      sum += static_cast<double>(value);
      count++;
    }

    double mean() const { return count > 0 ? sum / count : 0.0; }
  };

  Stats pyramid_stats, integration_stats, peak_stats, total_stats;
  std::map<std::string, Stats> feature_stats;

  // Process the directory as a stream; per-image output happens in the
  // callback after each frame
  attention::pipeline::ImageListSource source(image_paths);
  size_t processed_count = 0;
  std::set<std::string> recorded_bases; // output directories that have their run record

  pipeline.process_stream(
      source,
      [&](attention::pipeline::AttentionPipeline& p)
      {
        const auto& frame = p.get_frame();
        fs::path input_path(frame.source_path);
        std::string filename = input_path.stem().string();
        ++processed_count;

        const auto& timing = p.get_timing();
        std::cout << "[" << processed_count << "/" << image_paths.size() << "] " << filename << ": " << frame.width()
                  << "x" << frame.height() << ", " << p.get_features().size() << " features, "
                  << p.get_saliency_map().peaks.size() << " peaks, " << timing.total_ms() << " ms" << std::endl;

        // Determine output directory
        const fs::path base = output_base.empty() ? input_path.parent_path() / "results_batch" : fs::path(output_base);
        const fs::path output_dir = base / filename;
        fs::create_directories(output_dir);
        if (recorded_bases.insert(base.string()).second)
        {
          record_run(base);
        }

        // Save original
        cv::imwrite((output_dir / "00_original.png").string(), frame.image);

        // Save each feature
        int idx = 1;
        for (const auto& feature : p.get_features())
        {
          cv::Mat feature_vis = attention::visualization::visualize_feature_map(feature);
          std::string feature_filename = "0" + std::to_string(idx) + "_" + feature.name + ".png";
          cv::imwrite((output_dir / feature_filename).string(), feature_vis);
          idx++;
        }

        // Save saliency map
        cv::Mat saliency_vis =
            attention::visualization::visualize_saliency_map(p.get_saliency_map(), frame.image, "", true, false);
        cv::imwrite((output_dir / "99_saliency.png").string(), saliency_vis);

        // Save scan path visualization
        cv::Mat scan_path_vis = attention::visualization::visualize_scan_path(p.get_saliency_map(), frame.image);
        cv::imwrite((output_dir / "98_scan_path.png").string(), scan_path_vis);

        // Save combined visualization
        cv::Mat combined = p.visualize(false);
        cv::imwrite((output_dir / "combined.png").string(), combined);

        // Save timing information
        std::ofstream timing_file((output_dir / "timing.txt").string());
        timing_file << "Performance Timing (ms)" << std::endl;
        timing_file << "======================" << std::endl;
        timing_file << "Image size: " << frame.width() << "x" << frame.height() << std::endl;
        timing_file << std::endl;
        timing_file << "Pyramid computation: " << timing.pyramid_ms << " ms" << std::endl;
        for (const auto& pair : timing.feature_ms)
        {
          timing_file << "Feature '" << pair.first << "': " << pair.second << " ms" << std::endl;
        }
        timing_file << "Integration: " << timing.integration_ms << " ms" << std::endl;
        timing_file << "Peak detection: " << timing.peak_detection_ms << " ms" << std::endl;
        timing_file << std::endl;
        timing_file << "Total: " << timing.total_ms() << " ms" << std::endl;
        timing_file.close();

        // Collect statistics
        pyramid_stats.add(timing.pyramid_ms);
        integration_stats.add(timing.integration_ms);
        peak_stats.add(timing.peak_detection_ms);
        total_stats.add(timing.total_ms());
        for (const auto& pair : timing.feature_ms)
        {
          feature_stats[pair.first].add(pair.second);
        }

        std::cout << "  ✓ Saved to: " << output_dir.string() << std::endl;
        std::cout << std::endl;

        // Batch images are independent stills, not a temporal stream: clear
        // per-run state (neural-field activity, IOR map) between images
        p.reset_state();
      },
      [](const std::exception& e)
      {
        // Log and continue with the remaining images (v1 batch semantics)
        std::cerr << "  ✗ Error: " << e.what() << std::endl << std::endl;
        return true;
      });

  std::cout << "Batch processing complete!" << std::endl;
  std::cout << std::endl;

  // Print timing statistics
  if (total_stats.count > 0)
  {
    std::cout << "Timing Statistics (ms) - " << total_stats.count << " images processed" << std::endl;
    std::cout << "=======================================================" << std::endl;
    std::cout << std::fixed << std::setprecision(1);

    // Find longest label for alignment
    size_t max_label_length = 0;
    max_label_length = std::max(max_label_length, std::string("Pyramid:").length());
    max_label_length = std::max(max_label_length, std::string("Integration:").length());
    max_label_length = std::max(max_label_length, std::string("Peak detection:").length());
    for (const auto& pair : feature_stats)
    {
      max_label_length = std::max(max_label_length, std::string("Feature '" + pair.first + "':").length());
    }

    auto print_stats = [max_label_length](const std::string& label, const Stats& stats)
    {
      std::cout << std::left << std::setw(max_label_length) << label << "  min: " << std::setw(6) << std::right
                << stats.min << "  max: " << std::setw(6) << stats.max << "  mean: " << std::setw(7) << stats.mean()
                << std::endl;
    };

    print_stats("Pyramid:", pyramid_stats);
    for (const auto& pair : feature_stats)
    {
      print_stats("Feature '" + pair.first + "':", pair.second);
    }
    print_stats("Integration:", integration_stats);
    print_stats("Peak detection:", peak_stats);
    std::cout << "-------------------------------------------------------" << std::endl;
    print_stats("Total:", total_stats);
  }
}

attention::features::DebugContext::Level parse_debug_level(const std::string& level_str)
{
  std::string lower = level_str;
  std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);

  if (lower == "basic")
    return attention::features::DebugContext::Level::Basic;
  else if (lower == "detailed")
    return attention::features::DebugContext::Level::Detailed;
  else if (lower == "verbose")
    return attention::features::DebugContext::Level::Verbose;
  else
    return attention::features::DebugContext::Level::Basic; // Default
}

void print_usage(const char* program_name, std::ostream& out = std::cerr)
{
  out << "attention - neural-field visual attention pipeline (v2)" << std::endl;
  out << std::endl;
  out << "Usage:" << std::endl;
  out << "  " << program_name << " <image_path> [options]" << std::endl;
  out << "  " << program_name << " --config <config.yaml> [image] [options]" << std::endl;
  out << "  " << program_name << " --batch <directory> [--output dir] [--config yaml]" << std::endl;
  out << "  " << program_name << " --stereo <left> <right> [options]" << std::endl;
  out << "  " << program_name << " --sequence <dir|video> [--output dir] [--config yaml]" << std::endl;
  out << "  " << program_name
      << " --attend <dir|video> [--output dir] [--emit-scanpath path] [--config yaml] [--behavior name] "
         "[--ior-radius px] [--shadow tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C]]... [--shadow-dir dir] "
         "[--motion-prediction] [--appearance-matching] [--processors a,b] "
         "[--process-cadence dwell|frame|full-frame] [--frames N] [--no-save-frames]"
      << std::endl;
  out << "  " << program_name << " --live <camera|video|dir> [--config configs/live.yaml] [--processors a,b]"
      << std::endl;
  out << "  " << program_name << " <any of the above> --print-config" << std::endl;
  out << "  " << program_name << " --version" << std::endl;
  out << "  " << program_name << " --help" << std::endl;
  out << std::endl;
  out << "Examples:" << std::endl;
  out << "  " << program_name << " data/test_images/input.png" << std::endl;
  out << "  " << program_name << " data/test_images/input.png --no-display" << std::endl;
  out << "  " << program_name << " data/test_images/input.png --debug=detailed --debug-print" << std::endl;
  out << "  " << program_name << " --config configs/thesis/thesis.yaml data/test_images/inputc.png --no-display"
      << std::endl;
  out << "  " << program_name << " --batch data/test_images/ --output results/" << std::endl;
  out << "  " << program_name << " --live 0 --config configs/live.yaml" << std::endl;
  out << "  " << program_name << " --live video.mp4 --processors roi-probe,region-descriptor" << std::endl;
  out << std::endl;
  out << "Options:" << std::endl;
  out << "  --no-display         Process without displaying windows (saves to results/)" << std::endl;
  out << "  --config             Load configuration from YAML file. A key that has no effect in the" << std::endl;
  out << "                       mode is refused, so that the file says what runs" << std::endl;
  out << "  --print-config       Print the configuration the run resolves to and stop. It is canonical" << std::endl;
  out << "                       YAML, loads as a profile for the same mode, and its SHA-256 is the" << std::endl;
  out << "                       config hash in the provenance block of every output" << std::endl;
  out << "  --version            Print the git revision and the build as JSON" << std::endl;
  out << "  --batch              Process all images in directory, save features separately" << std::endl;
  out << "  --stereo <l> <r>     Process a stereo pair (adds a disparity/depth channel)" << std::endl;
  out << "  --sequence <path>    Process a directory or video as a temporal stream (onset/motion)" << std::endl;
  out << "  --attend <path>      Run the full attention system (object files + behavior) over a stream." << std::endl;
  out << "                       Its options below (--behavior to --mog2-max-rois) override the keys of" << std::endl;
  out << "                       the same name in the profile's attention_system: section" << std::endl;
  out << "  --behavior <name>    exploration (default), identification, greedy, spatial-ior," << std::endl;
  out << "                       spatial-ior-mc, object-ior, random" << std::endl;
  out << "  --ior-radius <px>, --ior-decay <f>  Inhibition of the IOR behaviors (profile: ior.radius, ior.decay)"
      << std::endl;
  out << "  --emit-scanpath <p>  Write the scanpath JSON (with --attend)" << std::endl;
  out << "  --shadow <spec>      (--attend, repeatable) extra IOR behavior on the same object files: " << std::endl;
  out << "                       tag=behavior[,radius=R][,strength=S][,decay=D][,cap=C]; scanpaths go to --shadow-dir"
      << std::endl;
  out << "  --right <dir>        Right images of a stereo sequence (with --attend on a directory):" << std::endl;
  out << "                       the depth feature then runs on every frame" << std::endl;
  out << "  --emit-trace <dir>   Per-frame trace (attention-trace/v1): feature maps, saliency," << std::endl;
  out << "                       field activity and every object file, for visualization" << std::endl;
  out << "  --live <src>         Live demo: attention + object-file plugins on camera/video/dir (ESC quits)"
      << std::endl;
  out << "  --processors <a,b>   Object-file plugins on attended ROIs (--live and --attend;" << std::endl;
  out << "                       recognition tier: hog-person, haar-face, see also dnn-classify)" << std::endl;
  out << "  --process-cadence <c> When processors fire in --attend: dwell (once per ~3-frame focus" << std::endl;
  out << "                       window, default), frame (every focused frame), full-frame (ungated" << std::endl;
  out << "                       whole-frame baseline for the gated-recognition comparison)" << std::endl;
  out << "  --roi-margin <f>     Expand the focus bbox per side before recognition (default: 0.25)" << std::endl;
  out << "  --controller <c>     Where recognition runs under --attend (H2 controls): attention (default), none"
      << std::endl;
  out << "                       (detector only: needs --process-cadence full-frame), mog2 (background" << std::endl;
  out << "                       subtraction gate), random-window (needs --window-schedule frame,w,h CSV)" << std::endl;
  out << "  --process-stride <k> Full-frame detector on every k-th frame only (temporal-subsampling control)"
      << std::endl;
  out << "  --seed <n>           Seed of --behavior random and of the random-window controller. Not a" << std::endl;
  out << "                       profile key: recorded beside the config hash, not in it" << std::endl;
  out << "  --mog2-max-rois <n>  Largest foreground components kept per frame by --controller mog2 (default 8)"
      << std::endl;
  out << "  --no-save-frames     Skip per-frame objects.png in --attend (faster sweeps)" << std::endl;
  out << "  --process-size <N>   Max side of the downscaled processing frame for --live (default: 480)" << std::endl;
  out << "  --frames <N>         Stop after N frames (--attend, or --live headless with --no-display)" << std::endl;
  out << "  --output <dir>       Specify output directory for batch/sequence mode (default: input_dir/results_batch)"
      << std::endl;
  out << "  --emit-json <path>   Write result JSON + saliency map in the interchange format" << std::endl;
  out << "  --learn-weights <image>:<x,y,w,h> [...]  Learn top-down feature weights from examples of a\n"
      << "                        target (VOCUS rule, M20); --out <file> writes a config fragment,\n"
      << "                        --whole-box uses the rectangle instead of the salient region in it" << std::endl;
  out << "  --emit-features <dir> Write each feature map as a 16-bit PNG on a fixed [0,1] scale (image, --stereo)"
      << std::endl;
  out << "                       (see docs/INTERCHANGE_FORMAT.md; single-image and config modes)" << std::endl;
  out << "  --help, -h           Show this help and exit" << std::endl;
  out << std::endl;
  out << "Debug Options:" << std::endl;
  out << "  --debug[=LEVEL]      Enable debugging (levels: basic, detailed, verbose)" << std::endl;
  out << "                       Default: basic if no level specified" << std::endl;
  out << "  --debug-output <dir> Debug output directory (default: debug_output/)" << std::endl;
  out << "  --debug-print        Print debug info to console" << std::endl;
  out << "  --no-debug-save      Don't save debug images to disk" << std::endl;
}

int main(int raw_argc, char** raw_argv)
{
  // Every output records how the process was called, --print-config included.
  attention::io::set_command_line(raw_argc, raw_argv);

  // --print-config may stand anywhere; the modes below never see it.
  std::vector<char*> arguments;
  for (int i = 0; i < raw_argc; ++i)
  {
    if (i > 0 && std::string(raw_argv[i]) == "--print-config")
    {
      g_print_config = true;
    }
    else
    {
      arguments.push_back(raw_argv[i]);
    }
  }
  const int argc = static_cast<int>(arguments.size());
  char** argv = arguments.data();

  // Check command line arguments
  if (argc < 2)
  {
    print_usage(argv[0]);
    return 1;
  }
  if (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")
  {
    print_usage(argv[0], std::cout);
    return 0;
  }
  if (std::string(argv[1]) == "--version")
  {
    std::cout << attention::io::build_json() << std::endl;
    return 0;
  }

  try
  {
    attention::config::ConfigLoader::Config config;
    std::string emit_json_path;
    std::string emit_features_dir;

    // Parse command line arguments
    if (std::string(argv[1]) == "--batch")
    {
      if (argc < 3)
      {
        std::cerr << "Error: --batch requires a directory path" << std::endl;
        print_usage(argv[0]);
        return 1;
      }

      std::string directory = argv[2];
      std::string output_dir = "";
      config = attention::config::ConfigLoader::create_default();
      for (int i = 3; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc)
        {
          output_dir = argv[++i];
        }
        else if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
        }
        else if (arg != "--no-display") // accepted: this mode never displays
        {
          reject_argument("--batch", arg);
        }
      }
      require_first_stage_profile(config.given, "--batch");
      if (print_config_and_stop(attention::config::pipeline_yaml(config.pipeline)))
      {
        return 0;
      }
      process_batch(directory, config.pipeline, output_dir);
      return 0;
    }
    else if (std::string(argv[1]) == "--sequence")
    {
      // Temporal stream (image directory or video): onset/motion + carried
      // neural-field/IOR state, no per-frame reset.
      if (argc < 3)
      {
        std::cerr << "Error: --sequence requires a directory or video path" << std::endl;
        print_usage(argv[0]);
        return 1;
      }
      std::string seq_path = argv[2];
      std::string output_dir = "";
      config = attention::config::ConfigLoader::create_default();
      for (int i = 3; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc)
        {
          output_dir = argv[++i];
        }
        else if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
        }
        else if (arg != "--no-display") // accepted: this mode never displays
        {
          reject_argument("--sequence", arg);
        }
      }
      require_first_stage_profile(config.given, "--sequence");
      if (print_config_and_stop(attention::config::pipeline_yaml(config.pipeline)))
      {
        return 0;
      }
      process_sequence(seq_path, config.pipeline, output_dir);
      return 0;
    }
    else if (std::string(argv[1]) == "--live")
    {
      // Live demonstrator: <camera-index | video-file | frame-directory>.
      if (argc < 3)
      {
        std::cerr << "Error: --live requires a camera index, video file, or frame directory" << std::endl;
        print_usage(argv[0]);
        return 1;
      }
      std::string source = argv[2];
      std::string output_dir;
      bool display = true;
      int max_frames = 0;
      bool processors_given = false;
      attention::system::LiveDemonstrator::Config live_cfg;
      // Built-in defaults unless --config is given (configs/live.yaml is the
      // tuned live profile: symmetry at one coarse scale).
      config = attention::config::ConfigLoader::create_default();
      for (int i = 3; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
        }
        else if (arg == "--processors" && i + 1 < argc)
        {
          live_cfg.processors = split_csv(argv[++i]);
          processors_given = true;
        }
        else if (arg == "--output" && i + 1 < argc)
        {
          output_dir = argv[++i];
        }
        else if (arg == "--frames" && i + 1 < argc)
        {
          max_frames = std::stoi(argv[++i]);
        }
        else if (arg == "--process-size" && i + 1 < argc)
        {
          live_cfg.process_max_side = std::stoi(argv[++i]);
        }
        else if (arg == "--no-display")
        {
          display = false;
        }
        else
        {
          reject_argument("--live", arg);
        }
      }
      attention::system::AttentionSystem::apply_config_yaml(config.attention_system_yaml, live_cfg.system);
      resolve_first_stage_selection(
          config.pipeline, config.given,
          live_cfg.system.cluster_source == attention::system::AttentionSystem::Config::ClusterSource::Field, "--live");
      // The demonstrator runs the processors itself, on every frame's focus at
      // native resolution. The keys that schedule them under --attend have no
      // reader here, and the system inside the demonstrator must not run the
      // same processors a second time on the downscaled frame.
      const std::string own_loop =
          "schedules the processors under --attend; the live demonstrator runs them on the "
          "focus of every frame.";
      attention::config::require_keys_take_effect(config.given,
                                                  {{"attention_system.controller", own_loop},
                                                   {"attention_system.process_cadence", own_loop},
                                                   {"attention_system.process_stride", own_loop},
                                                   {"attention_system.process_repeat_frames", own_loop},
                                                   {"attention_system.mog2_width", own_loop},
                                                   {"attention_system.mog2_max_rois", own_loop}},
                                                  "--live");
      if (!processors_given && config.given.count("attention_system.processors") > 0)
      {
        live_cfg.processors = live_cfg.system.processors;
      }
      live_cfg.system.processors.clear();
      live_cfg.system.pipeline = config.pipeline;
      {
        // What runs, in the profile's terms: the processors are the demonstrator's.
        attention::system::AttentionSystem::Config shown = live_cfg.system;
        shown.processors = live_cfg.processors;
        if (print_config_and_stop(attention::system::AttentionSystem::config_yaml(shown, false)))
        {
          return 0;
        }
      }
      process_live(source, live_cfg, display, max_frames, output_dir);
      return 0;
    }
    else if (std::string(argv[1]) == "--attend")
    {
      // Full active-vision system: second stage (object files) + behavior
      // (Exploration) over a temporal stream, emitting a scanpath.
      if (argc < 3)
      {
        std::cerr << "Error: --attend requires a directory or video path" << std::endl;
        print_usage(argv[0]);
        return 1;
      }
      std::string seq_path = argv[2];
      AttendOptions opt;
      config = attention::config::ConfigLoader::create_default();
      for (int i = 3; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc)
        {
          opt.output_dir = argv[++i];
        }
        else if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
          opt.user_config = true;
        }
        else if (arg == "--emit-scanpath" && i + 1 < argc)
        {
          opt.emit_scanpath = argv[++i];
        }
        else if (arg == "--behavior" && i + 1 < argc)
        {
          opt.behavior = argv[++i];
        }
        else if (arg == "--ior-radius" && i + 1 < argc)
        {
          opt.ior_radius = std::stof(argv[++i]);
        }
        else if (arg == "--ior-decay" && i + 1 < argc)
        {
          opt.ior_decay = std::stof(argv[++i]);
        }
        else if (arg == "--shadow" && i + 1 < argc)
        {
          opt.shadows.push_back(argv[++i]);
        }
        else if (arg == "--shadow-dir" && i + 1 < argc)
        {
          opt.shadow_dir = argv[++i];
        }
        else if (arg == "--motion-prediction")
        {
          opt.motion_prediction = true;
        }
        else if (arg == "--appearance-matching")
        {
          opt.appearance_matching = true;
        }
        else if (arg == "--processors" && i + 1 < argc)
        {
          opt.processors = split_csv(argv[++i]);
          opt.processors_given = true;
        }
        else if (arg == "--process-cadence" && i + 1 < argc)
        {
          opt.process_cadence = argv[++i];
        }
        else if (arg == "--roi-margin" && i + 1 < argc)
        {
          opt.roi_margin = std::stof(argv[++i]);
        }
        else if (arg == "--controller" && i + 1 < argc)
        {
          opt.controller = argv[++i];
        }
        else if (arg == "--process-stride" && i + 1 < argc)
        {
          opt.process_stride = std::stoi(argv[++i]);
        }
        else if (arg == "--seed" && i + 1 < argc)
        {
          opt.seed = static_cast<unsigned>(std::stoul(argv[++i]));
        }
        else if (arg == "--window-schedule" && i + 1 < argc)
        {
          opt.window_schedule = argv[++i];
        }
        else if (arg == "--mog2-max-rois" && i + 1 < argc)
        {
          opt.mog2_max_rois = std::stoi(argv[++i]);
        }
        else if (arg == "--frames" && i + 1 < argc)
        {
          opt.max_frames = std::stoi(argv[++i]);
        }
        else if (arg == "--no-save-frames")
        {
          opt.save_frames = false;
        }
        else if (arg == "--right" && i + 1 < argc)
        {
          opt.right_dir = argv[++i];
        }
        else if (arg == "--emit-trace" && i + 1 < argc)
        {
          opt.emit_trace = argv[++i];
        }
        else if (arg != "--no-display") // accepted: this mode never displays
        {
          reject_argument("--attend", arg);
        }
      }
      opt.system_yaml = config.attention_system_yaml;
      opt.given = config.given;
      process_attend(seq_path, config.pipeline, opt);
      return 0;
    }
    else if (std::string(argv[1]) == "--learn-weights")
    {
      // M20 / H8: learn one top-down weight per feature channel from examples
      // of a target, by the VOCUS rule (fusion/top_down_weights.h). Each
      // example is an image plus the target's box; the weights are combined
      // over examples by the geometric mean, because they are ratios.
      //
      //   attention --learn-weights img.jpg:x,y,w,h [img2.jpg:...] \
      //             --config p.yaml --out weights.yaml
      if (argc < 3)
      {
        std::cerr << "Usage: attention --learn-weights <image>:<x,y,w,h> [...] [--config <f>] [--out <f>]" << std::endl;
        return 1;
      }
      std::vector<std::string> examples;
      std::string out_path;
      float rel_threshold = 0.5f;
      bool whole_box = false;
      config = attention::config::ConfigLoader::create_default();
      config.display = false;
      for (int i = 2; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
          config.display = false;
        }
        else if (arg == "--out" && i + 1 < argc)
        {
          out_path = argv[++i];
        }
        else if (arg == "--region-threshold" && i + 1 < argc)
        {
          rel_threshold = std::stof(argv[++i]);
        }
        else if (arg == "--whole-box")
        {
          whole_box = true;
        }
        else if (!arg.empty() && arg[0] != '-')
        {
          examples.push_back(arg);
        }
        else
        {
          reject_argument("--learn-weights", arg);
        }
      }
      if (print_config_and_stop(attention::config::pipeline_yaml(config.pipeline)))
      {
        return 0;
      }
      if (examples.empty())
      {
        std::cerr << "No examples given. Each is <image>:<x>,<y>,<w>,<h>." << std::endl;
        return 1;
      }

      std::vector<std::map<std::string, float>> per_example;
      for (const auto& spec : examples)
      {
        const size_t colon = spec.rfind(':');
        if (colon == std::string::npos)
        {
          std::cerr << "Malformed example (need <image>:<x,y,w,h>): " << spec << std::endl;
          return 1;
        }
        const std::string image_path = spec.substr(0, colon);
        int bx = 0;
        int by = 0;
        int bw = 0;
        int bh = 0;
        if (std::sscanf(spec.c_str() + colon + 1, "%d,%d,%d,%d", &bx, &by, &bw, &bh) != 4)
        {
          std::cerr << "Malformed box in: " << spec << std::endl;
          return 1;
        }

        attention::pipeline::AttentionPipeline pipeline(config.pipeline);
        pipeline.load_image(image_path);
        pipeline.process();
        const auto& features = pipeline.get_features();
        const cv::Mat& saliency = pipeline.get_saliency_map().map;
        const cv::Rect box(bx, by, bw, bh);
        cv::Mat mask;
        if (whole_box)
        {
          mask = cv::Mat::zeros(saliency.size(), CV_8U);
          const cv::Rect clipped = box & cv::Rect(0, 0, saliency.cols, saliency.rows);
          if (clipped.width > 0 && clipped.height > 0)
          {
            mask(clipped).setTo(255);
          }
        }
        else
        {
          mask = attention::fusion::salient_region_in_box(saliency, box, rel_threshold);
        }
        if (cv::countNonZero(mask) == 0)
        {
          std::cerr << "  (skipped, box outside the image: " << spec << ")" << std::endl;
          continue;
        }
        per_example.push_back(attention::fusion::learn_top_down_weights(features, mask));
        std::cout << "  " << image_path << ": target region " << cv::countNonZero(mask) << " px" << std::endl;
      }
      if (per_example.empty())
      {
        std::cerr << "No usable examples." << std::endl;
        return 1;
      }

      const auto combined = attention::fusion::combine_top_down_weights(per_example);
      std::ostringstream yaml;
      yaml << "# Learned top-down weights (VOCUS rule; attention --learn-weights)\n";
      yaml << "# w_i = mean(feature i inside target) / mean(outside); " << per_example.size()
           << " example(s), combined by the geometric mean.\n";
      yaml << "priority:\n";
      yaml << "  top_down_factor: 0.5\n";
      yaml << "  top_down_weights:\n";
      for (const auto& entry : combined)
      {
        yaml << "    " << entry.first << ": " << entry.second << "\n";
      }
      if (out_path.empty())
      {
        std::cout << yaml.str();
      }
      else
      {
        std::ofstream fh(out_path);
        fh << yaml.str();
        std::cout << "✓ Saved weights: " << out_path << std::endl;
      }
      return 0;
    }
    else if (std::string(argv[1]) == "--stereo")
    {
      // Single stereo pair: left + right, stereo feature adds a depth channel.
      if (argc < 4)
      {
        std::cerr << "Error: --stereo requires a left and a right image path" << std::endl;
        print_usage(argv[0]);
        return 1;
      }
      std::string left_path = argv[2];
      std::string right_path = argv[3];
      bool have_config = false;
      config = attention::config::ConfigLoader::create_default();
      config.display = false;
      for (int i = 4; i < argc; ++i)
      {
        std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc)
        {
          config = attention::config::ConfigLoader::load(argv[++i]);
          have_config = true;
        }
        else if (arg == "--emit-json" && i + 1 < argc)
        {
          emit_json_path = argv[++i];
        }
        else if (arg == "--emit-features" && i + 1 < argc)
        {
          emit_features_dir = argv[++i];
        }
        else if (arg == "--no-display")
        {
          config.display = false;
        }
        else
        {
          reject_argument("--stereo", arg);
        }
      }
      if (!have_config)
      {
        add_feature_if_absent(config.pipeline, "stereo", 1.5f);
      }
      require_stereo_feature(config.pipeline, "--stereo");
      require_first_stage_profile(config.given, "--stereo");
      if (print_config_and_stop(attention::config::pipeline_yaml(config.pipeline)))
      {
        return 0;
      }

      attention::pipeline::AttentionPipeline pipeline(config.pipeline);
      std::cout << "Loading stereo pair: " << left_path << " | " << right_path << std::endl;
      pipeline.load_stereo(left_path, right_path);
      pipeline.process();
      std::cout << "  Peaks detected: " << pipeline.get_saliency_map().peaks.size() << std::endl;
      if (!emit_json_path.empty())
      {
        attention::io::ResultWriter::write(pipeline, emit_json_path);
        std::cout << "✓ Saved result JSON: " << emit_json_path << std::endl;
      }
      if (!emit_features_dir.empty())
      {
        attention::io::ResultWriter::write_features(pipeline, emit_features_dir);
        std::cout << "✓ Saved feature maps: " << emit_features_dir << std::endl;
      }
      record_run(config.output_dir);
      cv::Mat vis = pipeline.visualize(false);
      const std::string output_path = (fs::path(config.output_dir) / "stereo_output.png").string();
      cv::imwrite(output_path, vis);
      std::cout << "✓ Saved visualization: " << output_path << std::endl;
      return 0;
    }
    else
    {
      // Single image: `attention <image> [options]`, `attention --config <yaml>
      // [image] [options]`, options in any order. The config is loaded FIRST
      // (pre-pass) so the other options apply on top of it wherever they stand;
      // a positional image wins over the config's input.image, and display
      // defaults on only without a config.
      config = attention::config::ConfigLoader::create_default();
      config.display = true; // interactive default for a bare single-image run
      for (int i = 1; i + 1 < argc; ++i)
      {
        if (std::string(argv[i]) == "--config")
        {
          if (!g_print_config)
          {
            std::cout << "Loading configuration from: " << argv[i + 1] << std::endl;
          }
          config = attention::config::ConfigLoader::load(argv[i + 1]);
          break;
        }
      }

      bool have_image = false;
      for (int i = 1; i < argc; ++i)
      {
        std::string arg = argv[i];

        if (arg == "--config" && i + 1 < argc)
        {
          ++i; // path already consumed by the pre-pass above
        }
        else if (arg == "--no-display")
        {
          config.display = false;
        }
        else if (arg == "--debug" || arg.rfind("--debug=", 0) == 0)
        {
          // Parse debug level
          if (arg == "--debug")
          {
            config.pipeline.debug_level = attention::features::DebugContext::Level::Basic;
          }
          else
          {
            std::string level_str = arg.substr(8); // Skip "--debug="
            config.pipeline.debug_level = parse_debug_level(level_str);
          }
        }
        else if (arg == "--debug-output" && i + 1 < argc)
        {
          config.pipeline.debug_output_dir = argv[++i];
        }
        else if (arg == "--debug-print")
        {
          config.pipeline.debug_print_info = true;
        }
        else if (arg == "--no-debug-save")
        {
          config.pipeline.debug_save_images = false;
        }
        else if (arg == "--emit-json" && i + 1 < argc)
        {
          emit_json_path = argv[++i];
        }
        else if (arg == "--emit-features" && i + 1 < argc)
        {
          emit_features_dir = argv[++i];
        }
        else if (arg.rfind("--", 0) != 0 && !have_image)
        {
          config.input_image = arg;
          have_image = true;
        }
        else
        {
          reject_argument("single image", arg);
        }
      }

      require_first_stage_profile(config.given, "a single image");
      if (print_config_and_stop(attention::config::pipeline_yaml(config.pipeline)))
      {
        return 0; // the configuration does not depend on the image, so none is needed
      }
      if (config.input_image.empty())
      {
        std::cerr << "Error: no input image given, on the command line or as input.image in a config" << std::endl;
        return 1;
      }
    }

    // Create attention pipeline with configuration
    attention::pipeline::AttentionPipeline pipeline(config.pipeline);

    // Load image
    std::cout << "Loading image: " << config.input_image << std::endl;
    pipeline.load_image(config.input_image);

    const auto& frame = pipeline.get_frame();
    std::cout << "  Size: " << frame.width() << "x" << frame.height() << std::endl;
    std::cout << "  Channels: " << frame.channels() << std::endl;

    // Process through attention pipeline
    std::cout << "\nProcessing..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();

    pipeline.process();

    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);

    std::cout << "  Features extracted: " << pipeline.get_features().size() << std::endl;
    std::cout << "  Peaks detected: " << pipeline.get_saliency_map().peaks.size() << std::endl;
    std::cout << "  Processing time: " << duration.count() << " ms" << std::endl;
    std::cout << "✓ Processing complete!" << std::endl;

    if (!emit_json_path.empty())
    {
      attention::io::ResultWriter::write(pipeline, emit_json_path);
      std::cout << "✓ Saved result JSON: " << emit_json_path << std::endl;
    }
    if (!emit_features_dir.empty())
    {
      attention::io::ResultWriter::write_features(pipeline, emit_features_dir);
      std::cout << "✓ Saved feature maps: " << emit_features_dir << std::endl;
    }

    // Visualize results
    std::cout << "\nGenerating visualization..." << std::endl;
    cv::Mat visualization = pipeline.visualize(config.save_features);

    // Generate scan path visualization
    cv::Mat scan_path = attention::visualization::visualize_scan_path(pipeline.get_saliency_map(), frame.image);

    if (config.display)
    {
      // Show in window
      const std::string window_name = "Attention Framework - Pipeline Results";
      cv::namedWindow(window_name, cv::WINDOW_AUTOSIZE);
      cv::imshow(window_name, visualization);

      // Show scan path in separate window
      const std::string scan_path_window = "Scan Path";
      cv::namedWindow(scan_path_window, cv::WINDOW_AUTOSIZE);
      cv::imshow(scan_path_window, scan_path);

      std::cout << "✓ Visualization displayed" << std::endl;
      std::cout << "\nPress any key in the window to exit..." << std::endl;
      cv::waitKey(0);
      cv::destroyAllWindows();
    }
    else
    {
      // Save to file
      record_run(config.output_dir);
      std::string output_path = (fs::path(config.output_dir) / "pipeline_output.png").string();
      cv::imwrite(output_path, visualization);
      std::cout << "✓ Saved visualization: " << output_path << std::endl;

      // Save scan path
      std::string scan_path_output = (fs::path(config.output_dir) / "scan_path.png").string();
      cv::imwrite(scan_path_output, scan_path);
      std::cout << "✓ Saved scan path: " << scan_path_output << std::endl;
    }

    return 0;
  }
  catch (const std::exception& e)
  {
    std::cerr << "\nError: " << e.what() << std::endl;
    return 1;
  }
}
