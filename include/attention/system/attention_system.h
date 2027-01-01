#pragma once

#include "attention/fusion/priority_map.h"
#include "attention/pipeline/attention_pipeline.h"
#include "attention/pipeline/frame_source.h"
#include "attention/system/behavior.h"
#include "attention/system/object_file.h"
#include "attention/system/processor.h"
#include <functional>
#include <map>
#include <memory>
#include <opencv2/video/background_segm.hpp>
#include <random>
#include <string>
#include <vector>

namespace attention
{
namespace system
{

/**
 * One focus of attention over the stream: the object file selected on a frame,
 * with its location and extent (the "focus" is the object's segment, not just
 * a point — thesis §7.3.2).
 */
struct Focus
{
  int frame = 0;
  int label = 0;      // object-file label
  cv::Point location; // centroid in image coordinates
  cv::Rect bbox;
  float saliency = 0.0f;
};

/**
 * AttentionSystem: the top-level active-vision attention system — the second
 * selection stage and behavior layer on top of the feature/fusion pipeline.
 * (In the original dissertation code this class was called ESAB2, after the
 * DFG project "Entwicklung von Systembausteinen der Aktiven Bildanalyse II";
 * the name carried no meaning outside that project.)
 *
 * Per stream frame it:
 *   1. runs the AttentionPipeline (features → fusion → saliency);
 *   2. segments the fused saliency into candidate object clusters (an
 *      approximation of the neural field's activation clusters at this bar);
 *   3. corresponds them to persistent ObjectFiles (create / update / retire);
 *   4. runs the Behavior to pick the focus object file (symbolic, object-based
 *      inhibition of return via the last-selected ordering);
 *   5. appends the focus to the scanpath.
 *
 * Action modes (thesis ch. 8): Feature computes saliency only; Scanpath runs
 * the full second stage and behavior. move_sensor (overt gaze shift with field
 * displacement) needs a controllable image source and is deferred.
 */
class AttentionSystem
{
 public:
  enum class ActionMode
  {
    Feature, // compute saliency only (no object files / behavior)
    Scanpath // full second stage + behavior over the stream
  };

  /**
   * When recognition processors fire during a stream (M13, H2). The default is
   * the thesis's story — one attentive computation per ~dwell-length window of
   * focus: fire when the focus settles on an object, and again every
   * process_repeat_frames while it stays held. EveryFrame re-processes the
   * focus each frame (more label votes, more compute). FullFrame is the H2
   * *baseline* arm: processors run over the entire frame every frame, ungated
   * (same code path, so the comparison is honest).
   */
  enum class ProcessorCadence
  {
    PerDwell,
    EveryFrame,
    FullFrame
  };

  // Per-processor compute accounting over a run (for H2's accuracy-vs-compute
  // curves): how often it fired, how many pixels it saw, how long it took.
  struct ProcessorStats
  {
    long long calls = 0;
    long long pixels = 0;
    double ms = 0.0;
  };

  // Wall time of the last frame's second stage, nanoseconds (monotonic clock).
  // Covers what PipelineTiming does not: everything after the saliency map.
  struct StageTimingNs
  {
    long long camera_ns = 0;     // camera-motion compensation (0 when off)
    long long clusters_ns = 0;   // priority map + segmentation / field clusters (+ proto-objects)
    long long update_ns = 0;     // object-file correspondence and value decay
    long long behavior_ns = 0;   // focus selection + history bookkeeping
    long long processors_ns = 0; // recognition processors on the focus
    long long total_ns = 0;
  };

  /**
   * What decides where recognition runs (H2 controls). Attention is the
   * system: saliency pipeline + object files + behavior. The others are
   * baselines that must NOT pay for (or use) the attention pipeline, so their
   * controller cost is what a deployment of that baseline would pay:
   *   None         detector only: the whole frame every process_stride-th frame
   *                (needs ProcessorCadence::FullFrame); controller cost zero.
   *   Mog2         cv::BackgroundSubtractorMOG2 + open/close + connected
   *                components -> ROIs (the standard fixed-camera gate).
   *   RandomWindow replays a schedule of (frame, w, h) windows at uniformly
   *                random positions — the chance floor at matched pixels.
   */
  enum class Controller
  {
    Attention,
    None,
    Mog2,
    RandomWindow
  };

  struct ScheduledWindow
  {
    int frame = 0;
    int width = 0;
    int height = 0;
  };

  // What the arm cost, split so arms compare on total ms: detector = the
  // processors (recognition); controller = everything else the arm needs to
  // decide where to run them (stage 1 + stage 2 for Attention, MOG2 for Mog2,
  // nothing for None). Frame decode and per-frame callbacks are excluded.
  struct RunCost
  {
    long long frames = 0;
    long long frame_pixels = 0;    // sum of frame areas: the full-frame-every-frame budget
    long long detector_pixels = 0; // pixels the processors actually scanned
    long long detector_calls = 0;
    double detector_ms = 0.0;
    double controller_ms = 0.0;
    double total_ms() const { return detector_ms + controller_ms; }
  };

  struct Config
  {
    Controller controller = Controller::Attention;
    // Controller::None / FullFrame cadence: run the detector on frames whose
    // index is a multiple of this (1 = every frame, ceil(N/k) runs in total).
    int process_stride = 1;
    // Seed of the "random" behavior and of Controller::RandomWindow; the
    // generators restart from it on every run.
    unsigned random_seed = 0;
    std::vector<ScheduledWindow> window_schedule; // Controller::RandomWindow
    int mog2_width = 320;                         // MOG2 works at this width (never upscaled)
    int mog2_max_rois = 8;                        // largest components kept per frame
    pipeline::PipelineConfig pipeline;
    ObjectFileStore::Config object_store;
    std::string behavior = "exploration";
    IorBehavior::Params ior_params;               // params for the IOR-ablation behaviors (M12)
    Identification::Params identification_params; // params for "identification" (M13)
    ActionMode action_mode = ActionMode::Scanpath;

    // Where the candidate clusters come from.
    //   Saliency (default): threshold and label the fused saliency map — this
    //     system's approximation since M6.
    //   Field: the thesis's first selection stage (ch. 6, §7.2.2) — a neural
    //     field relaxed on the saliency map, carried from frame to frame; its
    //     activity clusters are what object files are created for, so noise
    //     suppression, hysteresis and tracking happen before correspondence.
    //     Takes the field's parameters from pipeline.selection_params (the
    //     pipeline's own selection may stay "nms", so that no second field
    //     runs), its defaults otherwise. The segment_* and proto_* keys below
    //     do not apply.
    //   External: an oracle / offline object source (H9, first slice of M21): one
    //     cluster per object id of a label image read per frame from
    //     external_masks (see external_clusters()). Saliency becomes a score on
    //     the proposals; the segment_* and proto_* keys do not apply.
    enum class ClusterSource
    {
      Saliency,
      Field,
      External
    };
    ClusterSource cluster_source = ClusterSource::Saliency;
    // External source: directory of 8-bit single-channel label images named
    // <frame stem>.png (pixel = object id, 0 = background); a frame without a
    // file has no objects. A directory that does not exist is an error.
    std::string external_masks;
    // External source: the ids are the object files' labels (a perfect tracker)
    // instead of going through the tracker's correspondence.
    bool external_identity = false;
    int external_min_pixels = 50; // an id with fewer pixels in a frame is not an object there

    // Camera-motion compensation (thesis §7.2.2: "the coordinate systems are
    // adjusted by the camera movement"). The global shift between consecutive
    // frames is estimated by phase correlation of the grey images, and every
    // image coordinate the second stage keeps — object files, the field's
    // activity, a behavior's location tags, the location history — is moved by
    // it before the frame is processed. Off (default): a moving camera moves
    // the scene under the stored coordinates, which handicaps every arm that
    // remembers positions.
    bool camera_compensation = false;
    float camera_max_shift = 0.25f; // shifts above this fraction of the frame are a cut: ignored

    // Saliency segmentation into candidate clusters:
    float segment_fraction = 0.35f; // threshold as a fraction of the map's max
    float segment_min = 0.1f;       // absolute threshold floor
    int min_cluster_size = 20;      // ignore clusters smaller than this (px)
    // Opt-in (M19): bridge an object's fragments before labelling — a moving
    // uniform disk, salient only at its leading and trailing edges, falls apart
    // into two crescents that would each get an object file — and drop regions
    // too large to be an object (diffuse background saliency). 0 = off (thesis).
    int segment_close = 0;             // morphological closing radius (px)
    float max_cluster_fraction = 0.0f; // max cluster area, as a fraction of the map
    // Opt-in (M19) proto-objects: turn each salient cluster into the object(s)
    // under it. Seed at the cluster pixel whose colour differs most from the
    // frame's median colour (a figure-ground estimate); a cluster where nothing
    // differs is background — a motion ghost, a symmetry response between
    // objects — and is dropped. Otherwise grow the object from the seed by
    // colour (flood fill in a window around the cluster; a fill that floods
    // the window is background too), re-seed on what's left so a cluster
    // spanning touching objects yields each, and merge results that grew into
    // the same object. A salient but untextured-growth region keeps its
    // cluster. Needs the frame at saliency resolution.
    bool proto_objects = false;
    float proto_min_contrast = 40.0f; // colour L2 (0-255) from the frame median: below = background
    float proto_tolerance = 30.0f;    // flood-fill tolerance per channel (0-255), relative to the seed
    float proto_window = 1.0f;        // growth window: cluster bbox expanded by this × its size per side

    // Recognition processors on attended ROIs (M13). Empty = none. ROIs are
    // taken from the pipeline frame (native resolution in --attend, which does
    // not downscale), expanded by roi_margin for detector context.
    std::vector<std::string> processors;
    ProcessorCadence processor_cadence = ProcessorCadence::PerDwell;
    float roi_margin = 0.25f; // bbox expansion per side, as a fraction of size
    // PerDwell: a focus held continuously on one object re-fires every this
    // many frames (each ~dwell-sized window is one attentive computation).
    // Without this, a behavior that keeps re-selecting the same object — e.g.
    // identification waiting for enough votes to settle — would inspect it
    // exactly once and deadlock unlabeled.
    int process_repeat_frames = 3;
  };

  /**
   * Apply a config file's `attention_system:` section (raw YAML, as kept by
   * ConfigLoader) to `config`. Keys:
   *  - what selects and what is run on the selection: behavior, ior: { radius,
   *    strength, decay, object_cap }, identification: { confidence, min_votes,
   *    max_inspections, dwell_frames }, controller (attention | none | mog2 |
   *    random-window), processors: [names], process_cadence (dwell | frame |
   *    full-frame), process_stride, process_repeat_frames, roi_margin,
   *    mog2_width, mog2_max_rois;
   *  - where the objects come from: cluster_source (saliency | field |
   *    external), external_masks (required for external), external_identity,
   *    external_min_pixels, camera_compensation, camera_max_shift,
   *    segment_fraction, segment_min, min_cluster_size, segment_close,
   *    max_cluster_fraction, proto_objects, proto_min_contrast,
   *    proto_tolerance, proto_window;
   *  - object_files: { correspondence (position | thesis), feature_tolerance,
   *    feature_gate, merge_resolve_frames, features_by_name,
   *    correspondence_radius, max_inactive_age, motion_prediction,
   *    appearance_matching, appearance_weight, persistent_identity,
   *    reid_colour_gate, reid_colour_veto, gate_growth }.
   * Absent keys keep their defaults; an unknown key or an unknown name throws
   * std::runtime_error (a typo must not pass silently).
   *
   * The seed and the window schedule are not keys: they say which repetition
   * of a configuration a run is and what it is fed, not what the configuration
   * is, and are given on the command line.
   */
  static void apply_config_yaml(const std::string& yaml, Config& config);

  /**
   * The resolved configuration of a run as canonical YAML text: the first
   * stage's sections (config::pipeline_yaml for Reader::SecondStage, so
   * without `peaks`, which nothing here reads) followed by `attention_system`
   * with every key apply_config_yaml() reads, defaults included. Loading the
   * text as a profile gives a configuration that prints to the same text.
   * Its SHA-256 is the config hash in the provenance block of the outputs.
   *
   * random_seed and window_schedule are left out, see apply_config_yaml().
   *
   * @param with_scheduling false leaves out the keys that say where and when
   *        processors run (controller, process_cadence, process_stride,
   *        process_repeat_frames, mog2_width, mog2_max_rois). For the live
   *        demonstrator, which runs its processors on every frame's focus and
   *        reads none of them.
   */
  static std::string config_yaml(const Config& config, bool with_scheduling = true);

  // The names of the enum values, as profiles and the command line spell them.
  static Controller parse_controller(const std::string& name); ///< @throws on an unknown name
  static const char* controller_name(Controller controller);
  static ProcessorCadence parse_cadence(const std::string& name); ///< @throws on an unknown name
  static const char* cadence_name(ProcessorCadence cadence);

  using FocusCallback = std::function<void(AttentionSystem&)>;

  AttentionSystem() : AttentionSystem(Config{}) {}
  explicit AttentionSystem(const Config& config);

  /**
   * Process a stream. Resets object files, behavior, and scanpath, then runs
   * the pipeline frame by frame, performing the second stage after each and
   * invoking on_frame (if given).
   */
  void process_stream(pipeline::FrameSource& source, const FocusCallback& on_frame = {});

  /**
   * Reset all per-run state (pipeline RunState, object files, behavior,
   * scanpath). Call once before driving a stream frame by frame via
   * process_frame() (the live demonstrator does this).
   */
  void reset();

  /**
   * Process a single frame: run the pipeline (stage 1) and the second stage,
   * carrying state from the previous frame. Use with reset() for manual
   * per-frame control (e.g. a live loop that also displays each frame);
   * process_stream() is the convenience form.
   */
  void process_frame(const cv::Mat& image, const std::string& source_name = "");

  /**
   * Record a processor result: count the inspection and label vote on the
   * annotated object file, log the annotation, and accumulate compute stats.
   * Called internally after each gated processor firing; also the entry point
   * for external processor runs (the live demonstrator's native-ROI loop).
   */
  void record_annotation(const Annotation& annotation);

  const std::vector<Focus>& scanpath() const { return scanpath_; }

  /**
   * Shadow behaviors (robustness experiments, docs/H1_ROBUSTNESS.md): extra
   * behaviors that select a focus on the same object files, every frame, each
   * keeping its own scanpath. They are passive observers — the primary
   * behavior alone drives processors, history and value channels — so one
   * pass of the (expensive) first stage scores many inhibition settings on
   * identical object files. Valid only for behaviors that read the store and
   * do not depend on `last_selected_frame` (the IOR family, not Exploration).
   */
  void add_shadow_behavior(const std::string& tag, const std::string& behavior, const IorBehavior::Params& ior_params);
  struct ShadowRun
  {
    std::string tag;
    std::unique_ptr<Behavior> behavior;
    std::vector<Focus> scanpath;
    IorBehavior::Params ior_params; // what `behavior` was built with; its output reports them
  };
  const std::vector<ShadowRun>& shadow_runs() const { return shadows_; }
  const std::vector<ObjectFile>& active_files() const { return object_store_.active_files(); }
  const ObjectFileStore& object_store() const { return object_store_; }
  const pipeline::AttentionPipeline& pipeline() const { return pipeline_; }

  // All processor annotations of the run, in firing order (frame-stamped).
  const std::vector<Annotation>& annotations() const { return annotations_; }
  // Per-processor compute totals for the run (keyed by processor name).
  const std::map<std::string, ProcessorStats>& processor_stats() const { return processor_stats_; }

  // The focus chosen on the most recent frame (nullptr if none / Feature mode).
  const Focus* current_focus() const { return has_focus_ ? &current_focus_ : nullptr; }

  int frame_index() const { return frame_index_; }
  // The camera shift applied on the most recent frame (zero when compensation is off).
  const cv::Point2f& last_camera_shift() const { return last_camera_shift_; }
  // The second stage's own neural-field activity (empty unless
  // Config::cluster_source is Field); the pipeline's field, if any, is in
  // RunState::field_activity.
  const cv::Mat& field_activity() const { return field_activity_; }
  const Config& config() const { return config_; }
  // Per-stage time of the most recent second stage (zero in Feature mode).
  const StageTimingNs& second_stage_timing() const { return stage2_timing_; }
  // What the run cost so far, split into detector and controller (H2 controls).
  const RunCost& cost() const { return cost_; }

  // Segment a fused saliency (priority) map into candidate object clusters —
  // what the second stage does every frame, against the current pipeline
  // frame; the two-argument form takes the frame explicitly (public for tests).
  std::vector<Cluster> segment(const cv::Mat& saliency) const;
  std::vector<Cluster> segment(const cv::Mat& saliency, const cv::Mat& image) const;

  // Config::ClusterSource::External: one cluster per object id of the label
  // image `<external_masks>/<frame_stem>.png` (none if the file is absent), on
  // the saliency map's grid. Mean saliency, feature means and colour are taken
  // under each id's mask, as for a saliency segment; Cluster::identity is the id.
  std::vector<Cluster> external_clusters(const cv::Mat& saliency, const std::string& frame_stem);

  // Config::ClusterSource::Field: relax the field on this frame's map and
  // return its activity clusters (stateful: the field's activity persists).
  std::vector<Cluster> field_clusters(const cv::Mat& saliency);

 private:
  // Mean of every pipeline feature map over a region (Cluster::features).
  std::vector<float> feature_means(const cv::Mat& region) const;
  // The same for a mask given only inside `box` of a `map_size` frame.
  std::vector<float> feature_means(const cv::Mat& region_in_box, const cv::Rect& box, const cv::Size& map_size) const;
  // The instance names of this frame's feature maps, in the order of
  // feature_means (Cluster::feature_names).
  std::vector<std::string> feature_names() const;

  // The proto-object(s) under one salient cluster (see Config::proto_objects);
  // empty = background.
  std::vector<Cluster> proto_objects(const cv::Mat& region, const cv::Mat& image, const Cluster& cluster,
                                     const cv::Vec3f& ground) const;

  StageTimingNs stage2_timing_;

  // Run the second stage for the current pipeline frame.
  void process_second_stage();
  // Config::camera_compensation: estimate this frame's global shift and move
  // every stored image coordinate by it.
  void compensate_camera();

  // Run the configured processors for this frame, honoring the cadence:
  // gated on the focus ROI, or over the whole frame (FullFrame baseline).
  void run_processors();
  // One processor firing on `box` of `image` (the whole-frame object file when
  // focus is null): runs, stamps the ROI, records.
  void fire_processors(const ObjectFile& object, const cv::Mat& image, const cv::Rect& box);
  // Controller != Attention: the detector-only loop (no saliency pipeline).
  void process_stream_baseline(pipeline::FrameSource& source, const FocusCallback& on_frame);
  std::vector<cv::Rect> mog2_rois(const cv::Mat& image);
  std::vector<cv::Rect> window_rois(const cv::Mat& image);

  // Reset the second-stage state only (object files, behavior, scanpath).
  void reset_stage2();

  Config config_;
  pipeline::AttentionPipeline pipeline_;
  ObjectFileStore object_store_;
  std::unique_ptr<Behavior> behavior_;
  std::vector<std::unique_ptr<Processor>> processors_;
  fusion::HistoryChannels history_; // M17 selection-history / value channels
  cv::Mat previous_gray_;           // camera compensation
  cv::Point2f last_camera_shift_ = cv::Point2f(0, 0);
  std::unique_ptr<selection::SelectionStrategy> field_; // ClusterSource::Field only
  cv::Mat field_activity_;                              //   its state across frames

  std::vector<Focus> scanpath_;
  std::vector<ShadowRun> shadows_;
  Focus current_focus_;
  bool has_focus_ = false;
  int frame_index_ = 0;

  RunCost cost_;
  cv::Ptr<cv::BackgroundSubtractorMOG2> mog2_;
  std::mt19937 window_rng_;
  std::vector<Annotation> annotations_;
  std::map<std::string, ProcessorStats> processor_stats_;
  int last_processed_label_ = -1;  // PerDwell: the focus label last processed
  int frames_since_processed_ = 0; // PerDwell: frames the focus has been held since
};

} // namespace system
} // namespace attention
