#pragma once

#include <array>
#include <deque>
#include <map>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace attention
{
namespace system
{

/**
 * A candidate object region for one frame — the input to the object-file
 * store. In the thesis these are the neural-field activation clusters; here
 * they are the segmented regions of the (field-processed) saliency map.
 */
struct Cluster
{
  cv::Point centroid;
  cv::Rect bbox;
  int size = 0; // pixel count
  float mean_saliency = 0.0f;
  cv::Vec3f appearance = cv::Vec3f(0, 0, 0); // mean colour (BGR, 0-255) over the region
  // Mean of each feature map over the region, in the pipeline's feature order
  // (thesis §7.2.2: "extracted from the feature maps over the known area of
  // the activity cluster"). Empty when there are no feature maps.
  std::vector<float> features;
  // The instance name of each entry of `features` (same length and order), or
  // empty when the source of the clusters has no names. The list of applicable
  // features is not the same on every frame of a stream: onset has no map on
  // frame 0, a stereo feature none without a right image.
  std::vector<std::string> feature_names;
  cv::Point2f centroid_exact = cv::Point2f(-1.0f, -1.0f); // sub-pixel centroid where the source has one
  // Ground-truth identity from an external object source (> 0); 0 = none. Only read when
  // ObjectFileStore::Config::identity_from_clusters is set.
  int identity = 0;
};

/**
 * LabelMemory: accumulated semantic labels on one object file (M13). Each
 * recognition-processor firing on the object casts a confidence-weighted vote;
 * the majority label with its mean confidence is the object's stable semantic
 * identity ("person #3"). Processor-agnostic: HOG, Haar, DNN, or a future VLM
 * labeler all feed the same votes.
 */
struct LabelMemory
{
  struct Vote
  {
    int count = 0;
    float confidence_sum = 0.0f;
  };

  std::map<std::string, Vote> votes; // class label -> accumulated votes
  int inspections = 0;               // processor firings, including empty-handed ones

  void add_inspection() { ++inspections; }
  void add_vote(const std::string& label, float confidence);
  // Fold another file's evidence into this one (vote counts, confidence sums
  // and inspections add up): identity merges must not drop what was learned.
  void merge(const LabelMemory& other);

  // The majority label (most votes; confidence sum breaks ties), or "" if no
  // votes yet.
  std::string best_label() const;
  // Mean confidence of the majority label's votes (0 if unlabeled).
  float best_confidence() const;
  // Votes cast for the majority label.
  int best_count() const;
};

/// What the object-file store did to a file's identity on a frame. Each kind
/// is a reason to doubt what was learned about the file before; how much is
/// LabelBelief::Params::event_relaxation.
enum class TrackingEvent
{
  Merge,            // two files became one cluster: a new file, or a predecessor continued after the merge
  Revival,          // an inactive file was taken up again by position or features
  Reidentification, // persistent identity: an inactive file was taken up again by appearance
  DuplicateFold,    // persistent identity: a look-alike file was folded into this one
  SizeJump,         // the file stayed on a cluster whose area jumped: clusters united or split
  PositionJump      // the file stayed on a cluster far from its last box
};
constexpr int kTrackingEventKinds = 6; // the number of TrackingEvent values

/**
 * LabelBelief: what an object file believes its object to be, as a probability.
 * The alternative to reading LabelMemory's vote counts (opt-in,
 * attention_system.belief.model: posterior).
 *
 * The states are the labels recognition has returned for this file, the labels
 * of the vocabulary it has not returned (kept as one pool: nothing tells them
 * apart, so they share their mass equally), and "no object here". A result
 * updates the belief by Bayes' rule with the likelihood of
 * eval/recognition_scheduler.py (docs/RECOGNITION_SCHEDULER_PILOT.md), so that
 * the pilot's measurements and this code describe one model:
 *
 *   result "label j, confidence c", with q = reliability * c
 *     object is j          (1 - miss_rate) * q
 *     object is another    (1 - miss_rate) * (1 - q) / (n - 1)
 *     no object            miss_rate / n
 *   result "nothing found"
 *     any object           miss_rate
 *     no object            1 - miss_rate
 *
 * A result with a low confidence is therefore evidence against its own label,
 * and an inspection that finds nothing is evidence for "no object": the two
 * things a vote count cannot express. Between results the belief relaxes
 * toward the prior at `hazard` per frame, because the file may no longer be on
 * the object it was on; a tracking event relaxes it at once, by the
 * probability that an event of its kind moved the file to another object.
 *
 * Where it differs from the pilot: the pilot knows the identities of a scene
 * in advance. Here the number of labels is the `vocabulary` parameter, and a
 * label beyond it enlarges the vocabulary by one (its prior mass is taken from
 * the other states in proportion).
 *
 * Invariant (after any call that takes Params): the probabilities are >= 0 and
 * sum to 1; `vocabulary` >= the number of labels seen.
 *
 * Precondition on Params, checked where a profile is read
 * (AttentionSystem::apply_config_yaml): the prior claims nothing, that is
 * (1 - null_prior) / vocabulary < claim and null_prior < claim. Otherwise
 * forgetting, which leads back to the prior, could never give a claim up.
 */
struct LabelBelief
{
  struct Params
  {
    bool enabled = false;     // model: posterior. Off: the store keeps no belief
    int vocabulary = 8;       // n: how many labels the recognisers can return
    double null_prior = 0.1;  // prior mass on "this file is on no object"
    double miss_rate = 0.1;   // P(nothing found | an object), and the mass of a label found on no object
    double hazard = 0.02;     // relaxation toward the prior, per frame
    double claim = 0.7;       // probability a state needs to be claimed
    double reliability = 1.0; // a result of confidence c is right with probability reliability * c
    // Relaxation at a tracking event, by kind, in the order of TrackingEvent:
    // the probability that such an event moved the file to another object
    // (1 forgets, 0 ignores the kind). The belief after the event is then the
    // mixture Bayes asks for: still the old object, or a new one at the prior.
    // Defaults: the share of events of each kind that were a change of object
    // on the development scenes of the scheduler pilot (docs/IDENTITY_CORE.md),
    // rounded. Merge is reported by Rule::Thesis only and was not measured.
    std::array<double, kTrackingEventKinds> event_relaxation = {{1.0, 0.8, 0.15, 0.2, 0.5, 0.9}};
    // A file that continues on a cluster whose box is not a continuation of
    // its last one is reported as an event (the pilot's rule for a reset).
    // Either value at 0 turns that check off.
    double size_jump = 2.0;     // the area changed by more than this factor, either way
    double position_jump = 1.5; // the centre moved by more than this many longer sides of the last box

    double relaxation(TrackingEvent kind) const { return event_relaxation[static_cast<size_t>(kind)]; }
  };

  std::map<std::string, double> labels; // P(the object is <label>), for the labels returned so far
  double unseen = 0.0;                  // total mass on the vocabulary's other labels
  double none = 0.0;                    // P(no object here)
  int vocabulary = 0;                   // n in use; 0 = no call yet, the belief is the prior
  int frame = -1;                       // the frame the belief is relaxed up to; -1 = not started
  int observations = 0;                 // results taken in since the belief last stood at the prior

  /// A recognition result. An empty `label` is "nothing found".
  void observe(const Params& params, const std::string& label, double confidence);
  /// Relax toward the prior by the frames that passed since the last call
  /// (exactly `frame - this->frame` steps of p <- (1 - hazard) p + hazard prior).
  void advance(const Params& params, int frame);
  /// One relaxation by `amount` in [0, 1]: what a tracking event does.
  void relax(const Params& params, double amount);
  /// The label whose probability is at least params.claim, or "".
  std::string claimed(const Params& params) const;
  /// P(the object is `label`); for a label never returned, its share of the pool.
  double probability(const Params& params, const std::string& label) const;
  /// P(no object here), also before the first call.
  double probability_none(const Params& params) const;
  /// Nothing more to learn for now: a label is claimed, or "no object" is.
  bool settled(const Params& params) const;

 private:
  void start(const Params& params);
  void to_prior(const Params& params);
};

/**
 * ObjectFile: the symbolic record of one attended object, persisting across
 * frames (thesis §7.2, Fig. 7.1). It binds object-based and spatial
 * information so the second selection stage can operate on symbols alone.
 *
 * A file is created with a unique `label`, tracks its current position/extent
 * and a leaky-integrated saliency, remembers when it was created / last seen /
 * last focally selected, and keeps a short position trajectory. Files with no
 * corresponding cluster this frame become inactive (kept for re-correspondence
 * and review) and are aged out after a while.
 */
struct ObjectFile
{
  int label = 0;
  cv::Point centroid;
  cv::Rect bbox;
  int size = 0;
  float saliency = 0.0f;     // current-frame mean saliency
  float avg_saliency = 0.0f; // leaky-integrated (older frames weigh less)

  int created_frame = 0;
  int last_seen_frame = 0;
  int last_selected_frame = -1; // -1 == never focally selected

  bool active = true;
  int selection_count = 0; // how many frames it has been the focus (dwell)

  std::deque<cv::Point> trajectory;          // recent centroids (most recent last)
  std::deque<int> trajectory_frames;         // frame of each trajectory point; same length as trajectory
  cv::Vec3f appearance = cv::Vec3f(0, 0, 0); // leaky-integrated mean colour (BGR)
  // Thesis §7.2.2 / Abb. 7.1: current feature means, and their leaky-integrated
  // history (what correspondence compares against).
  // Invariant: features, avg_features and (unless it is empty) feature_names
  // have the same length and order.
  std::vector<float> features;
  std::vector<float> avg_features;
  std::vector<std::string> feature_names; // as in Cluster: those of the cluster that last updated the file
  cv::Point2f centroid_exact = cv::Point2f(-1.0f, -1.0f); // as in Cluster
  // Thesis §7.2.3: a file created for two merged activity clusters points at
  // both predecessors until their features decide which of them it is.
  std::vector<int> merged_from;
  LabelMemory labels; // accumulated semantic identity (M13)
  // The same evidence as a probability; only kept when the store's
  // Config::belief is enabled, otherwise it stays at its initial value.
  LabelBelief belief;
  // Counts the tracking events of this file (see ObjectFileStore::Event): it
  // changes whenever the file may have moved to another object. A recognition
  // request carries the version it was made for, and a result that comes back
  // for an older version is about what the file used to be.
  int version = 0;
  int last_event_frame = -1; // frame of the latest tracking event; -1 = none
  float value = 0.0f;        // selection-history / reward value (M17); decays

  bool ever_selected() const { return last_selected_frame >= 0; }

  /// Mean velocity (px per frame) over the last `steps` trajectory steps, or as
  /// many as there are; zero without history. Divides by the frames that passed,
  /// not by the steps: a file revived after an occlusion has a step that spans
  /// the whole gap.
  cv::Point2d velocity(int steps = 1) const;
};

/**
 * ObjectFileStore: maintains the set of object files across the frames of a
 * stream (thesis §7.2.3–7.2.4). Each frame it corresponds the incoming
 * clusters to existing files (by centroid proximity, via a greedy
 * nearest-first assignment), creates new files for clusters
 * with no match, moves unmatched files to an inactive stack (from which a
 * later cluster can revive them), and ages out long-inactive files.
 */
class ObjectFileStore
{
 public:
  /// How clusters are corresponded to files.
  enum class Rule
  {
    // Position only, greedy nearest-first, radius-gated revival — what this
    // store did before 2026-09 and still does by default; the opt-ins below
    // (motion prediction, appearance, persistent identity) build on it.
    Position,
    // Thesis §7.2.3 for a single field of local inhibition, as written:
    //   1. a cluster and a file within the radius of each other, and of nobody
    //      else, correspond;
    //   2. of the rest, a cluster gets the file that is nearest *and* most
    //      similar in its feature means (within 2x the radius);
    //   3. a cluster that swallowed two files gets a new file pointing at both,
    //      resolved by feature comparison after merge_resolve_frames;
    //   4. before a new file is created the inactive files are searched,
    //      "primarily by the feature properties";
    //   5. inactive files are dropped after max_inactive_age.
    // Reconstructed where the text is silent: the tolerance within which two
    // feature distances count as equal, and the gate for (4). With no feature
    // means at all (a bare saliency map) the feature criteria are vacuous and
    // position decides. The same holds, unless features_by_name is set, wherever
    // the two feature lists differ in length: between frame 0 and frame 1 of a
    // stream with an onset feature the rule compares nothing. Ignores the three
    // opt-ins further down (motion prediction, appearance, persistent identity).
    Thesis
  };

  /// What happened to a file's identity on a frame (see TrackingEvent).
  struct Event
  {
    using Kind = TrackingEvent;
    Kind kind = Kind::Revival;
    int frame = 0;
    int label = 0;  // the file the event happened to
    int other = -1; // the second file involved (merged or folded in), -1 = none
  };
  static const char* event_name(Event::Kind kind);

  struct Config
  {
    Rule rule = Rule::Position;
    // The label posterior (see LabelBelief). Off by default: files then carry
    // vote counts only, and no output changes.
    LabelBelief::Params belief;
    // Thesis rule: feature distances (L2 over feature means, each in [0, 1])
    // closer than this count as equal; an inactive file is a candidate for
    // revival below feature_gate.
    double feature_tolerance = 0.05;
    double feature_gate = 0.15;
    int merge_resolve_frames = 4; // thesis: "in the experiments carried out it was 4"
    // Feature means are compared, and their leaky average is continued, by
    // feature name over the features both sides carry, instead of by position.
    // By position (the default) two lists of different length are not compared
    // at all, and the average of a file whose list changes starts over. The
    // list changes after frame 0 of every stream with an onset feature, so by
    // position Rule::Thesis matches frame 1 to frame 0 on position alone, never
    // revives a file last seen on frame 0 by its features, and cannot resolve a
    // merge of two frame-0 files.
    //   - Distance: L2 over the common features. A file with fewer features in
    //     common is compared on fewer terms; nothing is rescaled.
    //   - A side without names (clusters from a source that has none): that
    //     pair is compared by position, as with the option off.
    //   - Names on both sides and none in common: nothing is compared. The
    //     file takes no part in the feature criterion, position decides, and a
    //     merge with such a predecessor is left unresolved.
    //   - Average: a feature the file did not carry starts at the cluster's
    //     value; one the cluster does not carry is dropped from the file.
    // Under Rule::Position nothing is compared, and only the stored averages
    // differ. Default off, so that the frozen profiles (configs/thesis/) keep
    // the positional comparison: whether the dissertation system compared
    // features at that step is not established.
    bool features_by_name = false;
    // Correspondence threshold (px): a cluster within this distance of a file's
    // centroid is the same object; beyond 2× a new file is created. Derived in
    // the thesis from the typical activation-cluster radius / local-max window.
    double correspondence_radius = 30.0;
    int max_inactive_age = 30;  // drop inactive files unseen for this many frames
    float leaky_alpha = 0.5f;   // leaky-integrator weight for the current frame
    int trajectory_length = 16; // capped position history per file
    // Match clusters to each file's *predicted* next centroid (last + trajectory
    // velocity) instead of its last centroid. Holds object identity through fast
    // motion and short occlusions, which object-based IOR depends on (M12).
    // Default off: position-only correspondence. (Not "the thesis's": thesis
    // §7.2.3 also compares features — Rule::Thesis. The trajectory, by contrast,
    // the thesis stores but does not use: motion prediction is an addition.)
    bool motion_prediction = false;
    // Fold an appearance descriptor (mean colour of the region, computed from
    // features the pipeline already produced) into the correspondence cost, so
    // crossing objects of different colour keep their labels — the DeepSORT
    // idea, which is what stops the label-switches that cripple object-based IOR.
    bool appearance_matching = false;
    // Weight of appearance in the cost: cost = position_px + weight * colour_L2.
    // A colour difference of 100 (0-255 scale) at weight 0.3 adds 30 px of cost.
    double appearance_weight = 0.3;
    // Persistent identity (M19): object memory that re-identifies and doesn't
    // expire — what object-based IOR and an identity-keyed front-end need. An
    // unmatched cluster revives the inactive file with the lowest position +
    // appearance cost among those that (a) don't look clearly different
    // (colour < reid_colour_veto) and (b) are either inside a gate that widens
    // with the time the file was unseen (correspondence_radius + gate_growth ×
    // its last speed × frames gone) or a clear look-alike (colour <
    // reid_colour_gate). Inactive files never age out, and two active
    // look-alike files on one object are merged into the older one. Default
    // off: radius-gated revival with ageing. (The thesis revives "primarily by
    // the feature properties" and has a maximum age — Rule::Thesis; persistent
    // identity differs from it in using colour, a widening gate, and no age.)
    bool persistent_identity = false;
    double reid_colour_gate = 25.0; // colour L2 (0-255): a look-alike, revived wherever it reappears
    double reid_colour_veto = 60.0; // colour L2 (0-255): looks different — never the same object
    double gate_growth = 1.5;       // gate widening per frame unseen, × the file's last speed (px/frame)
    // Oracle (H9): the cluster's `identity` IS the file's label — a perfect tracker that bypasses
    // correspondence. A file whose object is absent goes inactive and keeps its history; it is
    // revived, never aged out, when its identity returns. Every cluster must carry identity > 0,
    // unique within the frame (update() throws std::invalid_argument otherwise).
    bool identity_from_clusters = false;
  };

  ObjectFileStore() : ObjectFileStore(Config{}) {}
  explicit ObjectFileStore(const Config& config);

  /**
   * Correspond the frame's clusters to the stored files and update them.
   * @param clusters  candidate object regions for this frame
   * @param frame     current frame index (monotonic)
   */
  void update(const std::vector<Cluster>& clusters, int frame);

  // Mark a file as focally selected on the given frame (drives object-based
  // IOR and the Exploration priority classes).
  void mark_selected(int label, int frame);

  // Label memory (M13): record that a recognition processor inspected the
  // file, and optionally cast a confidence-weighted vote for a class label.
  // No-ops if the label is not active.
  void record_inspection(int label);
  void add_label_vote(int label, const std::string& class_label, float confidence);
  // One recognition result on a file, as the system records it: the inspection,
  // the vote if `class_label` is not empty, and with Config::belief enabled the
  // update of the posterior ("nothing found" included).
  // `version` is the file's version when the request was made, -1 if the caller
  // does not track it. A result for an older version is dropped: it describes
  // the object the file was on before a tracking event, and counting it would
  // bind that object's label to this one.
  // Returns whether the result was recorded (false: no such active file, or stale).
  bool record_result(int label, const std::string& class_label, float confidence, int version = -1);
  // Results dropped as stale since reset().
  int stale_results() const { return stale_results_; }
  // The tracking events of the latest update().
  const std::vector<Event>& events() const { return events_; }

  // Selection-history / value (M17): add value to a file (selection
  // facilitation, or an external reward such as a target match), and the
  // per-frame leak applied to every file. No-op if the label is not active.
  void add_value(int label, float amount);
  void decay_values(float factor);

  const std::vector<ObjectFile>& active_files() const { return active_; }
  const std::vector<ObjectFile>& inactive_files() const { return inactive_; }

  // Look up an active file by label (nullptr if absent).
  ObjectFile* find_active(int label);

  void reset();

  /// The camera moved by `shift` (image px): every stored position — centroid,
  /// box, trajectory, of active and inactive files — moves with it, so the
  /// files stay on their objects (thesis §7.2.2).
  void displace(const cv::Point2f& shift);

 private:
  // `label` > 0 overrides the running label counter (identity_from_clusters).
  ObjectFile make_file(const Cluster& cluster, int frame, int label = 0);
  // identity_from_clusters: files keyed by cluster.identity.
  void update_by_identity(const std::vector<Cluster>& clusters, int frame);
  void update_file(ObjectFile& file, const Cluster& cluster, int frame);
  // update_file() for a file that was active and stays on a cluster: with the
  // belief enabled, a box that is no continuation of the last one is an event
  // (SizeJump or PositionJump; see LabelBelief::Params).
  void continue_file(ObjectFile& file, const Cluster& cluster, int frame);
  // Rule::Thesis (see there); update() dispatches to it.
  void update_thesis(const std::vector<Cluster>& clusters, int frame);
  void resolve_merges(int frame);
  // Append a trajectory point, dropping the oldest beyond trajectory_length.
  void extend_trajectory(ObjectFile& file, const cv::Point& point, int frame) const;
  int thesis_inactive(const Cluster& cluster) const;
  // Which inactive file an unmatched cluster revives (-1 = none): the thesis's
  // nearest-within-radius rule, or the persistent-identity rule (see Config).
  int nearest_inactive(const Cluster& cluster, int frame) const;
  int reidentify(const Cluster& cluster, int frame) const;
  // Persistent identity: fold two active look-alike files on one object
  // (overlapping boxes) into the older one, and an inactive look-alike last
  // seen within the correspondence radius of an active file into that file —
  // otherwise both would persist, alternate, and object-based IOR would
  // inhibit the object one file at a time.
  void merge_duplicates();
  // Record a tracking event on `file`: a new version, and with the belief
  // enabled its relaxation toward the prior.
  void note_event(ObjectFile& file, Event::Kind kind, int frame, int other = -1);

  Config config_;
  std::vector<Event> events_;
  int stale_results_ = 0;
  int frame_ = 0; // frame of the latest update(): merge_duplicates() has no frame of its own
  std::vector<ObjectFile> active_;
  std::vector<ObjectFile> inactive_; // stack-like: revived by later clusters
  int next_label_ = 1;
};

} // namespace system
} // namespace attention
