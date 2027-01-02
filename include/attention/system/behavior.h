#pragma once

#include "attention/system/object_file.h"
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace attention
{
namespace system
{

/**
 * Behavior: the task-dependent policy of the second selection stage. It picks
 * the focus object file for a frame using only the symbolic information in the
 * object files (thesis §7.3.1) — nothing about the raw image. The base system
 * ships Exploration; visual search, multi-object tracking, and search-and-track
 * (thesis §8.5) slot in behind the same interface.
 */
class Behavior
{
 public:
  virtual ~Behavior() = default;

  virtual std::string name() const = 0;

  /**
   * Choose the focus object file for this frame, or nullptr if there is no
   * eligible object. May consult and mutate the store (e.g. mark the chosen
   * file selected). The returned pointer is valid until the next
   * ObjectFileStore::update().
   */
  virtual const ObjectFile* select_focus(ObjectFileStore& store, int frame) = 0;

  virtual void reset() = 0;

  /**
   * The camera moved: image coordinates the behavior stores (location tags)
   * shift by `shift`, so they stay on the scene points they were left on.
   * Thesis §7.2.2: coordinates are adjusted by the camera movement. Default:
   * nothing to shift.
   */
  virtual void displace(const cv::Point2f& /*shift*/) {}
};

/**
 * Exploration (thesis §8.5.1): the default, parameter-free behavior — gather as
 * much of the scene as possible into an up-to-date world model. Object files
 * are ranked in priority classes by time since last focal selection (never
 * selected first, then longest-unselected), and within a class by mean
 * saliency. The focus dwells on one object for `dwell_frames` frames (the
 * thesis's "attentive computation takes ~3 frames") before switching, which
 * together with the last-selected ordering yields object-based inhibition of
 * return and a scene-covering scanpath. Initiates no camera movement.
 */
class Exploration : public Behavior
{
 public:
  struct Params
  {
    int dwell_frames = 3; // frames the focus stays on one object (thesis: ~3)
  };

  Exploration() : Exploration(Params{}) {}
  explicit Exploration(const Params& params) : params_(params) {}

  std::string name() const override { return "exploration"; }

  const ObjectFile* select_focus(ObjectFileStore& store, int frame) override;

  void reset() override;

  int current_focus_label() const { return current_focus_label_; }

 private:
  Params params_;
  int current_focus_label_ = -1;
  int dwell_count_ = 0;
};

/**
 * IorBehavior: the inhibition-of-return ablation for the dynamic-IOR study
 * (roadmap M12, docs/DYNAMIC_IOR_STUDY.md). Three modes that are identical
 * except in *what* they inhibit, so a scanpath comparison isolates the effect of
 * the inhibition domain — the thesis's core stage-2 claim (H1):
 *   None    ("greedy")      — no inhibition; always the most salient object, so
 *                             attention perseverates on the strongest one.
 *   Spatial ("spatial-ior") — inhibit recently attended LOCATIONS (decaying); a
 *                             moving object escapes its own inhibited spot, so it
 *                             is re-fixated and empty inhibited regions waste
 *                             revisits — the space-based weakness in motion.
 *   Object  ("object-ior")  — inhibit recently attended OBJECTS (decaying); the
 *                             tag follows the object as it moves.
 *   SpatialMoving ("spatial-ior-mc") — the strengthened space-based baseline
 *                             (docs/HYPOTHESIS_CLOSURE_PLAN.md): a location tag
 *                             that keeps the velocity its object had when it
 *                             was attended and drifts with it — dead reckoning,
 *                             no identity after the deposit. It removes
 *                             space-based IOR's one structural weakness (the
 *                             object moves out from under its tag) without
 *                             taking on object-based IOR's (every label switch
 *                             loses the tag). If object-IOR cannot beat this,
 *                             its advantage is motion compensation, not
 *                             identity. A tag does not bounce: after its object
 *                             changes direction it is simply wrong.
 * Focus score = object saliency − inhibition; the winner is re-inhibited.
 */
class IorBehavior : public Behavior
{
 public:
  enum class Mode
  {
    None,
    Spatial,
    Object,
    SpatialMoving
  };

  struct Params
  {
    float ior_radius = 60.0f;  // Spatial: Gaussian radius of a location tag (px)
    float ior_strength = 1.0f; // inhibition deposited on the selected focus
    float ior_decay = 0.8f;    // per-frame decay (thesis §8.3: ~20%/frame)
    // Object mode: ceiling on one object's accumulated inhibition. Spatial tags
    // sum without bound; this asymmetry is probed in docs/H1_ROBUSTNESS.md. 1.0 = the
    // behavior as published; only the --shadow experiments vary it.
    float object_cap = 1.0f;
  };

  IorBehavior(Mode mode, std::string name) : IorBehavior(mode, std::move(name), Params{}) {}
  IorBehavior(Mode mode, std::string name, const Params& params) : mode_(mode), name_(std::move(name)), params_(params)
  {
  }

  std::string name() const override { return name_; }
  const ObjectFile* select_focus(ObjectFileStore& store, int frame) override;
  void reset() override;

  /// Labels currently carrying object-IOR inhibition (Object mode); bounded
  /// because spent tags are dropped, which tests rely on.
  size_t object_tags() const { return object_inhib_.size(); }

 private:
  struct Spot
  {
    cv::Point2f loc;
    float strength;
    cv::Point2f velocity; // px/frame; zero except in SpatialMoving
  };

  Mode mode_;
  std::string name_;
  Params params_;
  void displace(const cv::Point2f& shift) override;

  std::vector<Spot> spatial_;         // Spatial mode: decaying location tags
  std::map<int, float> object_inhib_; // Object mode: decaying inhibition by label
};

/**
 * Identification (M13): curiosity — attention as a drive to *know* the scene,
 * not just to have seen it. Object files without a confident semantic label
 * outrank recognized ones (least-inspected first, so looks spread across the
 * unknowns); once an object is confidently labeled — or has been inspected
 * max_inspections times without yielding a label ("give up") — it drops into
 * the background rotation, which cycles like Exploration. This is
 * recognition-triggered semantic inhibition of return: being identified is
 * what inhibits. Pair with recognition processors (they cast the label votes);
 * without them every object stays unknown and the behavior degenerates to
 * least-inspected-first coverage.
 *
 * With Params::belief enabled the behavior reads the file's label posterior
 * instead of its vote counts: a file is settled while its belief claims a
 * label, or claims that there is no object. Both wear off (the belief relaxes
 * toward the prior, and a tracking event relaxes it at once), so a settled
 * file comes back to be looked at, which a vote count never asks for.
 * confidence, min_votes and max_inspections are then not read: a file that
 * yields nothing settles as "no object" through the evidence itself.
 */
class Identification : public Behavior
{
 public:
  struct Params
  {
    float confidence = 0.5f; // a label at/above this mean confidence counts
    int min_votes = 2;       // votes needed before a label is trusted
    int max_inspections = 6; // stop chasing an unlabelable object after this
    int dwell_frames = 3;    // focus dwell, as in Exploration
    // The store's belief parameters (AttentionSystem copies them here), so
    // that "settled" means the same to the behavior and to the outputs.
    LabelBelief::Params belief;
  };

  Identification() : Identification(Params{}) {}
  explicit Identification(const Params& params) : params_(params) {}

  std::string name() const override { return "identification"; }

  const ObjectFile* select_focus(ObjectFileStore& store, int frame) override;

  void reset() override;

  // Whether this behavior considers the object identified (or given up on).
  bool is_settled(const ObjectFile& file) const;

 private:
  Params params_;
  int current_focus_label_ = -1;
  int dwell_count_ = 0;
};

/**
 * RandomChoice: the H2 control behavior. Same saliency front-end and the same
 * segmentation/object files as every other behavior, but the focus is drawn
 * uniformly at random among the active object files and held for dwell_frames
 * (as Exploration does). Isolates "which blob" (saliency/exploration ranking)
 * from "blob-shaped ROI" (the segmentation). The generator is seeded at
 * construction and re-seeded by reset(), so a run is reproducible per seed.
 */
class RandomChoice : public Behavior
{
 public:
  struct Params
  {
    int dwell_frames = 3;
    unsigned seed = 0;
  };

  explicit RandomChoice(const Params& params) : params_(params), rng_(params.seed) {}

  std::string name() const override { return "random"; }
  const ObjectFile* select_focus(ObjectFileStore& store, int frame) override;
  void reset() override;

 private:
  Params params_;
  std::mt19937 rng_;
  int current_focus_label_ = -1;
  int dwell_count_ = 0;
};

/**
 * Create a behavior by name. Available: "exploration" (thesis default), the
 * dynamic-IOR ablation "greedy" / "spatial-ior" / "object-ior", and
 * "identification" (M13 curiosity), and "random" (the H2 control; seeded). The IOR params apply to the ablation
 * behaviors, the identification params to Identification; others ignore them.
 * Throws for unknown names.
 */
std::unique_ptr<Behavior> create_behavior(
    const std::string& name, const IorBehavior::Params& ior_params = IorBehavior::Params{},
    const Identification::Params& identification_params = Identification::Params{}, unsigned random_seed = 0);

} // namespace system
} // namespace attention
