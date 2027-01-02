#include "attention/system/object_file.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

namespace attention
{
namespace system
{

namespace
{
// Where an object file is expected `steps` frames ahead: its last centroid plus
// its trajectory velocity (last step), when motion prediction is enabled and
// there is enough history. Falls back to the last centroid otherwise.
cv::Point2d expected_centroid(const ObjectFile& file, bool use_motion, int steps)
{
  const cv::Point2d last(file.centroid.x, file.centroid.y);
  if (!use_motion || file.trajectory.size() < 2)
  {
    return last;
  }
  const int s = std::max(1, std::min(steps, 8)); // clamp wild extrapolation
  return cv::Point2d(file.trajectory.back()) + s * file.velocity();
}

// Fold a duplicate file's history into the one that stays: object-based IOR
// keeps the latest selection, the value and age carry over.
void absorb(ObjectFile& kept, const ObjectFile& gone)
{
  kept.last_selected_frame = std::max(kept.last_selected_frame, gone.last_selected_frame);
  kept.selection_count += gone.selection_count;
  kept.value = std::max(kept.value, gone.value);
  kept.labels.merge(gone.labels);
  kept.created_frame = std::min(kept.created_frame, gone.created_frame);
}
} // namespace

cv::Point2d ObjectFile::velocity(int steps) const
{
  const int last = static_cast<int>(trajectory.size()) - 1;
  const int span = std::min(last, steps);
  if (span < 1)
  {
    return cv::Point2d(0.0, 0.0);
  }
  const cv::Point delta = trajectory[last] - trajectory[last - span];
  const int frames = std::max(1, trajectory_frames[last] - trajectory_frames[last - span]);
  return cv::Point2d(delta) / static_cast<double>(frames);
}

void LabelMemory::add_vote(const std::string& label, float confidence)
{
  Vote& vote = votes[label];
  vote.count += 1;
  vote.confidence_sum += confidence;
}

void LabelMemory::merge(const LabelMemory& other)
{
  for (const auto& entry : other.votes)
  {
    Vote& vote = votes[entry.first];
    vote.count += entry.second.count;
    vote.confidence_sum += entry.second.confidence_sum;
  }
  inspections += other.inspections;
}

std::string LabelMemory::best_label() const
{
  std::string best;
  int best_count = 0;
  float best_conf = 0.0f;
  for (const auto& entry : votes)
  {
    if (entry.second.count > best_count ||
        (entry.second.count == best_count && entry.second.confidence_sum > best_conf))
    {
      best = entry.first;
      best_count = entry.second.count;
      best_conf = entry.second.confidence_sum;
    }
  }
  return best;
}

float LabelMemory::best_confidence() const
{
  const std::string best = best_label();
  if (best.empty())
  {
    return 0.0f;
  }
  const Vote& vote = votes.at(best);
  return vote.count > 0 ? vote.confidence_sum / vote.count : 0.0f;
}

int LabelMemory::best_count() const
{
  const std::string best = best_label();
  return best.empty() ? 0 : votes.at(best).count;
}

namespace
{
// Prior mass of one label in a vocabulary of n.
double label_prior(const LabelBelief::Params& params, int n)
{
  return (1.0 - params.null_prior) / n;
}
} // namespace

void LabelBelief::start(const Params& params)
{
  if (vocabulary == 0)
  {
    to_prior(params);
  }
}

void LabelBelief::to_prior(const Params& params)
{
  // The labels seen so far are forgotten with their mass: at the prior nothing
  // tells a label that was returned once from one that never was.
  labels.clear();
  vocabulary = std::max(1, params.vocabulary);
  unseen = 1.0 - params.null_prior;
  none = params.null_prior;
  observations = 0;
}

void LabelBelief::observe(const Params& params, const std::string& label, double confidence)
{
  start(params);
  ++observations;
  const double eps = params.miss_rate;
  if (label.empty())
  {
    for (auto& entry : labels)
    {
      entry.second *= eps;
    }
    unseen *= eps;
    none *= 1.0 - eps;
  }
  else
  {
    if (labels.find(label) == labels.end())
    {
      const int pool = vocabulary - static_cast<int>(labels.size());
      if (pool > 0)
      {
        // The label leaves the pool with its share of the pool's mass.
        const double share = unseen / pool;
        labels[label] = share;
        unseen -= share;
      }
      else
      {
        // More labels than the vocabulary said there are: it grows by one, and
        // the new label's prior mass comes from all other states in proportion.
        vocabulary += 1;
        const double mass = label_prior(params, vocabulary);
        for (auto& entry : labels)
        {
          entry.second *= 1.0 - mass;
        }
        none *= 1.0 - mass;
        labels[label] = mass;
      }
    }
    // A confidence of exactly 0 or 1 would put a zero into the product that no
    // later result could lift; the bounds leave every other value as it is.
    const double q = std::min(1.0 - 1e-6, std::max(1e-6, params.reliability * confidence));
    const double hit = (1.0 - eps) * q;
    const double wrong = vocabulary > 1 ? (1.0 - eps) * (1.0 - q) / (vocabulary - 1) : 0.0;
    for (auto& entry : labels)
    {
      entry.second *= entry.first == label ? hit : wrong;
    }
    unseen *= wrong;
    none *= eps / vocabulary;
  }
  double total = unseen + none;
  for (const auto& entry : labels)
  {
    total += entry.second;
  }
  if (!(total > 1e-300))
  {
    to_prior(params); // the results contradict each other beyond what a double holds
    return;
  }
  for (auto& entry : labels)
  {
    entry.second /= total;
  }
  unseen /= total;
  none /= total;
}

void LabelBelief::relax(const Params& params, double amount)
{
  start(params);
  if (amount <= 0.0)
  {
    return;
  }
  if (amount >= 1.0)
  {
    to_prior(params);
    return;
  }
  const double each = label_prior(params, vocabulary);
  for (auto& entry : labels)
  {
    entry.second = (1.0 - amount) * entry.second + amount * each;
  }
  unseen = (1.0 - amount) * unseen + amount * each * (vocabulary - static_cast<int>(labels.size()));
  none = (1.0 - amount) * none + amount * params.null_prior;
}

void LabelBelief::advance(const Params& params, int to_frame)
{
  start(params);
  if (frame >= 0 && to_frame > frame)
  {
    // k steps of p <- (1 - h) p + h prior are one step with 1 - (1 - h)^k.
    relax(params, 1.0 - std::pow(1.0 - params.hazard, to_frame - frame));
  }
  frame = std::max(frame, to_frame);
}

std::string LabelBelief::claimed(const Params& params) const
{
  const std::string* best = nullptr;
  double best_p = 0.0;
  for (const auto& entry : labels) // in label order, so a tie goes to the first: deterministic
  {
    if (entry.second > best_p)
    {
      best = &entry.first;
      best_p = entry.second;
    }
  }
  return best != nullptr && best_p >= params.claim ? *best : std::string();
}

double LabelBelief::probability(const Params& params, const std::string& label) const
{
  const auto it = labels.find(label);
  if (it != labels.end())
  {
    return it->second;
  }
  if (vocabulary == 0)
  {
    return label_prior(params, std::max(1, params.vocabulary));
  }
  const int pool = vocabulary - static_cast<int>(labels.size());
  return pool > 0 ? unseen / pool : 0.0;
}

double LabelBelief::probability_none(const Params& params) const
{
  return vocabulary == 0 ? params.null_prior : none;
}

bool LabelBelief::settled(const Params& params) const
{
  return probability_none(params) >= params.claim || !claimed(params).empty();
}

const char* ObjectFileStore::event_name(Event::Kind kind)
{
  switch (kind)
  {
  case Event::Kind::Merge:
    return "merge";
  case Event::Kind::Revival:
    return "revival";
  case Event::Kind::Reidentification:
    return "reidentification";
  case Event::Kind::DuplicateFold:
    return "duplicate_fold";
  case Event::Kind::SizeJump:
    return "size_jump";
  case Event::Kind::PositionJump:
    return "position_jump";
  }
  return "revival";
}

void ObjectFileStore::note_event(ObjectFile& file, Event::Kind kind, int frame, int other)
{
  file.version += 1;
  file.last_event_frame = frame;
  if (config_.belief.enabled)
  {
    file.belief.relax(config_.belief, config_.belief.relaxation(kind));
  }
  Event event;
  event.kind = kind;
  event.frame = frame;
  event.label = file.label;
  event.other = other;
  events_.push_back(event);
}

namespace
{
// How far apart two lists of feature means are (L2), and on how many entries
// that rests. With nothing in common the distance is 0: the feature criterion
// is then vacuous.
struct FeatureMatch
{
  double distance = 0.0;
  int common = 0;
};

// By position: lists of the same length are compared entry by entry; empty
// lists and lists of different length have nothing in common.
FeatureMatch match_by_position(const std::vector<float>& a, const std::vector<float>& b)
{
  FeatureMatch match;
  if (a.empty() || a.size() != b.size())
  {
    return match;
  }
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
  {
    const double d = a[i] - b[i];
    sum += d * d;
  }
  match.distance = std::sqrt(sum);
  match.common = static_cast<int>(a.size());
  return match;
}

// Where `name` stands in `names`, or -1. Names are unique within a list (they
// key the fusion weights); a repeated one is taken at its first place.
int index_of(const std::vector<std::string>& names, const std::string& name)
{
  const auto it = std::find(names.begin(), names.end(), name);
  return it == names.end() ? -1 : static_cast<int>(it - names.begin());
}

// By name: every feature both lists carry, wherever it stands in either.
// Precondition: each list has one name per value.
FeatureMatch match_by_name(const std::vector<float>& a, const std::vector<std::string>& a_names,
                           const std::vector<float>& b, const std::vector<std::string>& b_names)
{
  FeatureMatch match;
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i)
  {
    const int j = index_of(b_names, a_names[i]);
    if (j < 0)
    {
      continue;
    }
    const double d = a[i] - b[static_cast<size_t>(j)];
    sum += d * d;
    ++match.common;
  }
  match.distance = std::sqrt(sum);
  return match;
}

// Whether a list of means has a name for each of its values.
bool is_named(const std::vector<float>& values, const std::vector<std::string>& names)
{
  return !values.empty() && names.size() == values.size();
}

// Config::features_by_name: by name where both sides have names, by position
// otherwise (clusters from a source without names, or the option off).
FeatureMatch match_features(bool by_name, const std::vector<float>& a, const std::vector<std::string>& a_names,
                            const std::vector<float>& b, const std::vector<std::string>& b_names)
{
  if (by_name && is_named(a, a_names) && is_named(b, b_names))
  {
    return match_by_name(a, a_names, b, b_names);
  }
  return match_by_position(a, b);
}

// A file's remembered (leaky-averaged) means against a cluster's, or against
// another file's.
FeatureMatch match_features(bool by_name, const ObjectFile& file, const Cluster& cluster)
{
  return match_features(by_name, file.avg_features, file.feature_names, cluster.features, cluster.feature_names);
}

FeatureMatch match_features(bool by_name, const ObjectFile& file, const ObjectFile& other)
{
  return match_features(by_name, file.avg_features, file.feature_names, other.avg_features, other.feature_names);
}
} // namespace

ObjectFileStore::ObjectFileStore(const Config& config) : config_(config) {}

ObjectFile ObjectFileStore::make_file(const Cluster& cluster, int frame, int label)
{
  ObjectFile file;
  file.label = label > 0 ? label : next_label_++;
  file.centroid = cluster.centroid;
  file.bbox = cluster.bbox;
  file.size = cluster.size;
  file.saliency = cluster.mean_saliency;
  file.avg_saliency = cluster.mean_saliency;
  file.created_frame = frame;
  file.last_seen_frame = frame;
  file.last_selected_frame = -1;
  file.active = true;
  extend_trajectory(file, cluster.centroid, frame);
  file.appearance = cluster.appearance;
  file.features = cluster.features;
  file.avg_features = cluster.features;
  file.feature_names = cluster.feature_names;
  file.centroid_exact = cluster.centroid_exact;
  if (config_.belief.enabled)
  {
    file.belief.advance(config_.belief, frame); // the prior, dated: relaxation counts from here
  }
  return file;
}

void ObjectFileStore::update_file(ObjectFile& file, const Cluster& cluster, int frame)
{
  file.centroid = cluster.centroid;
  file.bbox = cluster.bbox;
  file.size = cluster.size;
  file.saliency = cluster.mean_saliency;
  // Leaky integrator: recent frames weigh more, older information decays.
  file.avg_saliency = config_.leaky_alpha * cluster.mean_saliency + (1.0f - config_.leaky_alpha) * file.avg_saliency;
  file.appearance = 0.5f * cluster.appearance + 0.5f * file.appearance; // stabilize the descriptor
  file.centroid_exact = cluster.centroid_exact;
  file.features = cluster.features;
  if (config_.features_by_name && is_named(file.avg_features, file.feature_names) &&
      is_named(cluster.features, cluster.feature_names))
  {
    // Each feature continues its own average, whatever joined or left the list
    // (file.feature_names are still those of the previous update here).
    std::vector<float> averaged(cluster.features.size());
    for (size_t i = 0; i < cluster.features.size(); ++i)
    {
      const int j = index_of(file.feature_names, cluster.feature_names[i]);
      averaged[i] = j < 0 ? cluster.features[i]
                          : config_.leaky_alpha * cluster.features[i] +
                                (1.0f - config_.leaky_alpha) * file.avg_features[static_cast<size_t>(j)];
    }
    file.avg_features = std::move(averaged);
  }
  else if (file.avg_features.size() != cluster.features.size())
  {
    file.avg_features = cluster.features; // by position a changed list cannot be continued: start over
  }
  else
  {
    for (size_t i = 0; i < cluster.features.size(); ++i)
    {
      file.avg_features[i] =
          config_.leaky_alpha * cluster.features[i] + (1.0f - config_.leaky_alpha) * file.avg_features[i];
    }
  }
  file.feature_names = cluster.feature_names;
  file.last_seen_frame = frame;
  file.active = true;
  extend_trajectory(file, cluster.centroid, frame);
}

namespace
{
// Whether `after` is no continuation of `before`, and how: the rule the
// scheduler pilot reset a belief on (eval/recognition_scheduler.py, prepare).
// The size comes first: a cluster that doubles because it united with a
// neighbour moves its centre by itself, so the distance then says nothing more.
bool box_jump(const cv::Rect& before, const cv::Rect& after, const LabelBelief::Params& params, TrackingEvent& kind)
{
  const double area_before = std::max(static_cast<double>(before.width) * before.height, 1.0);
  const double area_after = std::max(static_cast<double>(after.width) * after.height, 1.0);
  const double ratio = area_after / area_before;
  if (params.size_jump > 0.0 && (ratio > params.size_jump || ratio < 1.0 / params.size_jump))
  {
    kind = TrackingEvent::SizeJump;
    return true;
  }
  const double dx = (after.x + after.width / 2.0) - (before.x + before.width / 2.0);
  const double dy = (after.y + after.height / 2.0) - (before.y + before.height / 2.0);
  if (params.position_jump > 0.0 && std::hypot(dx, dy) > params.position_jump * std::max(before.width, before.height))
  {
    kind = TrackingEvent::PositionJump;
    return true;
  }
  return false;
}
} // namespace

void ObjectFileStore::continue_file(ObjectFile& file, const Cluster& cluster, int frame)
{
  // The last box as the store holds it: after displace(), so a camera motion
  // that was compensated is no jump.
  const cv::Rect before = file.bbox;
  update_file(file, cluster, frame);
  TrackingEvent kind = TrackingEvent::SizeJump;
  // Only with a belief: the thresholds are its parameters, and without it
  // nothing reads the events.
  if (config_.belief.enabled && box_jump(before, file.bbox, config_.belief, kind))
  {
    note_event(file, kind, frame);
  }
}

void ObjectFileStore::extend_trajectory(ObjectFile& file, const cv::Point& point, int frame) const
{
  file.trajectory.push_back(point);
  file.trajectory_frames.push_back(frame);
  while (static_cast<int>(file.trajectory.size()) > config_.trajectory_length)
  {
    file.trajectory.pop_front();
    file.trajectory_frames.pop_front();
  }
}

namespace
{
double position_distance(const ObjectFile& file, const Cluster& cluster)
{
  return cv::norm(cv::Point2d(file.centroid.x, file.centroid.y) - cv::Point2d(cluster.centroid.x, cluster.centroid.y));
}
} // namespace

void ObjectFileStore::update_thesis(const std::vector<Cluster>& clusters, int frame)
{
  const int nf = static_cast<int>(active_.size());
  const int nc = static_cast<int>(clusters.size());
  const double radius = config_.correspondence_radius;
  const bool by_name = config_.features_by_name;
  std::vector<int> file_to_cluster(nf, -1);
  std::vector<int> cluster_to_file(nc, -1);

  // 1. Unambiguous within the radius: exactly one file for the cluster, and
  //    that file has no other cluster.
  std::vector<std::vector<int>> near_files(nc), near_clusters(nf);
  for (int f = 0; f < nf; ++f)
  {
    for (int c = 0; c < nc; ++c)
    {
      if (position_distance(active_[f], clusters[c]) < radius)
      {
        near_files[c].push_back(f);
        near_clusters[f].push_back(c);
      }
    }
  }
  // 3 (detected here): two or more files whose only cluster is this one — their
  //    clusters have united. The thesis checks this while updating the field;
  //    the store sees it as several files claiming one cluster and nothing else.
  constexpr int kMerged = -2;
  std::vector<std::vector<int>> united(nc);
  for (int c = 0; c < nc; ++c)
  {
    if (near_files[c].size() == 1 && near_clusters[near_files[c][0]].size() == 1)
    {
      cluster_to_file[c] = near_files[c][0];
      file_to_cluster[near_files[c][0]] = c;
    }
    else if (near_files[c].size() >= 2 && std::all_of(near_files[c].begin(), near_files[c].end(),
                                                      [&](int f) { return near_clusters[f].size() == 1; }))
    {
      std::vector<int> files = near_files[c];
      std::sort(files.begin(), files.end(), [&](int a, int b)
                { return position_distance(active_[a], clusters[c]) < position_distance(active_[b], clusters[c]); });
      files.resize(2); // the file points at two predecessors (thesis: "die beiden")
      united[c] = files;
      cluster_to_file[c] = kMerged;
      for (int f : files)
      {
        file_to_cluster[f] = kMerged;
      }
    }
  }

  // 2. The rest: a cluster gets the file that is minimal on both criteria —
  //    position and feature distance — within twice the radius. Two clusters
  //    that want the same file: the nearer one has it. A file with nothing to
  //    compare counts as distance 0 by position; by name it takes no part in
  //    the feature criterion, and as the nearest it is accepted on position.
  struct Proposal
  {
    double distance;
    int file;
    int cluster;
  };
  std::vector<Proposal> proposals;
  for (int c = 0; c < nc; ++c)
  {
    if (cluster_to_file[c] != -1)
    {
      continue;
    }
    int nearest = -1;
    double nearest_d = 2.0 * radius;
    double min_feature = std::numeric_limits<double>::max();
    for (int f = 0; f < nf; ++f)
    {
      if (file_to_cluster[f] != -1)
      {
        continue;
      }
      const double d = position_distance(active_[f], clusters[c]);
      if (d >= 2.0 * radius)
      {
        continue;
      }
      const FeatureMatch match = match_features(by_name, active_[f], clusters[c]);
      if (match.common > 0 || !by_name)
      {
        min_feature = std::min(min_feature, match.distance);
      }
      if (d < nearest_d)
      {
        nearest_d = d;
        nearest = f;
      }
    }
    if (nearest == -1)
    {
      continue;
    }
    const FeatureMatch match = match_features(by_name, active_[nearest], clusters[c]);
    if ((by_name && match.common == 0) || match.distance <= min_feature + config_.feature_tolerance)
    {
      proposals.push_back({nearest_d, nearest, c});
    }
  }
  std::sort(proposals.begin(), proposals.end(), [](const Proposal& a, const Proposal& b)
            { return a.distance != b.distance ? a.distance < b.distance : a.cluster < b.cluster; });
  for (const auto& p : proposals)
  {
    if (file_to_cluster[p.file] == -1)
    {
      file_to_cluster[p.file] = p.cluster;
      cluster_to_file[p.cluster] = p.file;
    }
  }

  std::vector<ObjectFile> next_active;
  next_active.reserve(active_.size() + clusters.size());
  // Files without a cluster go inactive now, so that a cluster left over below
  // can be recognized as one of them by its features (objects that crossed)
  for (int f = 0; f < nf; ++f)
  {
    if (file_to_cluster[f] >= 0)
    {
      continue_file(active_[f], clusters[file_to_cluster[f]], frame);
      next_active.push_back(active_[f]);
    }
    else
    {
      active_[f].active = false;
      inactive_.push_back(active_[f]);
    }
  }

  for (int c = 0; c < nc; ++c)
  {
    if (cluster_to_file[c] >= 0)
    {
      continue;
    }
    if (cluster_to_file[c] == kMerged)
    {
      // 3. A new file that points at both predecessors until features decide
      ObjectFile merged = make_file(clusters[c], frame);
      merged.merged_from = {active_[united[c][0]].label, active_[united[c][1]].label};
      note_event(merged, Event::Kind::Merge, frame, merged.merged_from[0]);
      note_event(merged, Event::Kind::Merge, frame, merged.merged_from[1]);
      next_active.push_back(merged);
      continue;
    }
    // 4. An inactive file, primarily by its features; else a new file.
    const int revive = thesis_inactive(clusters[c]);
    if (revive != -1)
    {
      ObjectFile revived = inactive_[revive];
      inactive_.erase(inactive_.begin() + revive);
      update_file(revived, clusters[c], frame);
      note_event(revived, Event::Kind::Revival, frame);
      next_active.push_back(revived);
    }
    else
    {
      next_active.push_back(make_file(clusters[c], frame));
    }
  }
  active_ = std::move(next_active);
  resolve_merges(frame);

  // 5. Maximum age (§7.2.4). Predecessors of an unresolved merge are kept.
  inactive_.erase(
      std::remove_if(inactive_.begin(), inactive_.end(),
                     [&](const ObjectFile& f)
                     {
                       if (frame - f.last_seen_frame <= config_.max_inactive_age)
                       {
                         return false;
                       }
                       for (const auto& a : active_)
                       {
                         if (std::find(a.merged_from.begin(), a.merged_from.end(), f.label) != a.merged_from.end())
                         {
                           return false;
                         }
                       }
                       return true;
                     }),
      inactive_.end());
}

void ObjectFileStore::resolve_merges(int frame)
{
  for (auto& file : active_)
  {
    if (file.merged_from.size() != 2 || frame - file.created_frame < config_.merge_resolve_frames)
    {
      continue;
    }
    int index[2] = {-1, -1};
    for (int i = 0; i < static_cast<int>(inactive_.size()); ++i)
    {
      for (int k = 0; k < 2; ++k)
      {
        if (inactive_[i].label == file.merged_from[k])
        {
          index[k] = i;
        }
      }
    }
    file.merged_from.clear();
    if (index[0] == -1 || index[1] == -1 || file.avg_features.empty())
    {
      continue; // a predecessor is gone, or there is nothing to compare: the file stays new
    }
    const FeatureMatch m0 = match_features(config_.features_by_name, inactive_[index[0]], file);
    const FeatureMatch m1 = match_features(config_.features_by_name, inactive_[index[1]], file);
    const double d0 = m0.distance;
    const double d1 = m1.distance;
    // By name, a predecessor that shares no feature with the file cannot be
    // told from the other: neither continues. (By position such a predecessor
    // counts as distance 0.)
    const bool decidable = !config_.features_by_name || (m0.common > 0 && m1.common > 0);
    // "Unambiguous": the difference to one is less than half that to the other
    int winner = -1;
    if (decidable && d0 < 0.5 * d1)
    {
      winner = 0;
    }
    else if (decidable && d1 < 0.5 * d0)
    {
      winner = 1;
    }
    if (winner == -1)
    {
      // Neither predecessor continues: the new file starts from the evidence of
      // both rather than from nothing (its recognised class is whatever the
      // objects had in common, the majority otherwise). The predecessors keep
      // their own copies for a later revival.
      file.labels.merge(inactive_[index[0]].labels);
      file.labels.merge(inactive_[index[1]].labels);
      // The belief takes nothing from the predecessors: which of the two
      // objects the file is on is exactly what is not known, so their evidence
      // is not evidence about it (BUGS.md SYS-2). It keeps what was learned
      // since the merge, and there is no event: nothing changed for the file.
      continue;
    }
    // The merged file *is* that predecessor: it takes over label and history
    // and keeps the current state.
    ObjectFile continued = inactive_[index[winner]];
    continued.centroid = file.centroid;
    continued.centroid_exact = file.centroid_exact;
    continued.bbox = file.bbox;
    continued.size = file.size;
    continued.saliency = file.saliency;
    continued.avg_saliency = file.avg_saliency;
    continued.features = file.features;
    continued.avg_features = file.avg_features;
    continued.feature_names = file.feature_names;
    continued.appearance = file.appearance;
    continued.last_seen_frame = file.last_seen_frame;
    continued.last_selected_frame = std::max(continued.last_selected_frame, file.last_selected_frame);
    continued.selection_count += file.selection_count;
    continued.value = std::max(continued.value, file.value);
    continued.labels.merge(file.labels); // votes cast while it was the merged file
    continued.active = true;
    for (size_t i = 0; i < file.trajectory.size(); ++i)
    {
      extend_trajectory(continued, file.trajectory[i], file.trajectory_frames[i]);
    }
    inactive_.erase(inactive_.begin() + index[winner]);
    const int merged_label = file.label;
    file = continued;
    // The predecessor comes back with the belief it had, not with what was
    // seen while two objects were one cluster; and the decision that it is
    // this predecessor and not the other can be wrong, hence the event.
    note_event(file, Event::Kind::Merge, frame, merged_label);
  }
}

int ObjectFileStore::thesis_inactive(const Cluster& cluster) const
{
  int best = -1;
  double best_feature = std::numeric_limits<double>::max();
  double best_distance = std::numeric_limits<double>::max();
  for (int i = 0; i < static_cast<int>(inactive_.size()); ++i)
  {
    const ObjectFile& file = inactive_[i];
    const bool held_by_merge = std::any_of(
        active_.begin(), active_.end(), [&](const ObjectFile& a)
        { return std::find(a.merged_from.begin(), a.merged_from.end(), file.label) != a.merged_from.end(); });
    if (held_by_merge)
    {
      continue; // its fate is decided when the merge is resolved
    }
    const double d = position_distance(file, cluster);
    const FeatureMatch match = match_features(config_.features_by_name, file, cluster);
    if (match.common == 0)
    {
      // Nothing to compare by: only a file that was last seen here qualifies
      if (d < config_.correspondence_radius && best_feature == std::numeric_limits<double>::max() && d < best_distance)
      {
        best = i;
        best_distance = d;
      }
      continue;
    }
    const double fd = match.distance;
    if (fd >= config_.feature_gate)
    {
      continue;
    }
    // Primarily the features; among equally similar files the nearest
    const bool clearly_better = fd + config_.feature_tolerance < best_feature;
    const bool as_good = fd <= best_feature + config_.feature_tolerance;
    if (clearly_better || (as_good && d < best_distance))
    {
      best = i;
      best_feature = std::min(best_feature, fd);
      best_distance = d;
    }
  }
  return best;
}

void ObjectFileStore::update_by_identity(const std::vector<Cluster>& clusters, int frame)
{
  std::map<int, const Cluster*> by_identity;
  for (const auto& cluster : clusters)
  {
    if (cluster.identity <= 0 || !by_identity.emplace(cluster.identity, &cluster).second)
    {
      throw std::invalid_argument("identity_from_clusters: every cluster needs a unique identity > 0");
    }
  }
  std::vector<ObjectFile> next_active;
  for (auto& file : active_)
  {
    const auto it = by_identity.find(file.label);
    if (it != by_identity.end())
    {
      update_file(file, *it->second, frame);
      next_active.push_back(file);
      by_identity.erase(it);
    }
    else
    {
      file.active = false;
      inactive_.push_back(file);
    }
  }
  for (const auto& entry : by_identity) // objects with no active file: revive or create
  {
    const auto old =
        std::find_if(inactive_.begin(), inactive_.end(), [&](const ObjectFile& f) { return f.label == entry.first; });
    if (old != inactive_.end())
    {
      ObjectFile revived = *old;
      inactive_.erase(old);
      update_file(revived, *entry.second, frame);
      next_active.push_back(revived);
    }
    else
    {
      next_active.push_back(make_file(*entry.second, frame, entry.first));
    }
  }
  std::sort(next_active.begin(), next_active.end(),
            [](const ObjectFile& a, const ObjectFile& b) { return a.label < b.label; });
  active_ = std::move(next_active);
}

void ObjectFileStore::update(const std::vector<Cluster>& clusters, int frame)
{
  events_.clear();
  frame_ = frame;
  if (config_.belief.enabled)
  {
    // Inactive files too: what a file knew keeps going stale while it is unseen.
    for (auto& file : active_)
    {
      file.belief.advance(config_.belief, frame);
    }
    for (auto& file : inactive_)
    {
      file.belief.advance(config_.belief, frame);
    }
  }
  if (config_.identity_from_clusters)
  {
    update_by_identity(clusters, frame);
    return;
  }
  if (config_.rule == Rule::Thesis)
  {
    update_thesis(clusters, frame);
    return;
  }
  const int nf = static_cast<int>(active_.size());
  const int nc = static_cast<int>(clusters.size());
  const double radius = config_.correspondence_radius;

  std::vector<int> file_to_cluster(nf, -1);
  std::vector<int> cluster_to_file(nc, -1);

  // Greedy nearest-first assignment within 2× the correspondence radius
  // (thesis §7.2.3: accept within threshold, minimize summed errors for the
  // rest). All candidate pairs are sorted by distance and assigned closest
  // first — an approximation of the global minimum that is cheap and
  // deterministic given the small number of files and clusters.
  struct Pair
  {
    double cost;
    int file;
    int cluster;
  };
  std::vector<Pair> pairs;
  for (int f = 0; f < nf; ++f)
  {
    for (int c = 0; c < nc; ++c)
    {
      const cv::Point2d predicted = expected_centroid(active_[f], config_.motion_prediction, 1);
      const double d = cv::norm(predicted - cv::Point2d(clusters[c].centroid.x, clusters[c].centroid.y));
      if (d >= 2.0 * radius) // position gate: too far to be the same object
      {
        continue;
      }
      // Appearance folds into the cost (not the gate): a colour mismatch pushes a
      // spatially plausible but wrong-looking cluster down the assignment order,
      // so crossing objects of different colour keep their labels.
      double cost = d;
      if (config_.appearance_matching)
      {
        cost += config_.appearance_weight * cv::norm(active_[f].appearance - clusters[c].appearance);
      }
      pairs.push_back({cost, f, c});
    }
  }
  std::sort(pairs.begin(), pairs.end(),
            [](const Pair& a, const Pair& b)
            {
              if (a.cost != b.cost)
                return a.cost < b.cost;
              if (a.file != b.file)
                return a.file < b.file;
              return a.cluster < b.cluster;
            });
  for (const auto& p : pairs)
  {
    if (file_to_cluster[p.file] == -1 && cluster_to_file[p.cluster] == -1)
    {
      file_to_cluster[p.file] = p.cluster;
      cluster_to_file[p.cluster] = p.file;
    }
  }

  std::vector<ObjectFile> next_active;
  next_active.reserve(active_.size() + clusters.size());

  // Matched files carry over updated; unmatched active files go inactive.
  for (int f = 0; f < nf; ++f)
  {
    if (file_to_cluster[f] != -1)
    {
      continue_file(active_[f], clusters[file_to_cluster[f]], frame);
      next_active.push_back(active_[f]);
    }
    else
    {
      active_[f].active = false;
      inactive_.push_back(active_[f]);
    }
  }

  // Unmatched clusters: revive a matching inactive file if one exists,
  // otherwise create a new file.
  for (int c = 0; c < nc; ++c)
  {
    if (cluster_to_file[c] != -1)
    {
      continue;
    }
    const int best =
        config_.persistent_identity ? reidentify(clusters[c], frame) : nearest_inactive(clusters[c], frame);
    if (best != -1)
    {
      ObjectFile revived = inactive_[best];
      inactive_.erase(inactive_.begin() + best);
      update_file(revived, clusters[c], frame);
      note_event(revived, config_.persistent_identity ? Event::Kind::Reidentification : Event::Kind::Revival, frame);
      next_active.push_back(revived);
    }
    else
    {
      next_active.push_back(make_file(clusters[c], frame));
    }
  }

  active_ = std::move(next_active);
  if (config_.persistent_identity)
  {
    merge_duplicates();
  }

  // Age out inactive files unseen for too long — unless memory is persistent.
  if (!config_.persistent_identity)
  {
    inactive_.erase(std::remove_if(inactive_.begin(), inactive_.end(), [&](const ObjectFile& f)
                                   { return frame - f.last_seen_frame > config_.max_inactive_age; }),
                    inactive_.end());
  }
}

void ObjectFileStore::merge_duplicates()
{
  std::vector<bool> dropped(active_.size(), false);
  for (size_t i = 0; i < active_.size(); ++i)
  {
    for (size_t j = i + 1; j < active_.size() && !dropped[i]; ++j)
    {
      const ObjectFile& a = active_[i];
      const ObjectFile& b = active_[j];
      if (dropped[j] || cv::norm(a.appearance) == 0.0 || cv::norm(b.appearance) == 0.0)
      {
        continue; // no descriptor to judge by
      }
      const double inter = (a.bbox & b.bbox).area();
      const double smaller = std::min(a.bbox.area(), b.bbox.area());
      if (smaller <= 0.0 || inter < 0.5 * smaller || cv::norm(a.appearance - b.appearance) >= config_.reid_colour_gate)
      {
        continue; // not the same place, or doesn't look the same
      }
      const size_t keep = a.label < b.label ? i : j;
      const size_t drop = keep == i ? j : i;
      absorb(active_[keep], active_[drop]);
      note_event(active_[keep], Event::Kind::DuplicateFold, frame_, active_[drop].label);
      dropped[drop] = true;
    }
  }
  std::vector<ObjectFile> merged;
  merged.reserve(active_.size());
  for (size_t i = 0; i < active_.size(); ++i)
  {
    if (!dropped[i])
    {
      merged.push_back(active_[i]);
    }
  }
  active_ = std::move(merged);

  // An inactive look-alike last seen within the correspondence radius of an
  // active file is the same object: fold it in, so a later revival can't flip
  // the object back to the old duplicate's label.
  inactive_.erase(std::remove_if(inactive_.begin(), inactive_.end(),
                                 [&](const ObjectFile& f)
                                 {
                                   if (cv::norm(f.appearance) == 0.0)
                                   {
                                     return false;
                                   }
                                   for (auto& a : active_)
                                   {
                                     const bool alike =
                                         cv::norm(a.appearance) > 0.0 &&
                                         cv::norm(a.appearance - f.appearance) < config_.reid_colour_gate;
                                     const double d = cv::norm(cv::Point2d(a.centroid.x, a.centroid.y) -
                                                               cv::Point2d(f.centroid.x, f.centroid.y));
                                     if (alike && d < config_.correspondence_radius)
                                     {
                                       absorb(a, f);
                                       note_event(a, Event::Kind::DuplicateFold, frame_, f.label);
                                       return true;
                                     }
                                   }
                                   return false;
                                 }),
                  inactive_.end());
}

int ObjectFileStore::nearest_inactive(const Cluster& cluster, int frame) const
{
  int best = -1;
  double best_dist = config_.correspondence_radius;
  for (int i = 0; i < static_cast<int>(inactive_.size()); ++i)
  {
    // Extrapolate the inactive file forward over the frames it was gone, so an
    // object that kept moving while occluded is revived at where it should be.
    const int gone = std::max(1, frame - inactive_[i].last_seen_frame);
    const cv::Point2d predicted = expected_centroid(inactive_[i], config_.motion_prediction, gone);
    const double d = cv::norm(predicted - cv::Point2d(cluster.centroid.x, cluster.centroid.y));
    if (d < best_dist)
    {
      best_dist = d;
      best = i;
    }
  }
  return best;
}

int ObjectFileStore::reidentify(const Cluster& cluster, int frame) const
{
  int best = -1;
  double best_cost = std::numeric_limits<double>::max();
  for (int i = 0; i < static_cast<int>(inactive_.size()); ++i)
  {
    const ObjectFile& file = inactive_[i];
    const int gone = std::max(1, frame - file.last_seen_frame);
    const cv::Point2d predicted = expected_centroid(file, config_.motion_prediction, gone);
    const double d = cv::norm(predicted - cv::Point2d(cluster.centroid.x, cluster.centroid.y));
    // Appearance rules only when both sides carry a descriptor (a cluster
    // segmented without its frame has none); otherwise the position gate alone.
    const bool compare_look = cv::norm(file.appearance) > 0.0 && cv::norm(cluster.appearance) > 0.0;
    const double colour = compare_look ? cv::norm(file.appearance - cluster.appearance) : 0.0;
    if (compare_look && colour >= config_.reid_colour_veto)
    {
      continue; // looks different: a different object, however close
    }
    // Where it could be by now: the gate widens with the time it was unseen.
    const double gate = config_.correspondence_radius + config_.gate_growth * cv::norm(file.velocity()) * gone;
    const bool look_alike = compare_look && colour < config_.reid_colour_gate;
    if (d >= gate && !look_alike)
    {
      continue;
    }
    const double cost = d + config_.appearance_weight * colour;
    if (cost < best_cost)
    {
      best_cost = cost;
      best = i;
    }
  }
  return best;
}

void ObjectFileStore::mark_selected(int label, int frame)
{
  if (ObjectFile* file = find_active(label))
  {
    file->last_selected_frame = frame;
    file->selection_count += 1;
  }
}

void ObjectFileStore::record_inspection(int label)
{
  if (ObjectFile* file = find_active(label))
  {
    file->labels.add_inspection();
  }
}

void ObjectFileStore::add_label_vote(int label, const std::string& class_label, float confidence)
{
  if (class_label.empty())
  {
    return;
  }
  if (ObjectFile* file = find_active(label))
  {
    file->labels.add_vote(class_label, confidence);
  }
}

bool ObjectFileStore::record_result(int label, const std::string& class_label, float confidence, int version)
{
  ObjectFile* file = find_active(label);
  if (file == nullptr)
  {
    return false;
  }
  if (version >= 0 && version != file->version)
  {
    ++stale_results_;
    return false;
  }
  file->labels.add_inspection();
  if (!class_label.empty())
  {
    file->labels.add_vote(class_label, confidence);
  }
  if (config_.belief.enabled)
  {
    file->belief.observe(config_.belief, class_label, confidence);
  }
  return true;
}

void ObjectFileStore::add_value(int label, float amount)
{
  if (ObjectFile* file = find_active(label))
  {
    file->value += amount;
  }
}

void ObjectFileStore::decay_values(float factor)
{
  for (auto& file : active_)
  {
    file.value *= factor;
  }
  for (auto& file : inactive_)
  {
    file.value *= factor;
  }
}

ObjectFile* ObjectFileStore::find_active(int label)
{
  for (auto& file : active_)
  {
    if (file.label == label)
    {
      return &file;
    }
  }
  return nullptr;
}

void ObjectFileStore::displace(const cv::Point2f& shift)
{
  const cv::Point delta(static_cast<int>(std::lround(shift.x)), static_cast<int>(std::lround(shift.y)));
  auto move = [&](ObjectFile& file)
  {
    file.centroid += delta;
    file.bbox.x += delta.x;
    file.bbox.y += delta.y;
    if (file.centroid_exact.x >= 0.0f)
    {
      file.centroid_exact += shift;
    }
    for (auto& point : file.trajectory)
    {
      point += delta;
    }
  };
  for (auto& file : active_)
  {
    move(file);
  }
  for (auto& file : inactive_)
  {
    move(file);
  }
}

void ObjectFileStore::reset()
{
  active_.clear();
  inactive_.clear();
  events_.clear();
  stale_results_ = 0;
  frame_ = 0;
  next_label_ = 1;
}

} // namespace system
} // namespace attention
