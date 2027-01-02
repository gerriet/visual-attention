// The label posterior on object files (attention_system.belief, opt-in): the
// update is the one the scheduler pilot measured, the store's tracking events
// make a file forget, a result for an outdated file is dropped, and the
// identification behavior comes back to a file whose belief is gone. Where a
// vote counter behaves differently, the same stream is run with it as the
// control, so that each test fails if the posterior stops mattering.

#include "attention/config/config_loader.h"
#include "attention/io/scanpath_writer.h"
#include "attention/io/trace_writer.h"
#include "attention/system/attention_system.h"
#include "attention/system/behavior.h"
#include "attention/system/object_file.h"
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace attention;
using namespace attention::system;
using Catch::Approx;
using Catch::Matchers::ContainsSubstring;

namespace
{
LabelBelief::Params pilot_params(int vocabulary)
{
  LabelBelief::Params params; // the defaults are the pilot's: 0.1, 0.1, 0.02, 0.7
  params.enabled = true;
  params.vocabulary = vocabulary;
  params.event_relaxation.fill(1.0); // the pilot's posterior+reset: every event forgets
  return params;
}

double total(const LabelBelief& belief)
{
  double sum = belief.unseen + belief.none;
  for (const auto& entry : belief.labels)
  {
    sum += entry.second;
  }
  return sum;
}

Cluster cluster_at(int x, int y)
{
  Cluster c;
  c.centroid = cv::Point(x, y);
  c.bbox = cv::Rect(x - 10, y - 10, 20, 20);
  c.size = 400;
  c.mean_saliency = 0.8f;
  return c;
}
} // namespace

TEST_CASE("the label posterior is the one the scheduler pilot measured", "[belief]")
{
  // Reference: eval/recognition_scheduler.py, Posterior(6), the same calls.
  // tick() there is advance() by one frame here.
  const LabelBelief::Params params = pilot_params(6);
  LabelBelief belief;
  belief.advance(params, 0);
  belief.observe(params, "a", 0.8);
  CHECK(belief.probability(params, "a") == Approx(0.790243902439).margin(1e-10));
  CHECK(belief.probability(params, "b") == Approx(0.039512195122).margin(1e-10));
  CHECK(belief.probability_none(params) == Approx(0.012195121951).margin(1e-10));

  belief.advance(params, 1);
  belief.observe(params, "a", 0.6);
  CHECK(belief.probability(params, "a") == Approx(0.964942559966).margin(1e-10));
  CHECK(belief.probability_none(params) == Approx(0.000534444100).margin(1e-10));

  belief.advance(params, 2);
  belief.observe(params, "", 0.0); // nothing found
  CHECK(belief.probability(params, "a") == Approx(0.929869602672).margin(1e-10));
  CHECK(belief.probability(params, "c") == Approx(0.009573223422).margin(1e-10));
  CHECK(belief.probability_none(params) == Approx(0.022264280215).margin(1e-10));

  belief.advance(params, 3);
  belief.observe(params, "b", 0.9);
  CHECK(belief.probability(params, "a") == Approx(0.592516295112).margin(1e-10));
  CHECK(belief.probability(params, "b") == Approx(0.361093472572).margin(1e-10));
  CHECK(belief.probability_none(params) == Approx(0.014293034755).margin(1e-10));
  CHECK(belief.claimed(params).empty()); // two labels in dispute: neither reaches 0.7

  // Three frames in one call are three single steps.
  belief.advance(params, 6);
  CHECK(belief.probability(params, "a") == Approx(0.566492796829).margin(1e-10));
  CHECK(belief.probability(params, "b") == Approx(0.348679487637).margin(1e-10));
  CHECK(belief.probability(params, "f") == Approx(0.016373606392).margin(1e-10));
  CHECK(belief.probability_none(params) == Approx(0.019333289967).margin(1e-10));
  CHECK(total(belief) == Approx(1.0).margin(1e-12));

  // A detector of one class: there is no other label to be mistaken for.
  const LabelBelief::Params one = pilot_params(1);
  LabelBelief person;
  person.advance(one, 0);
  person.observe(one, "person", 0.8);
  CHECK(person.probability(one, "person") == Approx(0.984802431611).margin(1e-10));
  person.advance(one, 1);
  person.observe(one, "", 0.0);
  CHECK(person.probability(one, "person") == Approx(0.866059379217).margin(1e-10));
  CHECK(person.probability_none(one) == Approx(0.133940620783).margin(1e-10));
}

TEST_CASE("weak results do not outvote strong ones", "[belief]")
{
  // BUGS.md SYS-3: the vote counter takes the highest count, so three results
  // at confidence 0.05 beat two at 0.99.
  LabelMemory votes;
  for (int i = 0; i < 3; ++i)
  {
    votes.add_vote("cat", 0.05f);
  }
  votes.add_vote("dog", 0.99f);
  votes.add_vote("dog", 0.99f);
  CHECK(votes.best_label() == "cat"); // the control: this is the defect

  const LabelBelief::Params params = pilot_params(8);
  LabelBelief belief;
  for (int i = 0; i < 3; ++i)
  {
    belief.observe(params, "cat", 0.05);
  }
  belief.observe(params, "dog", 0.99);
  belief.observe(params, "dog", 0.99);
  CHECK(belief.claimed(params) == "dog");
  CHECK(belief.probability(params, "cat") < 0.01);
  // A result its recogniser gives 5% to is evidence against its own label.
  LabelBelief weak;
  weak.observe(params, "cat", 0.05);
  CHECK(weak.probability(params, "cat") < (1.0 - params.null_prior) / params.vocabulary);
}

TEST_CASE("an inspection that finds nothing is evidence", "[belief]")
{
  const LabelBelief::Params params = pilot_params(8);
  LabelBelief belief;
  CHECK_FALSE(belief.settled(params)); // the prior claims nothing
  belief.observe(params, "", 0.0);
  CHECK(belief.probability_none(params) == Approx(0.5));
  CHECK_FALSE(belief.settled(params));
  belief.observe(params, "", 0.0);
  CHECK(belief.probability_none(params) == Approx(0.9));
  CHECK(belief.settled(params));         // settled as "no object here" ...
  CHECK(belief.claimed(params).empty()); // ... which is not a label

  // And it takes a confident label back: twenty negatives contradict one hit.
  LabelBelief hit;
  hit.observe(params, "cat", 0.9);
  REQUIRE(hit.claimed(params) == "cat");
  for (int i = 0; i < 20; ++i)
  {
    hit.observe(params, "", 0.0);
  }
  CHECK(hit.claimed(params).empty());
  CHECK(hit.probability_none(params) > 0.99);
}

TEST_CASE("a belief wears off and can be formed again", "[belief]")
{
  const LabelBelief::Params params = pilot_params(8);
  LabelBelief belief;
  belief.advance(params, 0);
  belief.observe(params, "cat", 0.9);
  belief.observe(params, "cat", 0.9);
  REQUIRE(belief.claimed(params) == "cat");
  const double before = belief.probability(params, "cat");

  // p(t) = prior + (1 - hazard)^t (p - prior): below 0.7 after some frames.
  int frame = 0;
  while (!belief.claimed(params).empty() && frame < 1000)
  {
    belief.advance(params, ++frame);
  }
  const double prior = (1.0 - params.null_prior) / params.vocabulary;
  const int expected = static_cast<int>(std::ceil(std::log((0.7 - prior) / (before - prior)) / std::log(0.98)));
  CHECK(frame == expected);
  CHECK(frame > 5);
  CHECK(frame < 40);
  CHECK(total(belief) == Approx(1.0).margin(1e-12));

  belief.observe(params, "cat", 0.9);
  CHECK(belief.claimed(params) == "cat");

  // A detector of one class: the claim is given up as well, which needs a
  // prior that does not itself meet the claim (0.5 here, not the pilot's 0.1).
  LabelBelief::Params one = pilot_params(1);
  one.null_prior = 0.5;
  LabelBelief person;
  person.advance(one, 0);
  person.observe(one, "person", 0.8);
  CHECK(person.probability(one, "person") == Approx(0.36 / 0.41));
  REQUIRE(person.claimed(one) == "person");
  person.advance(one, 200);
  CHECK(person.claimed(one).empty());
  CHECK(person.probability(one, "person") == Approx(0.5).margin(0.01));

  // Without a hazard nothing is forgotten.
  LabelBelief::Params fixed = params;
  fixed.hazard = 0.0;
  LabelBelief kept;
  kept.advance(fixed, 0);
  kept.observe(fixed, "cat", 0.9);
  const double p = kept.probability(fixed, "cat");
  kept.advance(fixed, 500);
  CHECK(kept.probability(fixed, "cat") == Approx(p));
}

TEST_CASE("the belief stays a distribution whatever arrives", "[belief]")
{
  const LabelBelief::Params params = pilot_params(2);
  LabelBelief belief;
  // More labels than the vocabulary, confidences at both ends, flat contradictions.
  const char* labels[] = {"a", "b", "c", "d", "a", "", "c", "b"};
  const double confidences[] = {1.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0, 1.0};
  for (int i = 0; i < 8; ++i)
  {
    belief.advance(params, i);
    belief.observe(params, labels[i], confidences[i]);
    CAPTURE(i);
    CHECK(total(belief) == Approx(1.0).margin(1e-9));
    CHECK(belief.none >= 0.0);
    CHECK(belief.unseen >= -1e-12);
    for (const auto& entry : belief.labels)
    {
      CHECK(entry.second >= 0.0);
      CHECK(std::isfinite(entry.second));
    }
  }
  CHECK(belief.vocabulary == 4);
  belief.relax(params, 1.0);
  CHECK(belief.labels.empty());
  CHECK(belief.probability_none(params) == Approx(params.null_prior));
}

TEST_CASE("a tracking event makes the file forget and gives it a new version", "[belief][object-file]")
{
  auto run = [](double event_relaxation)
  {
    ObjectFileStore::Config config;
    config.belief = pilot_params(4);
    config.belief.event_relaxation.fill(event_relaxation);
    ObjectFileStore store(config);
    store.update({cluster_at(50, 50)}, 0);
    const int label = store.active_files()[0].label;
    REQUIRE(store.record_result(label, "cat", 0.9f, 0));
    REQUIRE(store.record_result(label, "cat", 0.9f, 0));
    REQUIRE(store.active_files()[0].belief.claimed(config.belief) == "cat");
    CHECK(store.events().empty());

    store.update({}, 1); // unseen for a frame: the file goes inactive
    CHECK(store.active_files().empty());
    store.update({cluster_at(55, 52)}, 2); // something is there again, within the radius
    REQUIRE(store.active_files().size() == 1);
    return store;
  };

  const ObjectFileStore reset = run(1.0);
  const ObjectFile& file = reset.active_files()[0];
  REQUIRE(reset.events().size() == 1);
  CHECK(reset.events()[0].kind == ObjectFileStore::Event::Kind::Revival);
  CHECK(reset.events()[0].label == file.label);
  CHECK(reset.events()[0].frame == 2);
  CHECK(file.version == 1);
  CHECK(file.last_event_frame == 2);
  CHECK(file.belief.claimed(pilot_params(4)).empty());
  CHECK(file.belief.labels.empty());        // at the prior
  CHECK(file.labels.best_label() == "cat"); // the vote counter is untouched: it has no way to forget
  CHECK(file.labels.best_count() == 2);

  // event_relaxation 0: the event is recorded, the belief only wears off, and
  // it did so while the file was inactive too: two frames passed, not one.
  const ObjectFileStore kept = run(0.0);
  CHECK(kept.events().size() == 1);
  CHECK(kept.active_files()[0].version == 1);
  CHECK(kept.active_files()[0].belief.claimed(pilot_params(4)) == "cat");
  const LabelBelief::Params params = pilot_params(4);
  LabelBelief alone;
  alone.advance(params, 0);
  alone.observe(params, "cat", 0.9f);
  alone.observe(params, "cat", 0.9f);
  alone.advance(params, 2);
  CHECK(kept.active_files()[0].belief.probability(params, "cat") ==
        Approx(alone.probability(params, "cat")).margin(1e-12));
}

TEST_CASE("a result for an earlier version of the file is dropped", "[belief][object-file]")
{
  ObjectFileStore::Config config;
  config.belief = pilot_params(4);
  ObjectFileStore store(config);
  store.update({cluster_at(50, 50)}, 0);
  const int label = store.active_files()[0].label;
  const int asked_at = store.active_files()[0].version; // a request goes out for this version
  store.update({}, 1);
  store.update({cluster_at(55, 52)}, 2); // revival: the file may be on another object now
  REQUIRE(store.active_files()[0].version == asked_at + 1);

  CHECK_FALSE(store.record_result(label, "cat", 0.9f, asked_at)); // the answer comes back late
  CHECK(store.stale_results() == 1);
  CHECK(store.active_files()[0].labels.inspections == 0);
  CHECK(store.active_files()[0].labels.votes.empty());
  CHECK(store.active_files()[0].belief.observations == 0);

  CHECK(store.record_result(label, "dog", 0.9f, asked_at + 1)); // a current one is taken
  CHECK(store.record_result(label, "dog", 0.9f));               // and one from a caller without versions
  CHECK(store.active_files()[0].labels.best_count() == 2);
  CHECK(store.stale_results() == 1);
  CHECK_FALSE(store.record_result(999, "dog", 0.9f)); // no such file
}

TEST_CASE("the store keeps no belief unless asked", "[belief][object-file]")
{
  ObjectFileStore store; // default config: vote counter only
  store.update({cluster_at(50, 50)}, 0);
  const int label = store.active_files()[0].label;
  CHECK(store.record_result(label, "cat", 0.9f));
  CHECK(store.record_result(label, "", 0.0f));
  const ObjectFile& file = store.active_files()[0];
  CHECK(file.labels.inspections == 2);
  CHECK(file.labels.best_label() == "cat");
  CHECK(file.belief.vocabulary == 0); // never started
  CHECK(file.belief.labels.empty());
  CHECK(file.belief.frame == -1);
}

namespace
{
// A stream on which the tracker moves a file to another object: object "a" at
// the left and `others` objects to its right; on `swap - 1` the left one is
// gone for a frame, and from `swap` on a different object, "c", stands almost
// where "a" was. Position correspondence revives a's file for it. Every frame
// the object in focus is recognised (always correctly, confidence 0.9).
// Returns, per frame, what the left file is taken to be ("" = nothing claimed).
std::vector<std::string> left_label_over_time(bool posterior, int frames, int swap, int others)
{
  ObjectFileStore::Config config;
  config.belief = pilot_params(4);
  config.belief.enabled = posterior;
  ObjectFileStore store(config);
  Identification::Params params;
  params.belief = config.belief;
  Identification behavior(params);

  std::vector<std::string> left;
  int left_file = -1;
  for (int frame = 0; frame < frames; ++frame)
  {
    std::vector<Cluster> clusters;
    for (int i = 0; i < others; ++i)
    {
      clusters.push_back(cluster_at(250 + 150 * i, 50));
    }
    if (frame < swap - 1)
    {
      clusters.push_back(cluster_at(50, 50));
    }
    else if (frame >= swap)
    {
      clusters.push_back(cluster_at(56, 52));
    }
    store.update(clusters, frame);
    const ObjectFile* focus = behavior.select_focus(store, frame);
    if (focus != nullptr)
    {
      const bool on_left = focus->centroid.x < 100;
      const std::string truth = !on_left ? "b" + std::to_string(focus->centroid.x) : frame < swap ? "a" : "c";
      store.record_result(focus->label, truth, 0.9f, focus->version);
    }
    std::string label;
    for (const auto& file : store.active_files())
    {
      if (file.centroid.x < 100)
      {
        if (left_file == -1)
        {
          left_file = file.label;
        }
        REQUIRE(file.label == left_file); // the tracker never opens a second file there
        label = posterior ? file.belief.claimed(config.belief) : file.labels.best_label();
      }
    }
    left.push_back(label);
  }
  return left;
}
} // namespace

TEST_CASE("identification re-learns a file the tracker moved to another object", "[belief][behavior]")
{
  // Six other objects: a behavior that did not know the left file had to be
  // looked at again would reach it only when its turn among seven came round.
  const int frames = 80;
  const int swap = 50;
  const std::vector<std::string> with_belief = left_label_over_time(true, frames, swap, 6);
  const std::vector<std::string> with_votes = left_label_over_time(false, frames, swap, 6);

  // Before the swap both know the left object.
  CHECK(with_belief[swap - 2] == "a");
  CHECK(with_votes[swap - 2] == "a");

  // The posterior is never wrong about the new object: the revival made the
  // file forget, and the behavior came back to it.
  int first_right = -1;
  for (int frame = swap; frame < frames; ++frame)
  {
    CAPTURE(frame);
    CHECK(with_belief[frame] != "a");
    if (first_right == -1 && with_belief[frame] == "c")
    {
      first_right = frame;
    }
  }
  REQUIRE(first_right != -1);
  CHECK(first_right - swap <= 3);
  CHECK(with_belief[frames - 1] == "c");

  // The control: the vote counter calls the new object "a" until the new votes
  // outnumber the old ones, which takes about as long as the file had been
  // watched before (here most of the rest of the stream).
  int wrong = 0;
  for (int frame = swap; frame < frames; ++frame)
  {
    wrong += with_votes[frame] == "a";
  }
  CHECK(with_votes[swap] == "a");
  CHECK(with_votes[swap + 10] == "a");
  CHECK(wrong >= 15);
}

TEST_CASE("a box that is no continuation of the last one is an event", "[belief][object-file]")
{
  using Kind = ObjectFileStore::Event::Kind;
  const auto boxed = [](int x, int y, int side)
  {
    Cluster c = cluster_at(x, y);
    c.bbox = cv::Rect(x - side / 2, y - side / 2, side, side);
    c.size = side * side;
    return c;
  };
  // A file on a 20 px box at (50, 50) that knows its object, then `next`.
  // Every `next` here is within the correspondence gate: the file continues.
  const auto after = [&](const Cluster& next, const ObjectFileStore::Config& config)
  {
    ObjectFileStore store(config);
    store.update({boxed(50, 50, 20)}, 0);
    const int label = store.active_files()[0].label;
    store.record_result(label, "cat", 0.9f);
    store.record_result(label, "cat", 0.9f);
    store.update({next}, 1);
    REQUIRE(store.active_files().size() == 1);
    REQUIRE(store.active_files()[0].label == label);
    REQUIRE(store.inactive_files().empty());
    return store;
  };
  ObjectFileStore::Config config;
  config.belief.enabled = true; // and the defaults: relaxation by the kind of event
  config.belief.vocabulary = 4;
  const LabelBelief::Params& params = config.belief;
  // What the belief in "cat" is after an event that relaxes by `amount`.
  const auto cat_after = [&](double amount)
  {
    LabelBelief alone;
    alone.advance(params, 0);
    alone.observe(params, "cat", 0.9f);
    alone.observe(params, "cat", 0.9f);
    alone.advance(params, 1);
    alone.relax(params, amount);
    return alone.probability(params, "cat");
  };
  const auto cat = [&](const ObjectFileStore& store)
  { return store.active_files()[0].belief.probability(params, "cat"); };

  SECTION("a box that moves and changes a little is the same object")
  {
    for (const Cluster& next : {boxed(52, 50, 20), boxed(50, 50, 28), boxed(50, 50, 15), boxed(78, 50, 20)})
    {
      const ObjectFileStore store = after(next, config);
      CHECK(store.events().empty());
      CHECK(store.active_files()[0].version == 0);
      CHECK(cat(store) == Approx(cat_after(0.0)).margin(1e-12));
    }
  }
  SECTION("the area more than doubles or halves: clusters united or split")
  {
    for (const Cluster& next : {boxed(50, 50, 29), boxed(50, 50, 14)})
    {
      const ObjectFileStore store = after(next, config);
      REQUIRE(store.events().size() == 1);
      CHECK(store.events()[0].kind == Kind::SizeJump);
      CHECK(store.events()[0].label == store.active_files()[0].label);
      CHECK(store.events()[0].frame == 1);
      CHECK(store.active_files()[0].version == 1);
      // Half of such events are a change of object: half is forgotten.
      CHECK(params.relaxation(Kind::SizeJump) == 0.5);
      CHECK(cat(store) == Approx(cat_after(0.5)).margin(1e-12));
      CHECK(cat(store) < cat_after(0.0) - 0.1);
    }
  }
  SECTION("the centre is more than one and a half box sides away")
  {
    const ObjectFileStore store = after(boxed(85, 50, 20), config);
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::PositionJump);
    CHECK(store.active_files()[0].version == 1);
    CHECK(cat(store) == Approx(cat_after(0.9)).margin(1e-12));
  }
  SECTION("both: one event, and it is the size")
  {
    const ObjectFileStore store = after(boxed(85, 50, 29), config);
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::SizeJump);
    CHECK(store.active_files()[0].version == 1);
  }
  SECTION("a threshold of 0 turns its check off")
  {
    ObjectFileStore::Config off = config;
    off.belief.size_jump = 0.0;
    CHECK(after(boxed(50, 50, 29), off).events().empty());
    REQUIRE(after(boxed(85, 50, 29), off).events().size() == 1); // the position still counts
    CHECK(after(boxed(85, 50, 29), off).events()[0].kind == Kind::PositionJump);
    off.belief.position_jump = 0.0;
    CHECK(after(boxed(85, 50, 29), off).events().empty());
  }
  SECTION("the thresholds are the profile's")
  {
    ObjectFileStore::Config wide = config;
    wide.belief.size_jump = 2.5;
    wide.belief.position_jump = 2.0;
    CHECK(after(boxed(50, 50, 29), wide).events().empty());
    CHECK(after(boxed(85, 50, 20), wide).events().empty());
    CHECK(after(boxed(50, 50, 32), wide).events().size() == 1);
  }
  SECTION("the thesis rule reports it too")
  {
    ObjectFileStore::Config thesis = config;
    thesis.rule = ObjectFileStore::Rule::Thesis;
    const ObjectFileStore store = after(boxed(50, 50, 29), thesis);
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::SizeJump);
  }
  SECTION("without a belief nothing is reported and no version changes")
  {
    const ObjectFileStore store = after(boxed(85, 50, 29), ObjectFileStore::Config{});
    CHECK(store.events().empty());
    CHECK(store.active_files()[0].version == 0);
  }
}

TEST_CASE("every way the tracker changes a file's identity is an event", "[belief][object-file]")
{
  using Kind = ObjectFileStore::Event::Kind;
  const LabelBelief::Params params = pilot_params(4);
  const auto knows_cat = [&](ObjectFileStore& store, int label)
  {
    REQUIRE(store.record_result(label, "cat", 0.9f));
    REQUIRE(store.find_active(label)->belief.claimed(params) == "cat");
  };
  const auto coloured = [](int x, int y, cv::Rect box)
  {
    Cluster c = cluster_at(x, y);
    c.bbox = box;
    c.appearance = cv::Vec3f(60, 60, 230);
    return c;
  };

  SECTION("persistent identity: a look-alike file is folded in")
  {
    ObjectFileStore::Config config;
    config.belief = params;
    config.appearance_matching = true;
    config.persistent_identity = true;
    ObjectFileStore store(config);
    const Cluster whole = coloured(100, 100, cv::Rect(90, 90, 20, 20));
    store.update({whole}, 0);
    const int kept = store.active_files()[0].label;
    knows_cat(store, kept);
    store.update({whole, coloured(100, 117, cv::Rect(95, 112, 10, 10))}, 1);
    REQUIRE(store.active_files().size() == 2);
    const int duplicate =
        store.active_files()[0].label == kept ? store.active_files()[1].label : store.active_files()[0].label;
    CHECK(store.events().empty());
    SECTION("when it has gone inactive")
    {
      store.update({whole}, 2); // the fragment is gone: its file is folded into the whole
    }
    SECTION("when both are active")
    {
      // the fragment drifts onto the object: boxes overlap, the colours match
      // (by less than a box jump, which would be an event of its own)
      store.update({whole, coloured(100, 109, cv::Rect(95, 104, 10, 10))}, 2);
      REQUIRE(store.active_files().size() == 1);
    }
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::DuplicateFold);
    CHECK(store.events()[0].label == kept);
    CHECK(store.events()[0].other == duplicate);
    CHECK(store.find_active(kept)->version == 1);
    CHECK(store.find_active(kept)->belief.claimed(params).empty());
  }

  SECTION("persistent identity: a file is taken up again by its appearance")
  {
    ObjectFileStore::Config config;
    config.belief = params;
    config.appearance_matching = true;
    config.persistent_identity = true;
    ObjectFileStore store(config);
    store.update({coloured(100, 100, cv::Rect(90, 90, 20, 20))}, 0);
    const int label = store.active_files()[0].label;
    knows_cat(store, label);
    store.update({}, 1);
    store.update({coloured(104, 102, cv::Rect(94, 92, 20, 20))}, 2);
    REQUIRE(store.active_files().size() == 1);
    REQUIRE(store.active_files()[0].label == label);
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::Reidentification);
    CHECK(store.events()[0].label == label);
    CHECK(store.active_files()[0].version == 1);
    CHECK(store.active_files()[0].belief.claimed(params).empty());
  }

  const auto featured = [](int x, int y, std::vector<float> features)
  {
    Cluster c = cluster_at(x, y);
    c.bbox = cv::Rect(x - 5, y - 5, 10, 10);
    c.size = 100;
    c.features = std::move(features);
    return c;
  };

  SECTION("thesis rule: an inactive file is taken up again by its features")
  {
    ObjectFileStore::Config config;
    config.belief = params;
    config.rule = ObjectFileStore::Rule::Thesis;
    config.correspondence_radius = 8.0;
    ObjectFileStore store(config);
    store.update({featured(20, 20, {0.9f, 0.1f})}, 0);
    const int label = store.active_files()[0].label;
    knows_cat(store, label);
    store.update({}, 1);
    store.update({featured(120, 90, {0.88f, 0.12f})}, 5); // the same features, somewhere else
    REQUIRE(store.active_files().size() == 1);
    REQUIRE(store.active_files()[0].label == label);
    REQUIRE(store.events().size() == 1);
    CHECK(store.events()[0].kind == Kind::Revival);
    CHECK(store.events()[0].label == label);
    CHECK(store.active_files()[0].version == 1);
    CHECK(store.active_files()[0].belief.claimed(params).empty());
  }

  SECTION("thesis rule: two files merge, and one of them continues")
  {
    ObjectFileStore::Config config;
    config.belief = params;
    config.rule = ObjectFileStore::Rule::Thesis;
    config.correspondence_radius = 8.0;
    ObjectFileStore store(config);
    store.update({featured(20, 20, {0.9f, 0.1f}), featured(34, 20, {0.1f, 0.9f})}, 0);
    REQUIRE(store.active_files().size() == 2);
    const int a =
        store.active_files()[0].centroid.x < 27 ? store.active_files()[0].label : store.active_files()[1].label;
    const int b = store.active_files()[0].label == a ? store.active_files()[1].label : store.active_files()[0].label;
    knows_cat(store, a);

    store.update({featured(27, 20, {0.85f, 0.15f})}, 1); // one cluster where two were
    REQUIRE(store.active_files().size() == 1);
    const int merged = store.active_files()[0].label;
    REQUIRE(merged != a);
    REQUIRE(store.events().size() == 2); // one per predecessor
    CHECK(store.events()[0].kind == Kind::Merge);
    CHECK(store.events()[0].label == merged);
    CHECK(store.events()[0].other == a);
    CHECK(store.events()[1].other == b);
    // What the merged file is told is not what "a" knows.
    CHECK(store.active_files()[0].belief.claimed(params).empty());

    bool continued = false;
    for (int frame = 2; frame <= 6 && !continued; ++frame)
    {
      store.update({featured(27, 20, {0.85f, 0.15f})}, frame);
      REQUIRE(store.active_files().size() == 1);
      if (store.active_files()[0].label == a)
      {
        continued = true;
        REQUIRE(store.events().size() == 1);
        CHECK(store.events()[0].kind == Kind::Merge);
        CHECK(store.events()[0].label == a);
        CHECK(store.events()[0].other == merged);
        CHECK(store.active_files()[0].version == 1);
        // It looks like "a", which is a guess: "a" has to be looked at again.
        CHECK(store.active_files()[0].belief.claimed(params).empty());
      }
      else
      {
        CHECK(store.events().empty());
      }
    }
    CHECK(continued);
  }
}

TEST_CASE("belief, version and events are written only with the posterior", "[belief][interchange]")
{
  namespace fs = std::filesystem;
  const auto read = [](const fs::path& path)
  {
    std::ifstream in(path.string());
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
  };
  // One bright block on black: one object, inspected on every frame by a
  // processor that recognises nothing in it.
  struct Run
  {
    std::string scanpath;
    std::string state;
    std::vector<Annotation> annotations;
  };
  const auto run = [&](bool posterior)
  {
    const fs::path dir = fs::temp_directory_path() / (posterior ? "attention_belief_on" : "attention_belief_off");
    fs::remove_all(dir);
    AttentionSystem::Config config;
    pipeline::FeatureSpec intensity;
    intensity.type = "intensity";
    config.pipeline.features = {intensity};
    config.processors = {"roi-probe"};
    config.processor_cadence = AttentionSystem::ProcessorCadence::EveryFrame;
    config.object_store.belief = pilot_params(1);
    config.object_store.belief.null_prior = 0.5;
    config.object_store.belief.enabled = posterior;
    AttentionSystem sys(config);
    sys.reset();
    io::TraceWriter trace((dir / "trace").string());
    for (int i = 0; i < 5; ++i)
    {
      cv::Mat image(120, 160, CV_8UC3, cv::Scalar(0, 0, 0));
      cv::rectangle(image, cv::Rect(60, 40, 30, 30), cv::Scalar(255, 255, 255), cv::FILLED);
      sys.process_frame(image);
      trace.write_frame(sys);
    }
    trace.finish(sys);
    io::ScanpathWriter::write(sys, (dir / "scanpath.json").string());
    Run result{read(dir / "scanpath.json"), read(dir / "trace" / "frame_0004" / "state.json"), sys.annotations()};
    fs::remove_all(dir);
    return result;
  };

  const Run off = run(false);
  REQUIRE_THAT(off.scanpath, ContainsSubstring("\"inspections\": ")); // the processor did run
  for (const char* field : {"\"belief\"", "\"version\"", "\"events\""})
  {
    CAPTURE(field);
    CHECK_THAT(off.scanpath, !ContainsSubstring(field));
    CHECK_THAT(off.state, !ContainsSubstring(field));
  }

  const Run on = run(true);
  CHECK_THAT(on.state, ContainsSubstring("\"events\": []"));
  CHECK_THAT(on.state, ContainsSubstring("\"version\": 0, \"belief\": {\"claim\": null, \"p\": {}, \"none\": 0.9"));
  CHECK_THAT(on.scanpath, ContainsSubstring("\"version\": 0, \"belief\": {\"claim\": null, \"none\": 0.9"));
  CHECK_THAT(on.scanpath, ContainsSubstring("\"inspections\": ")); // the vote counter is written as before
  // Every request says which version of the file it was made for.
  REQUIRE_FALSE(on.annotations.empty());
  for (const Annotation& annotation : on.annotations)
  {
    CHECK(annotation.object_label >= 0);
    CHECK(annotation.object_version == 0);
  }
  CHECK_THAT(on.scanpath, ContainsSubstring("], \"version\": 0, \"detections\""));
}

TEST_CASE("the belief is a key of the profile", "[belief][provenance]")
{
  AttentionSystem::Config cfg;
  AttentionSystem::apply_config_yaml(
      "behavior: identification\n"
      "identification: {dwell_frames: 2}\n"
      "belief: {model: posterior, vocabulary: 3, null_prior: 0.2, miss_rate: 0.05,\n"
      "  hazard: 0.01, claim: 0.8, reliability: 0.9, event_relaxation: 0.5}\n",
      cfg);
  const LabelBelief::Params& belief = cfg.object_store.belief;
  CHECK(belief.enabled);
  CHECK(belief.vocabulary == 3);
  CHECK(belief.null_prior == 0.2);
  CHECK(belief.miss_rate == 0.05);
  CHECK(belief.hazard == 0.01);
  CHECK(belief.claim == 0.8);
  CHECK(belief.reliability == 0.9);
  // One number is the relaxation of every kind of event.
  for (const double relaxation : belief.event_relaxation)
  {
    CHECK(relaxation == 0.5);
  }
  CHECK(belief.size_jump == 2.0);
  CHECK(belief.position_jump == 1.5);

  // All of it is in the resolved text, and the text loads back to itself.
  const std::string text = AttentionSystem::config_yaml(cfg);
  for (const char* line : {"  belief:\n    model: posterior\n", "    vocabulary: 3\n", "    null_prior: 0.2\n",
                           "    miss_rate: 0.05\n", "    hazard: 0.01\n", "    claim: 0.8\n", "    reliability: 0.9\n",
                           "    size_jump: 2\n", "    position_jump: 1.5\n",
                           "    event_relaxation:\n      merge: 0.5\n      revival: 0.5\n      reidentification: 0.5\n"
                           "      duplicate_fold: 0.5\n      size_jump: 0.5\n      position_jump: 0.5\n"})
  {
    CAPTURE(line);
    CHECK_THAT(text, ContainsSubstring(line));
  }
  // What the vote counter reads is not in it: nothing reads it with a posterior.
  CHECK_THAT(text, !ContainsSubstring("min_votes"));
  CHECK_THAT(text, !ContainsSubstring("max_inspections"));
  CHECK_THAT(text, ContainsSubstring("    dwell_frames: 2\n"));
  const config::ConfigLoader::Config again = config::ConfigLoader::parse(text, "resolved text");
  AttentionSystem::Config reloaded;
  reloaded.pipeline = again.pipeline;
  AttentionSystem::apply_config_yaml(again.attention_system_yaml, reloaded);
  CHECK(AttentionSystem::config_yaml(reloaded) == text);

  // The default is the vote counter, and its text names the model alone.
  const std::string standard = AttentionSystem::config_yaml(AttentionSystem::Config{});
  CHECK_THAT(standard, ContainsSubstring("  belief:\n    model: votes\n"));
  CHECK_THAT(standard, !ContainsSubstring("vocabulary"));
  CHECK_THAT(standard, ContainsSubstring("    min_votes: 2\n"));

  // A key that cannot take effect is refused, with the reason. Each profile
  // is applied to a configuration of its own: a refused one leaves the keys it
  // had already read behind.
  const auto apply = [](const std::string& yaml)
  {
    AttentionSystem::Config fresh;
    AttentionSystem::apply_config_yaml(yaml, fresh);
  };
  CHECK_THROWS_WITH(apply("belief: {hazard: 0.05}\n"), ContainsSubstring("no effect with model: votes"));
  CHECK_THROWS_WITH(apply("belief: {model: votes, claim: 0.9}\n"), ContainsSubstring("no effect with model: votes"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior}\nidentification: {min_votes: 3}\n"),
                    ContainsSubstring("identification.min_votes"));
  CHECK_THROWS_WITH(apply("belief: {model: bayes}\n"), ContainsSubstring("votes, posterior"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, decay: 0.1}\n"), ContainsSubstring("decay"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, claim: 0.4}\n"), ContainsSubstring("claim in (0.5, 1]"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, vocabulary: 0}\n"), ContainsSubstring("vocabulary >= 1"));
  // One label and the pilot's null_prior: the label would be held at the prior.
  CHECK_THROWS_WITH(apply("belief: {model: posterior, vocabulary: 1}\n"),
                    ContainsSubstring("the prior must claim nothing"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, null_prior: 0.8}\n"),
                    ContainsSubstring("the prior must claim nothing"));
  CHECK_NOTHROW(apply("belief: {model: posterior, vocabulary: 1, null_prior: 0.5}\n"));
  CHECK_NOTHROW(apply("belief: {model: votes}\nidentification: {min_votes: 3}\n"));

  // By kind: a kind the map leaves out keeps its default, and the defaults
  // are the measured shares (docs/IDENTITY_CORE.md), not "every event forgets".
  AttentionSystem::Config by_kind;
  AttentionSystem::apply_config_yaml(
      "belief: {model: posterior, size_jump: 3, position_jump: 0,\n"
      "  event_relaxation: {reidentification: 0.3, size_jump: 0}}\n",
      by_kind);
  const LabelBelief::Params& kinds = by_kind.object_store.belief;
  CHECK(kinds.relaxation(TrackingEvent::Merge) == 1.0);
  CHECK(kinds.relaxation(TrackingEvent::Revival) == 0.8);
  CHECK(kinds.relaxation(TrackingEvent::Reidentification) == 0.3);
  CHECK(kinds.relaxation(TrackingEvent::DuplicateFold) == 0.2);
  CHECK(kinds.relaxation(TrackingEvent::SizeJump) == 0.0);
  CHECK(kinds.relaxation(TrackingEvent::PositionJump) == 0.9);
  CHECK(kinds.size_jump == 3.0);
  CHECK(kinds.position_jump == 0.0);
  const std::string kinds_text = AttentionSystem::config_yaml(by_kind);
  CHECK_THAT(kinds_text, ContainsSubstring("      reidentification: 0.3\n"));
  AttentionSystem::Config kinds_again;
  AttentionSystem::apply_config_yaml(config::ConfigLoader::parse(kinds_text, "resolved text").attention_system_yaml,
                                     kinds_again);
  CHECK(AttentionSystem::config_yaml(kinds_again) == kinds_text);
  CHECK_THROWS_WITH(apply("belief: {model: posterior, event_relaxation: {vanished: 1}}\n"),
                    ContainsSubstring("vanished"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, event_relaxation: {revival: 1.5}}\n"),
                    ContainsSubstring("event_relaxation in [0, 1]"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, event_relaxation: [1, 0.5]}\n"),
                    ContainsSubstring("event_relaxation: a number"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, event_relaxation: ~}\n"),
                    ContainsSubstring("event_relaxation: a number"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, size_jump: 1}\n"), ContainsSubstring("size_jump is 0 (off)"));
  CHECK_THROWS_WITH(apply("belief: {model: posterior, position_jump: -1}\n"),
                    ContainsSubstring("size_jump is 0 (off)"));

  // The same when the model was set by an earlier text on the configuration.
  AttentionSystem::Config layered;
  AttentionSystem::apply_config_yaml("belief: {model: posterior}\n", layered);
  CHECK_THROWS_WITH(AttentionSystem::apply_config_yaml("identification: {confidence: 0.9}\n", layered),
                    ContainsSubstring("identification.confidence"));
  CHECK_NOTHROW(AttentionSystem::apply_config_yaml("identification: {dwell_frames: 4}\n", layered));
}

TEST_CASE("a shadow identification reads the belief the main behavior reads", "[belief][behavior]")
{
  // A file whose belief claims a label on one confident result: settled by the
  // posterior, not by the vote counter (two votes needed).
  const LabelBelief::Params params = pilot_params(4);
  ObjectFile file;
  file.belief.observe(params, "cat", 0.95);
  REQUIRE(file.belief.claimed(params) == "cat");
  file.labels.add_inspection();
  file.labels.add_vote("cat", 0.95f);

  const auto shadow_settled = [&](bool posterior)
  {
    AttentionSystem::Config config;
    config.object_store.belief = params;
    config.object_store.belief.enabled = posterior;
    AttentionSystem system(config);
    system.add_shadow_behavior("second", "identification", IorBehavior::Params{});
    const auto* shadow = dynamic_cast<const Identification*>(system.shadow_runs().at(0).behavior.get());
    REQUIRE(shadow != nullptr);
    return shadow->is_settled(file);
  };
  CHECK(shadow_settled(true));
  CHECK_FALSE(shadow_settled(false));
}
