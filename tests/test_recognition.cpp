// M13 tests: recognition on attended regions — label memory on object files,
// the Identification behavior (semantic IOR / curiosity), the parameterized
// processor registry, and the timed processor runner; and, at the end, the
// three working together on a stream through the shipped modern profile.

#include "attention/config/config_loader.h"
#include "attention/system/attention_system.h"
#include "attention/system/behavior.h"
#include "attention/system/object_file.h"
#include "attention/system/processor.h"
#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <filesystem>
#include <memory>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

using namespace attention;

namespace
{
system::Cluster cluster_at(int x, int y, float saliency, int size = 100)
{
  system::Cluster c;
  c.centroid = cv::Point(x, y);
  c.bbox = cv::Rect(x - 5, y - 5, 10, 10);
  c.size = size;
  c.mean_saliency = saliency;
  return c;
}

// A deterministic processor for runner tests: one fixed ROI-relative hit.
class FixedHit : public system::Processor
{
 public:
  std::string name() const override { return "fixed-hit"; }

  system::Annotation process(const system::ObjectFile& object, const cv::Mat& roi) const override
  {
    system::Annotation a;
    a.processor = name();
    a.object_label = object.label;
    a.class_label = "widget";
    a.confidence = 0.9f;
    a.detections.push_back({cv::Rect(2, 3, 4, 5), 0.9f, "widget"});
    (void)roi;
    return a;
  }
};

// --- The recognition loop: focus -> processor -> label memory -> next focus ---

struct Disk
{
  const char* colour;
  cv::Scalar bgr;
  cv::Point start;
  cv::Point step; // per frame
  int radius;
};

// Three saturated disks on a dark ground, far apart, each moving 3 px per
// frame: over the streams below further than its own diameter, so a verdict
// that stayed at a place instead of with the object would be found out.
const std::vector<Disk>& disks()
{
  static const std::vector<Disk> all = {
      {"red", cv::Scalar(40, 40, 230), {60, 60}, {3, 0}, 18},
      {"green", cv::Scalar(60, 200, 60), {250, 70}, {0, 3}, 14},
      {"blue", cv::Scalar(240, 110, 70), {160, 185}, {-3, 0}, 10},
  };
  return all;
}

cv::Point centre(const Disk& disk, int frame)
{
  return disk.start + disk.step * frame;
}

cv::Mat disk_frame(int frame)
{
  cv::Mat image(240, 320, CV_8UC3, cv::Scalar(20, 20, 20));
  for (const auto& disk : disks())
  {
    cv::circle(image, centre(disk, frame), disk.radius, disk.bgr, cv::FILLED);
  }
  return image;
}

// The disk whose centre lies in `region` on `frame`; -1 unless it is exactly one.
int disk_in(const cv::Rect& region, int frame)
{
  int found = -1;
  for (size_t d = 0; d < disks().size(); ++d)
  {
    if (region.contains(centre(disks()[d], frame)))
    {
      if (found >= 0)
      {
        return -1;
      }
      found = static_cast<int>(d);
    }
  }
  return found;
}

// A recogniser that answers from the pixels it is handed: the name of the
// region's strongest colour channel, and nothing on a grey region. So a
// verdict can be checked against what was at the place, and a call on the
// wrong region shows. It is registered under a test-only name and built by
// the system from its configuration, like any other processor.
const char* const kColourNamer = "test-colour-namer";

class ColourNamer : public system::Processor
{
 public:
  std::string name() const override { return kColourNamer; }

  system::Annotation process(const system::ObjectFile& object, const cv::Mat& roi) const override
  {
    system::Annotation a;
    a.processor = name();
    a.object_label = object.label;
    if (roi.empty() || roi.channels() != 3)
    {
      return a;
    }
    const cv::Scalar mean = cv::mean(roi); // B, G, R
    const int strongest = static_cast<int>(std::max_element(mean.val, mean.val + 3) - mean.val);
    if (mean[strongest] - *std::min_element(mean.val, mean.val + 3) < 8.0)
    {
      return a; // grey: inspected, nothing recognised
    }
    static const char* const names[] = {"blue", "green", "red"};
    a.class_label = names[strongest];
    a.confidence = 0.9f;
    return a;
  }
};

struct LoopRun
{
  std::vector<int> focus;                // the object file in focus on each frame, -1 for none
  std::vector<system::Annotation> calls; // every processor call, in order
  std::vector<system::ObjectFile> files; // the active files after the last frame
  long long counted_calls = 0;           // what the system's own accounting says
};

// The second stage of configs/attend.yaml (the modern track's attend profile)
// over the disk stream, with `behavior` choosing the focus and the colour
// namer as the only processor. What the tests below count on is written out
// here instead of left to the defaults: a dwell of three frames, one processor
// call per visit and every three frames of a held focus, two votes to settle.
LoopRun run_loop(const std::string& behavior, int frames)
{
  system::ProcessorRegistry::instance().add(kColourNamer,
                                            [](const std::string&) { return std::make_unique<ColourNamer>(); });
  const auto profile =
      config::ConfigLoader::load((std::filesystem::path(ATTENTION_SOURCE_DIR) / "configs" / "attend.yaml").string());
  system::AttentionSystem::Config config;
  system::AttentionSystem::apply_config_yaml(profile.attention_system_yaml, config);
  const std::string loop = std::string("behavior: ") + behavior +
                           "\n"
                           "identification: {min_votes: 2, confidence: 0.5, dwell_frames: 3}\n"
                           "processors: [" +
                           kColourNamer +
                           "]\n"
                           "process_cadence: dwell\n"
                           "process_repeat_frames: 3\n";
  system::AttentionSystem::apply_config_yaml(loop, config);
  config.pipeline = profile.pipeline;

  system::AttentionSystem sys(config);
  sys.reset();
  LoopRun run;
  for (int f = 0; f < frames; ++f)
  {
    sys.process_frame(disk_frame(f));
    run.focus.push_back(sys.current_focus() != nullptr ? sys.current_focus()->label : -1);
  }
  run.calls = sys.annotations();
  run.files = sys.active_files();
  if (sys.processor_stats().count(kColourNamer) > 0)
  {
    run.counted_calls = sys.processor_stats().at(kColourNamer).calls;
  }
  return run;
}

// How many calls landed on each disk (in the order of disks()).
std::vector<int> calls_per_disk(const LoopRun& run)
{
  std::vector<int> calls(disks().size(), 0);
  for (const auto& call : run.calls)
  {
    const int disk = disk_in(call.roi, call.frame);
    if (disk >= 0)
    {
      ++calls[disk];
    }
  }
  return calls;
}
} // namespace

TEST_CASE("label memory: majority vote, confidence, tie-break", "[recognition][labels]")
{
  system::LabelMemory memory;
  CHECK(memory.best_label().empty());
  CHECK(memory.best_confidence() == 0.0f);

  memory.add_vote("person", 0.8f);
  memory.add_vote("person", 0.6f);
  memory.add_vote("car", 0.9f);
  CHECK(memory.best_label() == "person");
  CHECK(memory.best_count() == 2);
  CHECK(memory.best_confidence() == Catch::Approx(0.7f).margin(1e-5));

  system::LabelMemory tie;
  tie.add_vote("a", 0.5f);
  tie.add_vote("b", 0.9f);
  CHECK(tie.best_label() == "b"); // equal counts: higher confidence sum wins
}

TEST_CASE("object-file store accumulates votes and inspections", "[recognition][labels]")
{
  system::ObjectFileStore store;
  store.update({cluster_at(50, 50, 0.5f)}, 0);
  const int label = store.active_files()[0].label;

  store.record_inspection(label);
  store.add_label_vote(label, "person", 0.8f);
  store.add_label_vote(label, "", 0.9f); // empty class = no vote

  const system::ObjectFile* file = store.find_active(label);
  REQUIRE(file != nullptr);
  CHECK(file->labels.inspections == 1);
  CHECK(file->labels.best_label() == "person");
  CHECK(file->labels.best_count() == 1);

  // Label memory survives the inactive -> revived cycle (persistent identity).
  store.update({}, 1);                         // vanishes -> inactive
  store.update({cluster_at(52, 50, 0.5f)}, 2); // reappears nearby -> revived
  const system::ObjectFile* revived = store.find_active(label);
  REQUIRE(revived != nullptr);
  CHECK(revived->labels.best_label() == "person");
}

TEST_CASE("Identification prefers the unknown, drops the identified", "[recognition][behavior]")
{
  system::ObjectFileStore store;
  store.update({cluster_at(20, 20, 0.9f), cluster_at(100, 100, 0.5f)}, 0);
  const int first = store.active_files()[0].label;
  const int second = store.active_files()[1].label;

  system::Identification::Params params;
  params.min_votes = 1;
  params.confidence = 0.5f;
  params.max_inspections = 2;
  params.dwell_frames = 1;
  system::Identification behavior(params);

  // Both unknown: the more salient one leads.
  const system::ObjectFile* focus = behavior.select_focus(store, 0);
  REQUIRE(focus != nullptr);
  CHECK(focus->label == first);

  // Confidently labeling it makes it settled — curiosity moves on.
  store.record_inspection(first);
  store.add_label_vote(first, "person", 0.9f);
  CHECK(behavior.is_settled(*store.find_active(first)));
  focus = behavior.select_focus(store, 1);
  REQUIRE(focus != nullptr);
  CHECK(focus->label == second);

  // Fruitless inspections eventually settle an object too (give-up, no
  // perseveration on unlabelable objects).
  store.record_inspection(second);
  store.record_inspection(second);
  CHECK(behavior.is_settled(*store.find_active(second)));

  // Everything settled: the behavior still produces a focus (background
  // rotation, exploration-style) rather than starving.
  CHECK(behavior.select_focus(store, 2) != nullptr);
}

TEST_CASE("processor registry parses name:config specs", "[recognition][processor]")
{
  auto probe = system::create_processor("roi-probe");
  REQUIRE(probe != nullptr);
  CHECK(probe->name() == "roi-probe");

  // Unknown names throw with the available list.
  CHECK_THROWS_AS(system::create_processor("no-such-processor"), std::runtime_error);

  // A config string reaches the factory: dnn-classify fails fast on a missing
  // model file (with the fetch hint), proving the spec was parsed and used.
  CHECK_THROWS_WITH(system::create_processor("dnn-classify:/nonexistent/model.onnx:labels.txt"),
                    Catch::Matchers::ContainsSubstring("fetch_models"));
}

TEST_CASE("run_processor fills accounting and maps detections to image coordinates", "[recognition][processor]")
{
  system::ObjectFile object;
  object.label = 7;
  cv::Mat roi(40, 30, CV_8UC3, cv::Scalar(10, 20, 30));

  FixedHit processor;
  const system::Annotation a = system::run_processor(processor, object, roi, cv::Point(100, 200), 5);

  CHECK(a.frame == 5);
  CHECK(a.pixels == 40 * 30);
  CHECK(a.ms >= 0.0);
  REQUIRE(a.detections.size() == 1);
  CHECK(a.detections[0].box == cv::Rect(102, 203, 4, 5)); // ROI-relative + origin
  CHECK(a.class_label == "widget");
}

TEST_CASE("hog-person answers gracefully on arbitrary ROIs", "[recognition][processor]")
{
  auto hog = system::create_processor("hog-person");
  system::ObjectFile object;
  object.label = 3;

  // Empty and tiny ROIs must not crash and must still annotate the object.
  const system::Annotation empty = hog->process(object, cv::Mat());
  CHECK(empty.object_label == 3);
  CHECK(empty.class_label.empty());

  cv::Mat noise(60, 40, CV_8UC3);
  cv::randu(noise, 0, 255);
  const system::Annotation on_noise = hog->process(object, noise);
  CHECK(on_noise.processor == "hog-person");
  CHECK_FALSE(on_noise.label.empty());
}

TEST_CASE("gated cadence: per-dwell fires once per dwell window", "[recognition][system]")
{
  // Drive the AttentionSystem directly with synthetic frames: one bright block
  // on black yields one object; the focus stays on it, so PerDwell must fire
  // once per process_repeat_frames window (a held focus is a *sequence* of
  // attentive computations — otherwise a persistent object could never gather
  // enough label votes to settle) while EveryFrame fires each frame.
  auto make_frame = []()
  {
    cv::Mat image(120, 160, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::rectangle(image, cv::Rect(60, 40, 30, 30), cv::Scalar(255, 255, 255), cv::FILLED);
    return image;
  };

  for (const bool every_frame : {false, true})
  {
    system::AttentionSystem::Config config;
    pipeline::FeatureSpec intensity;
    intensity.type = "intensity";
    config.pipeline.features = {intensity};
    config.processors = {"roi-probe"};
    config.processor_cadence = every_frame ? system::AttentionSystem::ProcessorCadence::EveryFrame
                                           : system::AttentionSystem::ProcessorCadence::PerDwell;
    system::AttentionSystem sys(config);
    sys.reset();
    for (int i = 0; i < 7; ++i)
    {
      sys.process_frame(make_frame());
    }
    const long long calls = sys.processor_stats().count("roi-probe") ? sys.processor_stats().at("roi-probe").calls : 0;
    if (every_frame)
    {
      CHECK(calls >= 6); // once per focused frame
    }
    else
    {
      // 7 frames held on one object with process_repeat_frames = 3: the dwell
      // re-fires at the start of each window (frames 0, 3, 6) — a held focus
      // is a sequence of attentive computations, not a single one (otherwise a
      // persistent object could never gather enough label votes to settle).
      CHECK(calls == 3);
    }
  }
}

// The tests above take the loop's parts one at a time: votes on a store built
// by hand, a behaviour fed by hand, a processor that casts no vote. The two
// below run focus selection, a processor that reads pixels, the label memory
// and the tracker together, on a stream, through the shipped profile.

TEST_CASE("recognition loop: a verdict comes from the region in focus and stays with that object's file",
          "[recognition][system][loop]")
{
  const int frames = 16;
  const LoopRun run = run_loop("identification", frames);
  REQUIRE_FALSE(run.calls.empty());
  CHECK(run.counted_calls == static_cast<long long>(run.calls.size()));

  std::vector<int> file_of(disks().size(), -1); // the object file each disk was first named under
  std::vector<int> calls_on(disks().size(), 0);
  for (const auto& call : run.calls)
  {
    INFO("call on frame " << call.frame << ", object file " << call.object_label << ", region " << call.roi);
    REQUIRE(call.frame >= 0);
    REQUIRE(call.frame < frames);
    // The processor ran on the focus of its frame,
    CHECK(call.object_label == run.focus[call.frame]);
    // on a region that holds one disk, and named the colour of that disk.
    const int disk = disk_in(call.roi, call.frame);
    REQUIRE(disk >= 0);
    CHECK(call.class_label == disks()[disk].colour);
    // One file per disk for the whole stream: the identity the verdicts are
    // filed under is the tracker's, and it held while the disk moved.
    if (file_of[disk] < 0)
    {
      file_of[disk] = call.object_label;
    }
    CHECK(call.object_label == file_of[disk]);
    ++calls_on[disk];
  }

  // After the last frame every disk is 45 px from where it started. Its file
  // is there with it and holds the votes of the calls on it, no more and no
  // other.
  for (size_t d = 0; d < disks().size(); ++d)
  {
    INFO(disks()[d].colour);
    REQUIRE(calls_on[d] > 0);
    const cv::Point now = centre(disks()[d], frames - 1);
    const auto file = std::find_if(run.files.begin(), run.files.end(),
                                   [&](const system::ObjectFile& f) { return f.bbox.contains(now); });
    REQUIRE(file != run.files.end());
    CHECK(file->label == file_of[d]);
    CHECK(file->labels.best_label() == disks()[d].colour);
    CHECK(file->labels.best_count() == calls_on[d]);
    CHECK(file->labels.inspections == calls_on[d]);
    CHECK(file->labels.votes.size() == 1);
  }
  // Nothing but the disks became an object, so nothing else was inspected.
  CHECK(run.files.size() == disks().size());
}

TEST_CASE("recognition loop: identification leaves an object once it is identified, exploration dwells on",
          "[recognition][system][loop]")
{
  // Identification looks at each disk once (calls on frames 0, 3 and 6), then
  // returns for the second vote and drops each disk on the frame it settles
  // (calls on frames 9, 10 and 11): after twelve frames all three are
  // identified, with the six calls that takes. Which disk comes first is left
  // open; two of them are nearly equally salient.
  const int frames = 12;
  const LoopRun identification = run_loop("identification", frames);
  CHECK(calls_per_disk(identification) == std::vector<int>{2, 2, 2});
  CHECK(identification.calls.size() == 6);
  REQUIRE(identification.files.size() == disks().size());
  for (const auto& file : identification.files)
  {
    INFO("object file " << file.label);
    CHECK(file.labels.best_count() == 2);
  }

  // The control: exploration runs the same processor on the same stream and
  // its votes are stored too, but it holds every visit for the full dwell.
  // Its second visits fall on frames 9, 12 and 15, so after twelve frames one
  // disk has two votes and the others one. The twelve frames above are
  // therefore the behaviour's doing, not the stream's.
  const LoopRun exploration = run_loop("exploration", frames);
  std::vector<int> calls = calls_per_disk(exploration);
  std::sort(calls.begin(), calls.end());
  CHECK(calls == std::vector<int>{1, 1, 2});
  CHECK(exploration.calls.size() == 4);
}
