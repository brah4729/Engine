// backend_mediapipe.cpp — real tracker backend: OpenCV camera capture feeding
// MediaPipe's HolisticLandmarker (pose + both hands + face + 52 blendshapes).
//
// Only compiled when VT_BACKEND_MEDIAPIPE is defined (see core/build.rs).
// Without the flag this translation unit is intentionally empty so the default
// dependency-free build is unaffected.
#ifdef VT_BACKEND_MEDIAPIPE

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "mediapipe/framework/formats/image.h"
#include "mediapipe/framework/formats/image_frame.h"
#include "mediapipe/tasks/cc/components/containers/category.h"
#include "mediapipe/tasks/cc/components/containers/landmark.h"
#include "mediapipe/tasks/cc/core/base_options.h"
#include "mediapipe/tasks/cc/vision/holistic_landmarker/holistic_landmarker.h"

#include "backend.h"
#include "vt_tracker.h"

namespace vt {
namespace {

namespace mp = ::mediapipe;
namespace mpv = ::mediapipe::tasks::vision::holistic_landmarker;
namespace mpcore = ::mediapipe::tasks::vision::core;
using mp::tasks::components::containers::Category;
using mp::tasks::components::containers::NormalizedLandmark;
using mp::tasks::components::containers::NormalizedLandmarks;

constexpr const char* kDefaultModelPath = "models/holistic_landmarker.task";

std::string env_or(const char* name, const char* fallback) {
  const char* value = std::getenv(name);
  return (value && *value) ? std::string(value) : std::string(fallback);
}

float clamp01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }

// MediaPipe normalized landmarks already use the convention the Rust solver's
// Projector unprojects: x right, y down, both in [0,1] across the camera frame;
// z in roughly width-normalized units, negative = closer to the camera.
vt_landmark to_vt(const NormalizedLandmark& lm) {
  vt_landmark out;
  out.x = lm.x;
  out.y = lm.y;
  out.z = lm.z;
  // Pose landmarks carry visibility/presence scores; hand and face landmarks
  // usually do not. The solver rejects anything whose max(visibility, presence)
  // is below 0.1, so an unset score must mean "present", not "absent".
  out.visibility = lm.visibility.has_value() ? clamp01(*lm.visibility) : 1.0f;
  out.presence = lm.presence.has_value() ? clamp01(*lm.presence) : 1.0f;
  return out;
}

// Copies up to `count` landmarks into `dst`. The caller zeroes `dst` first, so
// slots beyond the detected count stay empty and never carry stale data.
void copy_landmarks(const NormalizedLandmarks& src, vt_landmark* dst, int count) {
  const size_t n = std::min(src.landmarks.size(), static_cast<size_t>(count));
  for (size_t i = 0; i < n; ++i) dst[i] = to_vt(src.landmarks[i]);
}

}  // namespace

class MediaPipeBackend : public Backend {
 public:
  const char* name() const override { return "mediapipe"; }

  bool start(int camera_index, int width, int height, int fps) override {
    stop();

    int open_width = width > 0 ? width : 1280;
    int open_height = height > 0 ? height : 720;
    const int open_fps = fps > 0 ? fps : 60;

    bool opened = false;
#if defined(__linux__)
    opened = capture_.open(camera_index, cv::CAP_V4L2);
#endif
    if (!opened) opened = capture_.open(camera_index, cv::CAP_ANY);
    if (!opened) {
      std::fprintf(stderr, "[vt] mediapipe backend: cannot open camera %d\n", camera_index);
      return false;
    }
    capture_.set(cv::CAP_PROP_FRAME_WIDTH, open_width);
    capture_.set(cv::CAP_PROP_FRAME_HEIGHT, open_height);
    capture_.set(cv::CAP_PROP_FPS, open_fps);

    auto options = std::make_unique<mpv::HolisticLandmarkerOptions>();
    options->base_options.model_asset_path = env_or("VT_HOLISTIC_MODEL", kDefaultModelPath);
    options->running_mode = mpcore::RunningMode::VIDEO;
    options->output_face_blendshapes = true;
    options->output_pose_segmentation_masks = false;
    options->min_face_detection_confidence = 0.5f;
    options->min_pose_detection_confidence = 0.5f;
    options->min_pose_presence_confidence = 0.5f;
    options->min_hand_landmarks_confidence = 0.5f;

    absl::StatusOr<std::unique_ptr<mpv::HolisticLandmarker>> created =
        mpv::HolisticLandmarker::Create(std::move(options));
    if (!created.ok()) {
      std::fprintf(stderr, "[vt] mediapipe backend: HolisticLandmarker::Create failed: %s\n",
                   created.status().ToString().c_str());
      capture_.release();
      return false;
    }
    landmarker_ = std::move(*created);
    last_timestamp_ms_ = 0;
    running_ = true;
    return true;
  }

  void stop() override {
    running_ = false;
    if (capture_.isOpened()) capture_.release();
    if (landmarker_) {
      (void)landmarker_->Close();
      landmarker_.reset();
    }
    bgr_.release();
    rgb_.release();
    rgb_frame_.reset();
  }

  bool running() const override { return running_; }

  std::vector<vt_camera_info> cameras() const override {
    std::vector<vt_camera_info> out;
    for (int i = 0; i < VT_MAX_CAMERAS; ++i) {
      cv::VideoCapture probe;
      if (!probe.open(i, cv::CAP_ANY)) continue;
      probe.release();
      vt_camera_info cam{};
      cam.index = i;
      std::snprintf(cam.name, sizeof(cam.name), "Camera %d", i);
      std::snprintf(cam.backend, sizeof(cam.backend), "%s", "mediapipe");
      out.push_back(cam);
    }
    return out;
  }

  void produce(vt_frame* out, double elapsed_ms) override {
    if (!out || !running_ || !landmarker_ || !capture_.isOpened()) return;
    try {
      produce_frame(out, elapsed_ms);
    } catch (const cv::Exception& e) {
      std::fprintf(stderr, "[vt] mediapipe backend: capture error: %s\n", e.what());
    }
  }

 private:
  void produce_frame(vt_frame* out, double elapsed_ms) {
    if (!capture_.read(bgr_) || bgr_.empty()) return;

    if (rgb_.cols != bgr_.cols || rgb_.rows != bgr_.rows || rgb_.type() != CV_8UC3) {
      rgb_.create(bgr_.rows, bgr_.cols, CV_8UC3);
    }
    cv::cvtColor(bgr_, rgb_, cv::COLOR_BGR2RGB);

    const int w = rgb_.cols;
    const int h = rgb_.rows;

    if (!rgb_frame_ || rgb_frame_->Width() != w || rgb_frame_->Height() != h) {
      rgb_frame_ = std::make_shared<mp::ImageFrame>(mp::ImageFormat::SRGB, w, h);
    }
    uint8_t* dst = rgb_frame_->MutablePixelData();
    const int step = rgb_frame_->WidthStep();
    const size_t row_bytes = static_cast<size_t>(w) * 3u;
    for (int y = 0; y < h; ++y) {
      std::memcpy(dst + static_cast<size_t>(y) * static_cast<size_t>(step), rgb_.ptr(y), row_bytes);
    }

    // VIDEO mode requires strictly increasing timestamps; the capture loop's
    // steady-clock elapsed_ms is already monotonic, but two frames can round to
    // the same millisecond.
    int64_t timestamp_ms = static_cast<int64_t>(elapsed_ms);
    if (timestamp_ms <= last_timestamp_ms_) timestamp_ms = last_timestamp_ms_ + 1;
    last_timestamp_ms_ = timestamp_ms;

    mp::Image image(rgb_frame_);
    absl::StatusOr<mpv::HolisticLandmarkerResult> status =
        landmarker_->DetectForVideo(image, timestamp_ms);
    if (!status.ok()) {
      std::fprintf(stderr, "[vt] mediapipe backend: DetectForVideo failed: %s\n",
                   status.status().ToString().c_str());
      return;
    }
    const mpv::HolisticLandmarkerResult& result = *status;

    // tracker.cpp hands produce() a zeroed frame; still clear the landmark
    // slots explicitly so a dropped detection can never leak stale data.
    std::memset(out->pose, 0, sizeof(out->pose));
    std::memset(out->left_hand, 0, sizeof(out->left_hand));
    std::memset(out->right_hand, 0, sizeof(out->right_hand));
    std::memset(out->face, 0, sizeof(out->face));
    std::memset(out->blendshapes, 0, sizeof(out->blendshapes));

    copy_landmarks(result.pose_landmarks, out->pose, VT_POSE_COUNT);
    copy_landmarks(result.left_hand_landmarks, out->left_hand, VT_HAND_COUNT);
    copy_landmarks(result.right_hand_landmarks, out->right_hand, VT_HAND_COUNT);
    copy_landmarks(result.face_landmarks, out->face, VT_FACE_COUNT);

    if (result.face_blendshapes.has_value()) {
      const std::vector<Category>& categories = *result.face_blendshapes;
      for (size_t i = 0; i < categories.size(); ++i) {
        const Category& category = categories[i];
        const int idx = (category.index >= 0 && category.index < VT_BLENDSHAPE_COUNT)
                            ? category.index
                            : static_cast<int>(i);
        if (idx >= 0 && idx < VT_BLENDSHAPE_COUNT) out->blendshapes[idx] = category.score;
      }
    }

    const bool detected =
        result.pose_landmarks.landmarks.size() >= static_cast<size_t>(VT_POSE_COUNT) ||
        !result.face_landmarks.landmarks.empty() ||
        !result.left_hand_landmarks.landmarks.empty() ||
        !result.right_hand_landmarks.landmarks.empty();

    out->image_width = w;
    out->image_height = h;
    out->valid = detected ? 1 : 0;
  }

  cv::VideoCapture capture_;
  std::unique_ptr<mpv::HolisticLandmarker> landmarker_;
  cv::Mat bgr_;
  cv::Mat rgb_;
  std::shared_ptr<mp::ImageFrame> rgb_frame_;
  int64_t last_timestamp_ms_ = 0;
  bool running_ = false;
};

Backend* create_backend() { return new MediaPipeBackend(); }

}  // namespace vt

#endif  // VT_BACKEND_MEDIAPIPE
