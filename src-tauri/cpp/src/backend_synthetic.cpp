// backend_synthetic.cpp — dependency-free procedural tracker.
//
// Generates a full 33-point pose + 2x21 hand + 478 face landmark stream and 52
// blendshape scores that follow MediaPipe's topology and normalized-image
// coordinate convention. It is deterministic (same seed -> same motion) and
// exercises every downstream stage (Rust solver -> VRM -> renderer) without a
// camera, which is what CI and machines without OpenCV use.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "backend.h"
#include "vt_tracker.h"

namespace vt {
namespace {

constexpr float kPi = 3.14159265358979323846f;

float wrap_angle(float a) {
  while (a > kPi) a -= 2.0f * kPi;
  while (a < -kPi) a += 2.0f * kPi;
  return a;
}

// A tiny joint hierarchy: each joint has a parent index and a rest offset in
// avatar space (Y-up, +Z toward viewer, +X = character's left).
struct SynthJoint {
  int parent;
  Vec3 rest;   // offset from parent in avatar space
  Vec3 angles; // animated euler angles (applied in parent's frame)
  Vec3 pos;    // computed world position
};

struct Rig {
  enum {
    kPelvis, kSpine, kChest, kNeck, kHead,
    kLShoulder, kLElbow, kLWrist,
    kRShoulder, kRElbow, kRWrist,
    kLHip, kLKnee, kLAnkle,
    kRHip, kRKnee, kRAnkle,
    kJointCount
  };
  SynthJoint joints[kJointCount];

  Rig() {
    struct Def { int parent; Vec3 rest; };
    const Def defs[kJointCount] = {
        {-1, {0.0f, 0.93f, 0.0f}},         // pelvis
        {kPelvis, {0.0f, 0.14f, 0.0f}},    // spine
        {kSpine, {0.0f, 0.17f, 0.0f}},     // chest
        {kChest, {0.0f, 0.13f, 0.0f}},     // neck
        {kNeck, {0.0f, 0.12f, 0.02f}},     // head
        {kChest, {0.15f, 0.06f, 0.0f}},    // left shoulder
        {kLShoulder, {0.27f, 0.0f, 0.0f}}, // left elbow
        {kLElbow, {0.25f, 0.0f, 0.0f}},    // left wrist
        {kChest, {-0.15f, 0.06f, 0.0f}},   // right shoulder
        {kRShoulder, {-0.27f, 0.0f, 0.0f}},// right elbow
        {kRElbow, {-0.25f, 0.0f, 0.0f}},   // right wrist
        {kPelvis, {0.10f, -0.06f, 0.0f}},  // left hip
        {kLHip, {0.0f, -0.43f, 0.0f}},     // left knee
        {kLKnee, {0.0f, -0.42f, 0.0f}},    // left ankle
        {kPelvis, {-0.10f, -0.06f, 0.0f}}, // right hip
        {kRHip, {0.0f, -0.43f, 0.0f}},     // right knee
        {kRKnee, {0.0f, -0.42f, 0.0f}},    // right ankle
    };
    for (int i = 0; i < kJointCount; ++i) {
      joints[i].parent = defs[i].parent;
      joints[i].rest = defs[i].rest;
      joints[i].angles = Vec3(0, 0, 0);
      joints[i].pos = Vec3(0, 0, 0);
    }
  }

  // Forward kinematics. Each joint's animated rotation is the rotation of the
  // local frame it defines; a rest offset from parent to child is expressed in
  // the parent's frame, so it is rotated by the parent first, then the
  // grandparent, and so on up to the root.
  void solve(const std::vector<Vec3>& world_rot /* axis-angle per joint */) {
    auto chain = [&](int j, Vec3 v) {
      for (int p = j; p >= 0; p = joints[p].parent) {
        const Vec3& a = world_rot[static_cast<size_t>(p)];
        const float angle = length(a);
        if (angle > 1e-6f) v = rotate_axis(v, a * (1.0f / angle), angle);
      }
      return v;
    };
    for (int i = 0; i < kJointCount; ++i) {
      const int p = joints[i].parent;
      joints[i].pos = p >= 0 ? joints[p].pos + chain(p, joints[i].rest) : joints[i].rest;
    }
  }
};

}  // namespace

class SyntheticBackend : public Backend {
 public:
  const char* name() const override { return "synthetic"; }

  bool start(int camera_index, int width, int height, int fps) override {
    camera_index_ = camera_index;
    width_ = width > 0 ? width : 1280;
    height_ = height > 0 ? height : 720;
    fps_ = fps > 0 ? fps : 60;
    running_ = true;
    started_ms_ = -1.0;
    frame_index_ = 0;
    rng_.seed(seed_);
    return true;
  }

  void stop() override { running_ = false; }

  bool running() const override { return running_; }

  void set_seed(uint32_t seed) { seed_ = seed; rng_.seed(seed); }

  std::vector<vt_camera_info> cameras() const override {
    vt_camera_info cam{};
    cam.index = 0;
    std::snprintf(cam.name, sizeof(cam.name), "%s", "Synthetic demo feed");
    std::snprintf(cam.backend, sizeof(cam.backend), "%s", "synthetic");
    return {cam};
  }

  void produce(vt_frame* out, double elapsed_ms) override {
    if (started_ms_ < 0.0) started_ms_ = elapsed_ms;
    const float t = static_cast<float>((elapsed_ms - started_ms_) / 1000.0);
    ++frame_index_;

    // Deterministic motion: a slow idle sway, a periodic arm wave, a squat and a
    // head nod, all at different rates so the 1EUR filter has something to chew.
    const float sway = std::sin(t * 0.9f);
    const float wave = std::sin(t * 2.4f);
    const float squat = std::sin(t * 1.1f);
    const float nod = std::sin(t * 1.7f);
    const float torso_twist = std::sin(t * 0.6f) * 0.22f;

    std::vector<Vec3> rot(static_cast<size_t>(Rig::kJointCount), Vec3(0, 0, 0));
    auto deg = [](float d) { return d * kPi / 180.0f; };

    rot[Rig::kPelvis] = Vec3(0.0f, torso_twist, sway * deg(2.0f));
    rot[Rig::kSpine] = Vec3(nod * deg(1.5f), torso_twist * 0.5f, -sway * deg(1.5f));
    rot[Rig::kChest] = Vec3(nod * deg(1.0f), torso_twist * 0.5f, 0.0f);
    rot[Rig::kNeck] = Vec3(nod * deg(4.0f), torso_twist * 0.4f, sway * deg(2.0f));
    rot[Rig::kHead] = Vec3(nod * deg(7.0f), std::sin(t * 0.8f) * deg(8.0f), sway * deg(4.0f));

    // Character's left arm: resting at the side with a gentle swing.
    rot[Rig::kLShoulder] = Vec3(0.0f, 0.0f, -deg(70.0f) + sway * deg(6.0f));
    rot[Rig::kLElbow] = Vec3(0.0f, 0.0f, -deg(12.0f));
    rot[Rig::kLWrist] = Vec3(wave * deg(8.0f), 0.0f, 0.0f);

    // Character's right arm: raised and waving.
    rot[Rig::kRShoulder] = Vec3(deg(15.0f) + wave * deg(6.0f), 0.0f, deg(95.0f) + wave * deg(22.0f));
    rot[Rig::kRElbow] = Vec3(0.0f, 0.0f, deg(55.0f) + wave * deg(32.0f));
    rot[Rig::kRWrist] = Vec3(0.0f, 0.0f, wave * deg(20.0f));

    // Legs: slight weight shift + light knee bend, no actual squat translation so
    // the feet stay inside the frame.
    const float knee_bend = deg(8.0f) + (squat * 0.5f + 0.5f) * deg(14.0f);
    rot[Rig::kLHip] = Vec3(knee_bend * 0.4f, 0.0f, -sway * deg(1.5f));
    rot[Rig::kLKnee] = Vec3(-knee_bend, 0.0f, 0.0f);
    rot[Rig::kRHip] = Vec3(knee_bend * 0.4f, 0.0f, -sway * deg(1.5f));
    rot[Rig::kRKnee] = Vec3(-knee_bend, 0.0f, 0.0f);

    Rig rig;
    rig.solve(rot);
    // Small root bob so hips move like a breathing idle.
    const Vec3 bob(0.0f, std::sin(t * 1.6f) * 0.012f, 0.0f);
    for (auto& j : rig.joints) j.pos = j.pos + bob;

    Projector proj;
    proj.aspect = static_cast<float>(width_) / static_cast<float>(height_ > 0 ? height_ : 720);

    const Vec3& P = rig.joints[Rig::kPelvis].pos;
    const Vec3& C = rig.joints[Rig::kChest].pos;
    const Vec3& H = rig.joints[Rig::kHead].pos;

    auto put = [&](int idx, const Vec3& p, float vis = 1.0f) {
      out->pose[idx] = proj.project(p, vis);
    };

    // --- Pose (BlazePose 33) ------------------------------------------------
    put(kPoseLeftHip, rig.joints[Rig::kLHip].pos);
    put(kPoseRightHip, rig.joints[Rig::kRHip].pos);
    put(kPoseLeftKnee, rig.joints[Rig::kLKnee].pos);
    put(kPoseRightKnee, rig.joints[Rig::kRKnee].pos);
    put(kPoseLeftAnkle, rig.joints[Rig::kLAnkle].pos);
    put(kPoseRightAnkle, rig.joints[Rig::kRAnkle].pos);
    put(kPoseLeftHeel, rig.joints[Rig::kLAnkle].pos + Vec3(0.0f, -0.04f, -0.04f));
    put(kPoseRightHeel, rig.joints[Rig::kRAnkle].pos + Vec3(0.0f, -0.04f, -0.04f));
    put(kPoseLeftFootIndex, rig.joints[Rig::kLAnkle].pos + Vec3(0.0f, -0.06f, 0.14f));
    put(kPoseRightFootIndex, rig.joints[Rig::kRAnkle].pos + Vec3(0.0f, -0.06f, 0.14f));

    put(kPoseLeftShoulder, rig.joints[Rig::kLShoulder].pos);
    put(kPoseRightShoulder, rig.joints[Rig::kRShoulder].pos);
    put(kPoseLeftElbow, rig.joints[Rig::kLElbow].pos);
    put(kPoseRightElbow, rig.joints[Rig::kRElbow].pos);
    put(kPoseLeftWrist, rig.joints[Rig::kLWrist].pos);
    put(kPoseRightWrist, rig.joints[Rig::kRWrist].pos);

    // Head cluster: eyes, ears and mouth corners around the head centre.
    const Vec3 head_up = rotate_axis(Vec3(0, 1, 0), Vec3(1, 0, 0), rot[Rig::kHead].x);
    const Vec3 head_right = rotate_axis(Vec3(1, 0, 0), Vec3(1, 0, 0), rot[Rig::kHead].x);
    const Vec3 face_center = H + Vec3(0.0f, 0.06f, 0.06f);
    put(kPoseNose, face_center + Vec3(0.0f, 0.0f, 0.10f));
    put(kPoseLeftEyeInner, face_center + Vec3(0.032f, 0.045f, 0.035f));
    put(kPoseLeftEye, face_center + Vec3(0.048f, 0.048f, 0.02f));
    put(kPoseLeftEyeOuter, face_center + Vec3(0.064f, 0.045f, 0.0f));
    put(kPoseRightEyeInner, face_center + Vec3(-0.032f, 0.045f, 0.035f));
    put(kPoseRightEye, face_center + Vec3(-0.048f, 0.048f, 0.02f));
    put(kPoseRightEyeOuter, face_center + Vec3(-0.064f, 0.045f, 0.0f));
    put(kPoseLeftEar, H + Vec3(0.085f, 0.03f, -0.01f));
    put(kPoseRightEar, H + Vec3(-0.085f, 0.03f, -0.01f));
    put(kPoseMouthLeft, face_center + Vec3(0.03f, -0.055f, 0.05f));
    put(kPoseMouthRight, face_center + Vec3(-0.03f, -0.055f, 0.05f));
    (void)head_up;
    (void)head_right;

    // Fingers on the pose (left hand, index only; MediaPipe gives 3 coarse tips).
    put(kPoseLeftThumb, rig.joints[Rig::kLWrist].pos + Vec3(0.03f, -0.03f, 0.06f));
    put(kPoseLeftIndex, rig.joints[Rig::kLWrist].pos + Vec3(0.05f, -0.06f, 0.07f));
    put(kPoseLeftPinky, rig.joints[Rig::kLWrist].pos + Vec3(-0.03f, -0.06f, 0.04f));
    put(kPoseRightThumb, rig.joints[Rig::kRWrist].pos + Vec3(-0.03f, -0.03f, 0.06f));
    put(kPoseRightIndex, rig.joints[Rig::kRWrist].pos + Vec3(-0.05f, -0.06f, 0.07f));
    put(kPoseRightPinky, rig.joints[Rig::kRWrist].pos + Vec3(0.03f, -0.06f, 0.04f));

    // --- Hands (21 landmarks each, in a wrist-local frame) ------------------
    const float curl = 0.5f + 0.5f * std::sin(t * 1.9f);  // 0 = open, 1 = closed
    auto fill_hand = [&](vt_landmark* dst, const Vec3& wrist, const Vec3& frame_x,
                         float side_sign) {
      // Finger bases sit across the palm along frame_x; fingers extend along
      // +frame_x for side_sign=+1 (left hand, palm facing camera in rest).
      const Vec3 palm_center = wrist + frame_x * (side_sign * 0.055f);
      dst[kHandWrist] = proj.project(wrist);
      dst[kHandThumbCMC] = proj.project(wrist + Vec3(0.022f * side_sign, -0.015f, 0.045f));
      dst[kHandThumbMCP] = proj.project(wrist + Vec3(0.04f * side_sign, -0.03f, 0.075f));
      dst[kHandThumbIP] = proj.project(wrist + Vec3(0.052f * side_sign, -0.045f, 0.1f));
      dst[kHandThumbTip] = proj.project(wrist + Vec3(0.06f * side_sign, -0.055f, 0.115f));

      const float fan[4] = {0.20f, 0.06f, -0.08f, -0.22f};  // per-finger spread
      const float len[4] = {0.075f, 0.085f, 0.078f, 0.062f};
      const float relax = (1.0f - curl) * 0.9f + 0.08f;
      for (int f = 0; f < 4; ++f) {
        const Vec3 dir = normalize(Vec3(side_sign * (1.0f - relax * 0.2f), fan[f],
                                         -relax * 0.55f));
        Vec3 p0 = palm_center + Vec3(0.0f, fan[f] * 0.05f, 0.0f);
        dst[kHandIndexMCP + f * 4 + 0] = proj.project(p0);
        p0 = p0 + dir * len[f];
        dst[kHandIndexMCP + f * 4 + 1] = proj.project(p0);
        p0 = p0 + dir * len[f] * 0.72f;
        dst[kHandIndexMCP + f * 4 + 2] = proj.project(p0);
        p0 = p0 + dir * len[f] * 0.62f;
        dst[kHandIndexMCP + f * 4 + 3] = proj.project(p0);
      }
    };
    fill_hand(out->left_hand, rig.joints[Rig::kLWrist].pos, Vec3(1, 0, 0), 1.0f);
    fill_hand(out->right_hand, rig.joints[Rig::kRWrist].pos, Vec3(-1, 0, 0), -1.0f);

    // --- Face (478 landmarks): a simple ellipsoid shell around the head ------
    for (int i = 0; i < VT_FACE_COUNT; ++i) {
      const float u = static_cast<float>(i % 26) / 25.0f;   // longitude [0,1]
      const float v = static_cast<float>(i / 26) / 18.0f;   // latitude  [0,1]
      const float theta = (u - 0.5f) * 2.0f * kPi;
      const float phi = (v - 0.5f) * kPi;
      const Vec3 dir(std::sin(theta) * std::cos(phi), std::sin(phi),
                     std::cos(theta) * std::cos(phi));
      Vec3 p = H + Vec3(0.0f, 0.05f, 0.02f) + Vec3(dir.x * 0.085f, dir.y * 0.105f, dir.z * 0.095f);
      out->face[i] = proj.project(p, dir.z > -0.2f ? 1.0f : 0.25f);
    }

    // --- Blendshapes ---------------------------------------------------------
    std::fill(std::begin(out->blendshapes), std::end(out->blendshapes), 0.0f);
    const float blink = 0.5f + 0.5f * std::sin(t * 0.55f);
    const float blink_val = blink > 0.96f ? 1.0f : 0.0f;
    out->blendshapes[kEyeBlinkLeft] = blink_val;
    out->blendshapes[kEyeBlinkRight] = blink_val;
    out->blendshapes[kJawOpen] = 0.12f + 0.3f * (0.5f + 0.5f * std::sin(t * 1.3f));
    out->blendshapes[kMouthSmileLeft] = 0.35f + 0.25f * std::sin(t * 0.4f);
    out->blendshapes[kMouthSmileRight] = 0.35f + 0.25f * std::sin(t * 0.4f);
    out->blendshapes[kBrowInnerUp] = 0.2f + 0.15f * std::sin(t * 0.7f);
    out->blendshapes[kEyeWideLeft] = std::max(0.0f, std::sin(t * 1.1f)) * 0.35f;
    out->blendshapes[kEyeWideRight] = out->blendshapes[kEyeWideLeft];

    out->valid = 1;
    out->image_width = width_;
    out->image_height = height_;
  }

 private:
  bool running_ = false;
  int camera_index_ = 0;
  int width_ = 1280;
  int height_ = 720;
  int fps_ = 60;
  double started_ms_ = -1.0;
  uint64_t frame_index_ = 0;
  uint32_t seed_ = 1337;
  std::mt19937 rng_;
};

Backend* create_backend() { return new SyntheticBackend(); }

}  // namespace vt
