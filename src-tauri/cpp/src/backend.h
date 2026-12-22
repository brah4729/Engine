// Internal backend interface. Exactly one backend is compiled in:
//   VT_BACKEND_SYNTHETIC  — dependency-free procedural motion (default)
//   VT_BACKEND_MEDIAPIPE  — OpenCV capture + MediaPipe HolisticLandmarker
#ifndef VT_BACKEND_H
#define VT_BACKEND_H

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "vt_tracker.h"

namespace vt {

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;
  virtual bool start(int camera_index, int width, int height, int fps) = 0;
  virtual void stop() = 0;
  virtual bool running() const = 0;
  // Fills `out` (already zeroed). Called from the capture thread.
  virtual void produce(vt_frame* out, double elapsed_ms) = 0;
  virtual std::vector<vt_camera_info> cameras() const = 0;
  virtual void set_seed(uint32_t seed) { (void)seed; }
};

// Both implementations live behind this factory; only one symbol exists.
Backend* create_backend();

// Shared helpers -------------------------------------------------------------
struct Vec3 {
  float x = 0, y = 0, z = 0;
  Vec3() = default;
  Vec3(float x_, float y_, float z_) : x(x_), y(y_), z(z_) {}
  Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
};

inline Vec3 cross(const Vec3& a, const Vec3& b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float length(const Vec3& v) { return sqrtf(dot(v, v)); }
inline Vec3 normalize(const Vec3& v) {
  const float l = length(v);
  return l > 1e-6f ? v * (1.0f / l) : Vec3(0, 1, 0);
}

// Rotate v around `axis` (must be normalized) by `angle` radians (Rodrigues).
inline Vec3 rotate_axis(const Vec3& v, const Vec3& axis, float angle) {
  const float c = cosf(angle), s = sinf(angle);
  return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.0f - c));
}

// Camera model used by every backend. Avatar space is Y-up, +Z toward the
// viewer, +X = character's left; the origin is on the ground under the pelvis.
// MediaPipe image space is x-right, y-down, both normalized to [0,1], and z in
// roughly the same units as x (negative = closer to the camera).
//
//   lm.x = origin_x +  dx * focal / aspect
//   lm.y = origin_y - (dy - center_y) * focal
//   lm.z = -dz * focal / aspect
//
// With focal = 0.46 a 1.8 m tall person spans ~0.83 of the frame height.
struct Projector {
  float focal = 0.46f;
  float aspect = 16.0f / 9.0f;  // set to image_width / image_height
  float origin_x = 0.5f;
  float origin_y = 0.56f;
  float center_y = 0.95f;       // world height that lands on origin_y

  vt_landmark project(const Vec3& p, float visibility = 1.0f) const {
    vt_landmark lm;
    lm.x = origin_x + p.x * focal / aspect;
    lm.y = origin_y - (p.y - center_y) * focal;
    lm.z = -p.z * focal / aspect;
    lm.visibility = visibility;
    lm.presence = visibility;
    return lm;
  }
};

// Pose landmark indices (MediaPipe BlazePose 33-point topology).
enum PoseIndex {
  kPoseNose = 0,
  kPoseLeftEyeInner = 1,
  kPoseLeftEye = 2,
  kPoseLeftEyeOuter = 3,
  kPoseRightEyeInner = 4,
  kPoseRightEye = 5,
  kPoseRightEyeOuter = 6,
  kPoseLeftEar = 7,
  kPoseRightEar = 8,
  kPoseMouthLeft = 9,
  kPoseMouthRight = 10,
  kPoseLeftShoulder = 11,
  kPoseRightShoulder = 12,
  kPoseLeftElbow = 13,
  kPoseRightElbow = 14,
  kPoseLeftWrist = 15,
  kPoseRightWrist = 16,
  kPoseLeftPinky = 17,
  kPoseRightPinky = 18,
  kPoseLeftIndex = 19,
  kPoseRightIndex = 20,
  kPoseLeftThumb = 21,
  kPoseRightThumb = 22,
  kPoseLeftHip = 23,
  kPoseRightHip = 24,
  kPoseLeftKnee = 25,
  kPoseRightKnee = 26,
  kPoseLeftAnkle = 27,
  kPoseRightAnkle = 28,
  kPoseLeftHeel = 29,
  kPoseRightHeel = 30,
  kPoseLeftFootIndex = 31,
  kPoseRightFootIndex = 32,
};

// Hand landmark indices (MediaPipe 21-point topology).
enum HandIndex {
  kHandWrist = 0,
  kHandThumbCMC = 1,
  kHandThumbMCP = 2,
  kHandThumbIP = 3,
  kHandThumbTip = 4,
  kHandIndexMCP = 5,
  kHandIndexPIP = 6,
  kHandIndexDIP = 7,
  kHandIndexTip = 8,
  kHandMiddleMCP = 9,
  kHandMiddlePIP = 10,
  kHandMiddleDIP = 11,
  kHandMiddleTip = 12,
  kHandRingMCP = 13,
  kHandRingPIP = 14,
  kHandRingDIP = 15,
  kHandRingTip = 16,
  kHandPinkyMCP = 17,
  kHandPinkyPIP = 18,
  kHandPinkyDIP = 19,
  kHandPinkyTip = 20,
};

// Blendshape indices in MediaPipe's canonical order (all 52).
// Source: mediapipe/tasks/cc/vision/face_landmarker/face_landmarks_detector_graph.cc
enum BlendshapeIndex {
  kNeutral = 0,
  kBrowDownLeft = 1,
  kBrowDownRight = 2,
  kBrowInnerUp = 3,
  kBrowOuterUpLeft = 4,
  kBrowOuterUpRight = 5,
  kCheekPuff = 6,
  kCheekSquintLeft = 7,
  kCheekSquintRight = 8,
  kEyeBlinkLeft = 9,
  kEyeBlinkRight = 10,
  kEyeLookDownLeft = 11,
  kEyeLookDownRight = 12,
  kEyeLookInLeft = 13,
  kEyeLookInRight = 14,
  kEyeLookOutLeft = 15,
  kEyeLookOutRight = 16,
  kEyeLookUpLeft = 17,
  kEyeLookUpRight = 18,
  kEyeSquintLeft = 19,
  kEyeSquintRight = 20,
  kEyeWideLeft = 21,
  kEyeWideRight = 22,
  kJawForward = 23,
  kJawLeft = 24,
  kJawOpen = 25,
  kJawRight = 26,
  kMouthClose = 27,
  kMouthDimpleLeft = 28,
  kMouthDimpleRight = 29,
  kMouthFrownLeft = 30,
  kMouthFrownRight = 31,
  kMouthFunnel = 32,
  kMouthLeft = 33,
  kMouthLowerDownLeft = 34,
  kMouthLowerDownRight = 35,
  kMouthPressLeft = 36,
  kMouthPressRight = 37,
  kMouthPucker = 38,
  kMouthRight = 39,
  kMouthRollLower = 40,
  kMouthRollUpper = 41,
  kMouthShrugLower = 42,
  kMouthShrugUpper = 43,
  kMouthSmileLeft = 44,
  kMouthSmileRight = 45,
  kMouthStretchLeft = 46,
  kMouthStretchRight = 47,
  kMouthUpperUpLeft = 48,
  kMouthUpperUpRight = 49,
  kNoseSneerLeft = 50,
  kNoseSneerRight = 51,
};

}  // namespace vt

#endif  // VT_BACKEND_H
