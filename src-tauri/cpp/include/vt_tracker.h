// vt_tracker.h — stable C ABI between the C++ tracking core and the Rust host.
//
// The frame struct is a flat POD so it can cross the FFI boundary by memcpy.
// Any change to layout MUST bump VT_ABI_VERSION; Rust validates the layout at
// load time via vt_frame_size() / vt_frame_offset().
#ifndef VT_TRACKER_H
#define VT_TRACKER_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VT_ABI_VERSION 1
#define VT_POSE_COUNT 33
#define VT_HAND_COUNT 21
#define VT_FACE_COUNT 478
#define VT_BLENDSHAPE_COUNT 52
#define VT_MAX_CAMERAS 16
#define VT_NAME_LEN 128
#define VT_BACKEND_LEN 32

typedef struct vt_landmark {
  float x;           // normalized image x, [0,1], origin top-left
  float y;           // normalized image y, [0,1], origin top-left
  float z;           // depth, roughly same scale as x, negative = closer
  float visibility;  // [0,1]
  float presence;    // [0,1]
} vt_landmark;

typedef struct vt_frame {
  uint32_t abi_version;
  uint32_t struct_size;
  uint64_t frame_id;
  double timestamp_ms;  // monotonic clock, milliseconds
  int32_t valid;        // 1 = landmarks are usable
  int32_t image_width;
  int32_t image_height;
  vt_landmark pose[VT_POSE_COUNT];
  vt_landmark left_hand[VT_HAND_COUNT];
  vt_landmark right_hand[VT_HAND_COUNT];
  vt_landmark face[VT_FACE_COUNT];
  float blendshapes[VT_BLENDSHAPE_COUNT];  // MediaPipe face-blendshape order
} vt_frame;

typedef struct vt_camera_info {
  int32_t index;
  char name[VT_NAME_LEN];
  char backend[VT_BACKEND_LEN];
} vt_camera_info;

// Introspection (used by the Rust side to validate the ABI at load time).
uint32_t vt_abi_version(void);
uint32_t vt_frame_size(void);
// Byte offset of a named field ("pose", "left_hand", "blendshapes", ...),
// or UINT32_MAX when the field is unknown.
uint32_t vt_frame_offset(const char* field);

// Lifecycle. All functions are thread-safe. vt_start returns 0 on success and
// -1 on failure (see vt_last_error).
int32_t vt_init(void);
int32_t vt_start(int32_t camera_index, int32_t width, int32_t height, int32_t fps);
int32_t vt_stop(void);
int32_t vt_is_running(void);

// Copies the most recent frame into *out. Returns 1 when a frame was copied,
// 0 when none is available yet. Never blocks on the camera thread.
int32_t vt_copy_frame(vt_frame* out);

// Enumerates available capture devices. Returns the number written (<= max),
// or -1 on error.
int32_t vt_list_cameras(vt_camera_info* out, int32_t max);

const char* vt_backend_name(void);
const char* vt_last_error(void);
void vt_set_synthetic_seed(uint32_t seed);

#ifdef __cplusplus
}
#endif

#endif  // VT_TRACKER_H
