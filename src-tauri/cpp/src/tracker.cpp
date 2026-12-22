// tracker.cpp — C ABI surface: lifecycle, capture thread, latest-frame snapshot.
#include "vt_tracker.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "backend.h"

namespace {

std::mutex g_mutex;  // guards g_backend / g_latest / g_error
std::unique_ptr<vt::Backend> g_backend;
std::thread g_thread;
std::atomic<bool> g_running{false};
std::atomic<bool> g_stop{false};
std::atomic<uint64_t> g_frame_counter{0};
vt_frame g_latest{};  // guarded by g_mutex
char g_error[512] = {0};
bool g_initialized = false;

void set_error_locked(const char* msg) {
  std::snprintf(g_error, sizeof(g_error), "%s", msg ? msg : "");
}

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

void capture_loop(int fps) {
  const double period = fps > 0 ? 1000.0 / static_cast<double>(fps) : 16.6667;
  double next = now_ms();
  while (!g_stop.load(std::memory_order_acquire)) {
    vt_frame frame{};
    frame.abi_version = VT_ABI_VERSION;
    frame.struct_size = static_cast<uint32_t>(sizeof(vt_frame));
    frame.frame_id = g_frame_counter.fetch_add(1) + 1;
    frame.timestamp_ms = now_ms();

    vt::Backend* backend = nullptr;
    {
      std::lock_guard<std::mutex> lock(g_mutex);
      backend = g_backend.get();
    }
    if (backend) backend->produce(&frame, frame.timestamp_ms);

    {
      std::lock_guard<std::mutex> lock(g_mutex);
      std::memcpy(&g_latest, &frame, sizeof(vt_frame));
    }

    next += period;
    const double sleep_for = next - now_ms();
    if (sleep_for > 0.0) {
      std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(sleep_for));
    } else if (sleep_for < -period * 4.0) {
      next = now_ms();  // fell far behind (e.g. laptop suspend); resync
    }
  }
}

}  // namespace

extern "C" {

uint32_t vt_abi_version(void) { return VT_ABI_VERSION; }

uint32_t vt_frame_size(void) { return static_cast<uint32_t>(sizeof(vt_frame)); }

uint32_t vt_frame_offset(const char* field) {
  if (!field) return UINT32_MAX;
  struct Entry {
    const char* name;
    size_t offset;
  };
  const Entry table[] = {
      {"abi_version", offsetof(vt_frame, abi_version)},
      {"struct_size", offsetof(vt_frame, struct_size)},
      {"frame_id", offsetof(vt_frame, frame_id)},
      {"timestamp_ms", offsetof(vt_frame, timestamp_ms)},
      {"valid", offsetof(vt_frame, valid)},
      {"image_width", offsetof(vt_frame, image_width)},
      {"image_height", offsetof(vt_frame, image_height)},
      {"pose", offsetof(vt_frame, pose)},
      {"left_hand", offsetof(vt_frame, left_hand)},
      {"right_hand", offsetof(vt_frame, right_hand)},
      {"face", offsetof(vt_frame, face)},
      {"blendshapes", offsetof(vt_frame, blendshapes)},
  };
  for (const auto& e : table) {
    if (std::strcmp(e.name, field) == 0) return static_cast<uint32_t>(e.offset);
  }
  return UINT32_MAX;
}

int32_t vt_init(void) {
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_initialized) return 0;
  g_backend.reset(vt::create_backend());
  if (!g_backend) {
    set_error_locked("no tracking backend available");
    return -1;
  }
  g_initialized = true;
  g_error[0] = '\0';
  return 0;
}

int32_t vt_start(int32_t camera_index, int32_t width, int32_t height, int32_t fps) {
  if (vt_init() != 0) return -1;
  if (g_running.load()) return 0;
  if (fps <= 0) fps = 60;

  {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_backend->start(camera_index, width, height, fps)) {
      char msg[256];
      std::snprintf(msg, sizeof(msg), "backend '%s' failed to start camera %d",
                    g_backend->name(), camera_index);
      set_error_locked(msg);
      return -1;
    }
    g_error[0] = '\0';
    g_frame_counter.store(0);
    std::memset(&g_latest, 0, sizeof(g_latest));
  }

  g_stop.store(false, std::memory_order_release);
  g_running.store(true, std::memory_order_release);
  g_thread = std::thread(capture_loop, fps);
  return 0;
}

int32_t vt_stop(void) {
  if (!g_running.exchange(false)) return 0;
  g_stop.store(true, std::memory_order_release);
  if (g_thread.joinable()) g_thread.join();
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_backend) g_backend->stop();
  return 0;
}

int32_t vt_is_running(void) { return g_running.load() ? 1 : 0; }

int32_t vt_copy_frame(vt_frame* out) {
  if (!out) return -1;
  std::lock_guard<std::mutex> lock(g_mutex);
  if (g_latest.frame_id == 0) return 0;
  std::memcpy(out, &g_latest, sizeof(vt_frame));
  return 1;
}

int32_t vt_list_cameras(vt_camera_info* out, int32_t max) {
  if (!out || max <= 0) return -1;
  if (vt_init() != 0) return -1;
  std::vector<vt_camera_info> cameras;
  {
    std::lock_guard<std::mutex> lock(g_mutex);
    cameras = g_backend->cameras();
  }
  const int32_t count = static_cast<int32_t>(cameras.size() < static_cast<size_t>(max)
                                                 ? cameras.size()
                                                 : static_cast<size_t>(max));
  for (int32_t i = 0; i < count; ++i) out[i] = cameras[static_cast<size_t>(i)];
  return count;
}

const char* vt_backend_name(void) {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_backend ? g_backend->name() : "none";
}

const char* vt_last_error(void) {
  std::lock_guard<std::mutex> lock(g_mutex);
  return g_error;
}

void vt_set_synthetic_seed(uint32_t seed) {
  if (vt_init() != 0) return;
  std::lock_guard<std::mutex> lock(g_mutex);
  g_backend->set_seed(seed);
}

}  // extern "C"
