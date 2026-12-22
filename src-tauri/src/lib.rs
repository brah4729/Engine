//! Tauri host.
//!
//! Owns the tracker lifecycle, feeds raw frames through the retarget solver and
//! streams solved poses to the webview. All the interesting work lives in the
//! `vt-core` crate; this file is glue: state, commands and the emit loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use serde::Serialize;
use tauri::{Emitter, Manager, State};

use vt_core::ffi;
use vt_core::solver::{Rig, RigPayload, Solver};
use vt_core::VtFrame;

/// Contract: emit at most 30 Hz.
const EMIT_INTERVAL: Duration = Duration::from_millis(33);
/// The tracker produces at 60 fps, so poll a little faster than that.
const POLL_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CameraEntry {
    index: i32,
    name: String,
    backend: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct VtStatus {
    abi_version: u32,
    abi_ok: bool,
    backend: String,
    running: bool,
    cameras: Vec<CameraEntry>,
    last_error: String,
}

struct AppState {
    solver: Mutex<Solver>,
    /// Set once the frontend has handed us the rest skeleton.
    rig_ready: AtomicBool,
    /// ABI validation result, computed once at startup.
    abi_problem: Option<String>,
}

impl AppState {
    fn new() -> Self {
        // Compare the Rust and C++ views of `vt_frame` before anything else:
        // a silent layout drift would corrupt every landmark.
        let abi_problem = match ffi::validate_abi() {
            Ok(()) => None,
            Err(problems) => {
                let mut msg = String::from("C ABI layout mismatch: ");
                for (i, p) in problems.iter().enumerate() {
                    if i > 0 {
                        msg.push_str("; ");
                    }
                    msg.push_str(&p.to_string());
                }
                Some(msg)
            }
        };
        Self {
            solver: Mutex::new(Solver::new()),
            rig_ready: AtomicBool::new(false),
            abi_problem,
        }
    }

    fn status(&self) -> VtStatus {
        let cameras = ffi::list_cameras()
            .into_iter()
            .map(|c| CameraEntry {
                index: c.index,
                name: c.name(),
                backend: c.backend(),
            })
            .collect();
        let abi_error = self.abi_problem.clone();
        VtStatus {
            abi_version: ffi::VT_ABI_VERSION,
            abi_ok: abi_error.is_none(),
            backend: ffi::backend_name(),
            running: ffi::is_running(),
            cameras,
            last_error: abi_error.unwrap_or_else(ffi::last_error),
        }
    }
}

/// Converts a solved frame into the wire shape the webview expects.
fn to_wire(data: vt_core::solver::VtFrameData) -> VtFrame {
    VtFrame {
        frame_id: data.frame_id,
        timestamp_ms: data.timestamp_ms,
        hips: data.hips.to_array(),
        bones: data
            .bones
            .into_iter()
            .map(|(name, q)| (name, q.to_array()))
            .collect(),
        expressions: data.expressions,
    }
}

/// Polls the tracker and emits solved frames. Runs for the lifetime of the app.
fn spawn_emitter(app: tauri::AppHandle) {
    std::thread::spawn(move || {
        let state = app.state::<AppState>();
        let mut frame = ffi::vt_frame::default();
        let mut last_frame_id = 0u64;
        let mut last_emit: Option<Instant> = None;

        loop {
            std::thread::sleep(POLL_INTERVAL);

            if !ffi::is_running() || !ffi::copy_frame(&mut frame) {
                continue;
            }
            // `vt_start` restarts the counter, so a smaller id means "new session".
            if frame.frame_id == last_frame_id || frame.valid == 0 {
                continue;
            }
            if let Some(t) = last_emit {
                if t.elapsed() < EMIT_INTERVAL {
                    continue;
                }
            }
            let Some(data) = state.solver.lock().unwrap().solve(&frame) else {
                continue;
            };
            last_frame_id = frame.frame_id;
            last_emit = Some(Instant::now());
            // A closed window makes emit fail; keep looping so a reopen still works.
            let _ = app.emit("vt-frame", &to_wire(data));
        }
    });
}

#[tauri::command]
fn vt_status(state: State<'_, AppState>) -> VtStatus {
    state.status()
}

#[tauri::command]
fn vt_start(
    state: State<'_, AppState>,
    camera_index: Option<i32>,
    width: Option<i32>,
    height: Option<i32>,
    fps: Option<i32>,
) -> Result<VtStatus, String> {
    if let Some(problem) = &state.abi_problem {
        return Err(problem.clone());
    }
    if !state.rig_ready.load(Ordering::Acquire) {
        return Err("no rig registered yet (waiting for the VRM to load)".into());
    }
    // Fresh session: drop filter history and the neutral-pose calibration.
    state.solver.lock().unwrap().reset();

    let code = ffi::start(
        camera_index.unwrap_or(0),
        width.unwrap_or(1280),
        height.unwrap_or(720),
        fps.unwrap_or(60),
    );
    if code != 0 {
        let err = ffi::last_error();
        return Err(if err.is_empty() {
            format!("vt_start failed with code {code}")
        } else {
            err
        });
    }
    Ok(state.status())
}

#[tauri::command]
fn vt_stop(state: State<'_, AppState>) -> VtStatus {
    ffi::stop();
    state.solver.lock().unwrap().reset();
    state.status()
}

#[tauri::command]
fn vt_set_rig(state: State<'_, AppState>, rig: RigPayload) -> Result<(), String> {
    if rig.bones.is_empty() {
        return Err("rig payload has no bones".into());
    }
    if !(rig.hips_height.is_finite() && rig.hips_height > 0.0) {
        return Err(format!("bad hipsHeight: {}", rig.hips_height));
    }
    state.solver.lock().unwrap().set_rig(Rig::from_payload(&rig));
    state.rig_ready.store(true, Ordering::Release);
    Ok(())
}

#[tauri::command]
fn vt_set_seed(seed: u32) {
    ffi::set_synthetic_seed(seed);
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(AppState::new())
        .invoke_handler(tauri::generate_handler![
            vt_status,
            vt_start,
            vt_stop,
            vt_set_rig,
            vt_set_seed
        ])
        .setup(|app| {
            spawn_emitter(app.handle().clone());
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
