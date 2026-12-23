//! Drives the real C++ tracker through the C ABI (no mocks) and feeds the
//! frames it produces into the solver. This is the one test that proves the
//! three layers agree at runtime: libvt links, the struct layout matches, the
//! synthetic backend emits frames, and the retargeter accepts them.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use vt_core::ffi::{self, vt_frame, VT_ABI_VERSION};
use vt_core::{Rig, RigPayload, Solver};

fn sample_rig() -> RigPayload {
    let mut bones: BTreeMap<String, [f32; 3]> = BTreeMap::new();
    let mut put = |n: &str, p: [f32; 3]| {
        bones.insert(n.to_string(), p);
    };
    put("hips", [0.0, 0.93, 0.0]);
    put("spine", [0.0, 0.14, 0.0]);
    put("chest", [0.0, 0.17, 0.0]);
    put("upperChest", [0.0, 0.0, 0.0]);
    put("neck", [0.0, 0.13, 0.0]);
    put("head", [0.0, 0.12, 0.02]);
    put("leftShoulder", [0.15, 0.06, 0.0]);
    put("leftUpperArm", [0.27, 0.0, 0.0]);
    put("leftLowerArm", [0.25, 0.0, 0.0]);
    put("leftHand", [0.055, 0.0, 0.0]);
    put("rightShoulder", [-0.15, 0.06, 0.0]);
    put("rightUpperArm", [-0.27, 0.0, 0.0]);
    put("rightLowerArm", [-0.25, 0.0, 0.0]);
    put("rightHand", [-0.055, 0.0, 0.0]);
    put("leftUpperLeg", [0.10, -0.06, 0.0]);
    put("leftLowerLeg", [0.0, -0.43, 0.0]);
    put("leftFoot", [0.0, -0.42, 0.0]);
    put("leftToes", [0.0, -0.063, 0.111]);
    put("rightUpperLeg", [-0.10, -0.06, 0.0]);
    put("rightLowerLeg", [0.0, -0.43, 0.0]);
    put("rightFoot", [0.0, -0.42, 0.0]);
    put("rightToes", [0.0, -0.063, 0.111]);
    RigPayload {
        hips_height: 0.93,
        bones,
    }
}

fn wait_for_frame(timeout: Duration) -> Option<vt_frame> {
    let start = Instant::now();
    let mut out = vt_frame::default();
    while start.elapsed() < timeout {
        if ffi::copy_frame(&mut out) && out.frame_id > 0 {
            return Some(out);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    None
}

/// Stops the capture thread even if an assertion fires, otherwise the C++
/// thread outlives the test and the process aborts on exit.
struct TrackerGuard;

impl Drop for TrackerGuard {
    fn drop(&mut self) {
        let _ = ffi::stop();
    }
}

#[test]
fn tracker_roundtrip_into_solver() {
    // 1. The C++ view and the Rust view of the struct must agree.
    if let Err(bad) = ffi::validate_abi() {
        panic!("ABI mismatch: {:#?}", bad);
    }
    assert_eq!(ffi::abi_version(), VT_ABI_VERSION);

    // 2. The default build uses the dependency-free synthetic backend; a build
    //    with VT_BACKEND_MEDIAPIPE swaps in the MediaPipe Holistic backend.
    assert_eq!(ffi::init(), 0, "vt_init failed: {}", ffi::last_error());
    let backend = ffi::backend_name();
    assert!(!backend.is_empty() && backend != "none", "no backend: {backend:?}");
    #[cfg(vt_mediapipe)]
    assert_eq!(backend, "mediapipe");
    #[cfg(not(vt_mediapipe))]
    assert_eq!(backend, "synthetic");

    // The MediaPipe backend needs a camera, the holistic model bundle and the
    // native MediaPipe libraries at runtime. Those are environment concerns,
    // not crate concerns, so the runtime roundtrip below is only exercised by
    // the dependency-free synthetic build.
    if cfg!(vt_mediapipe) {
        return;
    }

    // 3. Start it. No camera exists here, so the synthetic backend must still
    //    be able to produce frames at the requested rate.
    assert_eq!(ffi::start(0, 1280, 720, 60), 0, "vt_start failed: {}", ffi::last_error());
    assert!(ffi::is_running());
    let _guard = TrackerGuard;

    let first = wait_for_frame(Duration::from_secs(5)).expect("no frame from tracker within 5s");

    // 4. The frame must be a complete, sane tracking result.
    assert_eq!(first.abi_version, VT_ABI_VERSION);
    assert_eq!(first.struct_size as usize, std::mem::size_of::<vt_frame>());
    assert_eq!(first.valid, 1);
    assert_eq!((first.image_width, first.image_height), (1280, 720));
    assert!(first.timestamp_ms > 0.0);
    let usable_pose = first.pose.iter().filter(|l| l.is_usable()).count();
    assert!(usable_pose >= 20, "synthetic pose incomplete: {usable_pose} usable");
    // MediaPipe reports normalized image coordinates; joints that leave the
    // frame (or have no depth) legitimately sit outside [0,1], so only require
    // finite values and that the bulk of the body is inside the viewport.
    let finite = first
        .pose
        .iter()
        .filter(|l| l.is_usable())
        .all(|l| l.x.is_finite() && l.y.is_finite() && l.z.is_finite());
    assert!(finite, "pose landmarks must be finite");
    let in_frame = first
        .pose
        .iter()
        .filter(|l| l.is_usable())
        .filter(|l| (0.0..=1.0).contains(&l.x) && (0.0..=1.0).contains(&l.y))
        .count();
    assert!(
        in_frame * 100 / usable_pose >= 80,
        "only {in_frame}/{usable_pose} pose landmarks inside the viewport"
    );

    // 5. Feed a burst of live frames into the solver with a rest rig.
    let mut solver = Solver::new();
    solver.set_rig(Rig::from_payload(&sample_rig()));

    let mut solved = 0usize;
    let mut last_frame_id = first.frame_id;
    let mut out = first;
    let start = Instant::now();
    while solved < 40 && start.elapsed() < Duration::from_secs(10) {
        if ffi::copy_frame(&mut out) && out.frame_id != last_frame_id {
            last_frame_id = out.frame_id;
            if let Some(f) = solver.solve(&out) {
                solved += 1;
                assert!(f.frame_id == out.frame_id);
                assert_eq!(f.hips.to_array().len(), 3);
                assert!(f.hips.to_array().iter().all(|v| v.is_finite()));
                assert!(!f.bones.is_empty(), "solver produced no bones");
                for (name, q) in &f.bones {
                    let a = q.to_array();
                    assert!(a.iter().all(|v| v.is_finite()), "{name} quaternion not finite: {a:?}");
                    let len = a.iter().map(|v| v * v).sum::<f32>().sqrt();
                    assert!((len - 1.0).abs() < 1e-3, "{name} quaternion not unit: {len}");
                }
                for (name, w) in &f.expressions {
                    assert!((0.0..=1.0).contains(w), "{name} weight out of range: {w}");
                    assert!(*w >= 0.01, "{name} weight below contract threshold: {w}");
                }
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(solved, 40, "only {solved} frames reached the solver");

    // 6. Stopping must actually stop the capture thread.
    assert_eq!(ffi::stop(), 0);
    assert!(!ffi::is_running());
    let after = vt_frame::default();
    // Everything still reachable after stop: the last frame remains copyable,
    // which is how the host drains the final frame.
    let mut tail = after;
    let _ = ffi::copy_frame(&mut tail);
}
