//! Core of the VTuber engine: the C ABI bridge, the 1EUR smoothing filter, the
//! landmark -> VRM retarget solver and the blendshape -> expression mapping.
//!
//! This crate deliberately does not depend on Tauri so it can be unit and
//! integration tested against the real C++ backend on a plain `cargo test`.

pub mod expressions;
pub mod ffi;
pub mod filter;
pub mod solver;

pub use expressions::map_blendshapes;
pub use filter::{OneEuro, Vec3Filter};
pub use solver::{unproject, Rig, RigPayload, Solver, VtFrameData, FOCAL, CENTER_Y, ORIGIN_X, ORIGIN_Y};

/// Everything the frontend receives for one rendered frame.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VtFrame {
    pub frame_id: u64,
    pub timestamp_ms: f64,
    pub hips: [f32; 3],
    pub bones: std::collections::BTreeMap<String, [f32; 4]>,
    pub expressions: std::collections::BTreeMap<String, f32>,
}
