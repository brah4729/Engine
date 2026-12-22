//! Hand-written FFI bindings for the C++ tracker core.
//!
//! The C side guarantees a flat POD frame (`vt_frame`) so the struct can be
//! memcpy'd across the boundary. Because both sides declare the layout
//! independently, [`validate_abi`] compares the Rust view of the struct against
//! what the C++ compiler actually produced (`vt_frame_size` / `vt_frame_offset`)
//! and refuses to run if they disagree.
#![allow(non_camel_case_types)]

use std::ffi::CStr;
use std::os::raw::c_char;

pub const VT_ABI_VERSION: u32 = 1;
pub const VT_POSE_COUNT: usize = 33;
pub const VT_HAND_COUNT: usize = 21;
pub const VT_FACE_COUNT: usize = 478;
pub const VT_BLENDSHAPE_COUNT: usize = 52;
pub const VT_MAX_CAMERAS: usize = 16;
pub const VT_NAME_LEN: usize = 128;
pub const VT_BACKEND_LEN: usize = 32;

/// Returned by `vt_frame_offset` for unknown fields.
pub const OFFSET_UNKNOWN: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct vt_landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub visibility: f32,
    pub presence: f32,
}

impl vt_landmark {
    #[inline]
    pub fn is_usable(&self) -> bool {
        self.visibility > 0.0 || self.presence > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct vt_frame {
    pub abi_version: u32,
    pub struct_size: u32,
    pub frame_id: u64,
    pub timestamp_ms: f64,
    pub valid: i32,
    pub image_width: i32,
    pub image_height: i32,
    pub pose: [vt_landmark; VT_POSE_COUNT],
    pub left_hand: [vt_landmark; VT_HAND_COUNT],
    pub right_hand: [vt_landmark; VT_HAND_COUNT],
    pub face: [vt_landmark; VT_FACE_COUNT],
    pub blendshapes: [f32; VT_BLENDSHAPE_COUNT],
}

// `[T; 478]` has no `Default` impl, but the struct is plain old data, so a zeroed
// value is a valid empty frame.
impl Default for vt_frame {
    fn default() -> Self {
        // SAFETY: all fields are integers/floats/POD arrays; all-zero bit patterns
        // are valid for every one of them.
        unsafe { std::mem::zeroed() }
    }
}

impl std::fmt::Debug for vt_frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("vt_frame")
            .field("abi_version", &self.abi_version)
            .field("struct_size", &self.struct_size)
            .field("frame_id", &self.frame_id)
            .field("timestamp_ms", &self.timestamp_ms)
            .field("valid", &self.valid)
            .field("image_width", &self.image_width)
            .field("image_height", &self.image_height)
            .field("pose", &self.pose.len())
            .field("blendshapes", &self.blendshapes.len())
            .finish()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct vt_camera_info {
    pub index: i32,
    pub name: [c_char; VT_NAME_LEN],
    pub backend: [c_char; VT_BACKEND_LEN],
}

impl Default for vt_camera_info {
    fn default() -> Self {
        // SAFETY: plain integer/char arrays; zero is a valid pattern.
        unsafe { std::mem::zeroed() }
    }
}

impl vt_camera_info {
    pub fn name(&self) -> String {
        c_buf_to_string(&self.name)
    }

    pub fn backend(&self) -> String {
        c_buf_to_string(&self.backend)
    }
}

pub fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|c| **c != 0)
        .map(|c| *c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

extern "C" {
    pub fn vt_abi_version() -> u32;
    pub fn vt_frame_size() -> u32;
    pub fn vt_frame_offset(field: *const c_char) -> u32;

    pub fn vt_init() -> i32;
    pub fn vt_start(camera_index: i32, width: i32, height: i32, fps: i32) -> i32;
    pub fn vt_stop() -> i32;
    pub fn vt_is_running() -> i32;

    pub fn vt_copy_frame(out: *mut vt_frame) -> i32;
    pub fn vt_list_cameras(out: *mut vt_camera_info, max: i32) -> i32;

    pub fn vt_backend_name() -> *const c_char;
    pub fn vt_last_error() -> *const c_char;
    pub fn vt_set_synthetic_seed(seed: u32);
}

/// Safe wrappers around the raw ABI.
pub fn abi_version() -> u32 {
    unsafe { vt_abi_version() }
}

pub fn frame_size() -> u32 {
    unsafe { vt_frame_size() }
}

pub fn frame_offset(field: &str) -> u32 {
    let c = std::ffi::CString::new(field).expect("field name has no interior NUL");
    unsafe { vt_frame_offset(c.as_ptr()) }
}

pub fn init() -> i32 {
    unsafe { vt_init() }
}

pub fn start(camera_index: i32, width: i32, height: i32, fps: i32) -> i32 {
    unsafe { vt_start(camera_index, width, height, fps) }
}

pub fn stop() -> i32 {
    unsafe { vt_stop() }
}

pub fn is_running() -> bool {
    unsafe { vt_is_running() != 0 }
}

pub fn copy_frame(out: &mut vt_frame) -> bool {
    unsafe { vt_copy_frame(out as *mut vt_frame) == 1 }
}

pub fn list_cameras() -> Vec<vt_camera_info> {
    let mut buf = vec![vt_camera_info::default(); VT_MAX_CAMERAS];
    let n = unsafe { vt_list_cameras(buf.as_mut_ptr(), VT_MAX_CAMERAS as i32) };
    if n <= 0 {
        return Vec::new();
    }
    buf.truncate(n as usize);
    buf
}

fn cstr(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

pub fn backend_name() -> String {
    cstr(unsafe { vt_backend_name() })
}

pub fn last_error() -> String {
    cstr(unsafe { vt_last_error() })
}

pub fn set_synthetic_seed(seed: u32) {
    unsafe { vt_set_synthetic_seed(seed) }
}

/// Description of a layout mismatch between the Rust and C++ views of the ABI.
#[derive(Debug, Clone)]
pub struct AbiMismatch {
    pub what: String,
    pub rust: u64,
    pub cxx: u64,
}

impl std::fmt::Display for AbiMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}: rust={} c++={} (bump VT_ABI_VERSION in vt_tracker.h and ffi.rs together)",
            self.what, self.rust, self.cxx
        )
    }
}

/// Compares every field offset the C++ side reports against `offset_of!`.
pub fn validate_abi() -> Result<(), Vec<AbiMismatch>> {
    let mut bad = Vec::new();

    let cxx_version = abi_version();
    if cxx_version != VT_ABI_VERSION {
        bad.push(AbiMismatch {
            what: "abi_version".into(),
            rust: VT_ABI_VERSION as u64,
            cxx: cxx_version as u64,
        });
    }

    let cxx_size = frame_size();
    let rust_size = std::mem::size_of::<vt_frame>() as u32;
    if cxx_size != rust_size {
        bad.push(AbiMismatch {
            what: "vt_frame size".into(),
            rust: rust_size as u64,
            cxx: cxx_size as u64,
        });
    }

    macro_rules! check {
        ($field:literal, $($path:tt)*) => {{
            let rust = std::mem::offset_of!(vt_frame, $($path)*) as u32;
            let cxx = frame_offset($field);
            if cxx == OFFSET_UNKNOWN {
                bad.push(AbiMismatch { what: format!("{} (not reported by C++)", $field), rust: rust as u64, cxx: u64::MAX });
            } else if rust != cxx {
                bad.push(AbiMismatch { what: $field.to_string(), rust: rust as u64, cxx: cxx as u64 });
            }
        }};
    }

    check!("abi_version", abi_version);
    check!("struct_size", struct_size);
    check!("frame_id", frame_id);
    check!("timestamp_ms", timestamp_ms);
    check!("valid", valid);
    check!("image_width", image_width);
    check!("image_height", image_height);
    check!("pose", pose);
    check!("left_hand", left_hand);
    check!("right_hand", right_hand);
    check!("face", face);
    check!("blendshapes", blendshapes);

    if bad.is_empty() {
        Ok(())
    } else {
        Err(bad)
    }
}
