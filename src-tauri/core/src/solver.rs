//! Landmark -> VRM humanoid retargeting.
//!
//! The solver turns one [`vt_frame`] of MediaPipe landmarks into local bone
//! quaternions for a VRM 1.0 normalized humanoid rig, following
//! `docs/CONTRACT.md`:
//!
//! ```text
//! q_world(b) = q_world(parent) * q_local(b)
//! q_local(b) = shortest_arc(rest_dir(b), q_world(parent)^-1 * target_dir(b))
//! ```
//!
//! Two refinements over the pure direction model:
//!
//! * `hips` and `head` have a measurable *plane* (the shoulder line and the ear
//!   line respectively), so they are solved as full orientations rather than as
//!   a single direction. Without that, torso and head twist/roll are lost.
//! * `hand` bones are solved from the palm plane (wrist -> middle knuckle, index
//!   knuckle -> little knuckle) so palm rotation survives. The rest basis is
//!   read from the rig payload instead of being assumed, because VRM's T-pose
//!   points the palms down while a tracked open hand does not.
//!
//! Everything runs in avatar space (Y up, +Z toward the viewer, +X = the
//! character's left, metres, origin on the floor).

use std::collections::BTreeMap;

use glam::{Mat3, Quat, Vec3};

use crate::expressions::map_blendshapes;
use crate::ffi::{vt_frame, vt_landmark, VT_HAND_COUNT, VT_POSE_COUNT};
use crate::filter::Vec3Filter;

// ---------------------------------------------------------------------------
// Pinhole camera model. The synthetic backend projects avatar space with
// `lm.x = 0.5 + p.x*F/aspect`, `lm.y = 0.56 - (p.y-0.95)*F`, `lm.z = -p.z*F/aspect`.
// These four constants are the only place the model is written down; for a real
// camera `F` is approximate (a 60 deg vertical FOV is ~0.46 in this scale).
// ---------------------------------------------------------------------------

/// Focal length in "frame heights".
pub const FOCAL: f32 = 0.46;
/// Avatar-space height that lands on `ORIGIN_Y`.
pub const CENTER_Y: f32 = 0.95;
/// Normalized image x of the avatar's vertical axis.
pub const ORIGIN_X: f32 = 0.5;
/// Normalized image y of `CENTER_Y`.
pub const ORIGIN_Y: f32 = 0.56;
/// Used when the frame does not report an image size.
pub const DEFAULT_ASPECT: f32 = 16.0 / 9.0;

#[inline]
pub fn aspect_of(width: i32, height: i32) -> f32 {
    if width > 0 && height > 0 {
        width as f32 / height as f32
    } else {
        DEFAULT_ASPECT
    }
}

/// Normalized image landmark -> avatar space (metres).
#[inline]
pub fn unproject(lm: &vt_landmark, aspect: f32) -> Vec3 {
    let aspect = if aspect.is_finite() && aspect > 1e-3 {
        aspect
    } else {
        DEFAULT_ASPECT
    };
    Vec3::new(
        (lm.x - ORIGIN_X) * aspect / FOCAL,
        CENTER_Y - (lm.y - ORIGIN_Y) / FOCAL,
        -lm.z * aspect / FOCAL,
    )
}

/// Inverse of [`unproject`]; used by the tests and by the browser preview.
#[inline]
pub fn project(p: Vec3, aspect: f32) -> vt_landmark {
    let aspect = if aspect.is_finite() && aspect > 1e-3 {
        aspect
    } else {
        DEFAULT_ASPECT
    };
    vt_landmark {
        x: ORIGIN_X + p.x * FOCAL / aspect,
        y: ORIGIN_Y - (p.y - CENTER_Y) * FOCAL,
        z: -p.z * FOCAL / aspect,
        visibility: 1.0,
        presence: 1.0,
    }
}

// ---------------------------------------------------------------------------
// Pose / hand landmark indices (BlazePose 33 and MediaPipe 21 point topology).
// ---------------------------------------------------------------------------

const P_NOSE: usize = 0;
const P_LEFT_EAR: usize = 7;
const P_RIGHT_EAR: usize = 8;
const P_LEFT_SHOULDER: usize = 11;
const P_RIGHT_SHOULDER: usize = 12;
const P_LEFT_ELBOW: usize = 13;
const P_RIGHT_ELBOW: usize = 14;
const P_LEFT_WRIST: usize = 15;
const P_RIGHT_WRIST: usize = 16;
const P_LEFT_HIP: usize = 23;
const P_RIGHT_HIP: usize = 24;
const P_LEFT_KNEE: usize = 25;
const P_RIGHT_KNEE: usize = 26;
const P_LEFT_ANKLE: usize = 27;
const P_RIGHT_ANKLE: usize = 28;
const P_LEFT_FOOT_INDEX: usize = 31;
const P_RIGHT_FOOT_INDEX: usize = 32;

const H_WRIST: usize = 0;
const H_THUMB_CMC: usize = 1;
const H_THUMB_MCP: usize = 2;
const H_THUMB_IP: usize = 3;
const H_MIDDLE_MCP: usize = 9;

/// Index MCP of finger `f` (0 = index, 3 = little).
#[inline]
const fn finger_mcp(f: usize) -> usize {
    5 + 4 * f
}

/// A landmark is trusted when MediaPipe is reasonably sure it is visible.
const MIN_VISIBILITY: f32 = 0.1;

#[inline]
fn usable(lm: &vt_landmark) -> bool {
    let v = lm.visibility.max(lm.presence);
    v >= MIN_VISIBILITY && lm.x.is_finite() && lm.y.is_finite() && lm.z.is_finite()
}

// ---------------------------------------------------------------------------
// VRM 1.0 humanoid skeleton description.
// ---------------------------------------------------------------------------

/// Immediate parent of every bone the solver understands, per the VRM 1.0
/// humanoid spec. `None` marks the root.
fn spec_parent(name: &str) -> Option<&'static str> {
    Some(match name {
        "hips" => return None,
        "spine" => "hips",
        "chest" => "spine",
        "upperChest" => "chest",
        "neck" => "upperChest",
        "head" => "neck",
        "leftEye" | "rightEye" => "head",
        "leftShoulder" | "rightShoulder" => "upperChest",
        "leftUpperArm" | "rightUpperArm" => {
            if name.starts_with('l') {
                "leftShoulder"
            } else {
                "rightShoulder"
            }
        }
        "leftLowerArm" => "leftUpperArm",
        "rightLowerArm" => "rightUpperArm",
        "leftHand" => "leftLowerArm",
        "rightHand" => "rightLowerArm",
        "leftUpperLeg" => "hips",
        "rightUpperLeg" => "hips",
        "leftLowerLeg" => "leftUpperLeg",
        "rightLowerLeg" => "rightUpperLeg",
        "leftFoot" => "leftLowerLeg",
        "rightFoot" => "rightLowerLeg",
        "leftToes" => "leftFoot",
        "rightToes" => "rightFoot",
        other => return finger_parent(other),
    })
}

/// Parent of a finger bone, derived from the name suffix.
fn finger_parent(name: &str) -> Option<&'static str> {
    // The suffixes are unique enough to resolve without a full table.
    let (side, rest) = if let Some(r) = name.strip_prefix("left") {
        ("left", r)
    } else if let Some(r) = name.strip_prefix("right") {
        ("right", r)
    } else {
        return None;
    };
    let hand: &'static str = if side == "left" {
        "leftHand"
    } else {
        "rightHand"
    };
    Some(match rest {
        "ThumbMetacarpal" => hand,
        "ThumbProximal" => {
            if side == "left" {
                "leftThumbMetacarpal"
            } else {
                "rightThumbMetacarpal"
            }
        }
        "ThumbDistal" => {
            if side == "left" {
                "leftThumbProximal"
            } else {
                "rightThumbProximal"
            }
        }
        "IndexProximal" | "MiddleProximal" | "RingProximal" | "LittleProximal" => hand,
        "IndexIntermediate" => {
            if side == "left" {
                "leftIndexProximal"
            } else {
                "rightIndexProximal"
            }
        }
        "IndexDistal" => {
            if side == "left" {
                "leftIndexIntermediate"
            } else {
                "rightIndexIntermediate"
            }
        }
        "MiddleIntermediate" => {
            if side == "left" {
                "leftMiddleProximal"
            } else {
                "rightMiddleProximal"
            }
        }
        "MiddleDistal" => {
            if side == "left" {
                "leftMiddleIntermediate"
            } else {
                "rightMiddleIntermediate"
            }
        }
        "RingIntermediate" => {
            if side == "left" {
                "leftRingProximal"
            } else {
                "rightRingProximal"
            }
        }
        "RingDistal" => {
            if side == "left" {
                "leftRingIntermediate"
            } else {
                "rightRingIntermediate"
            }
        }
        "LittleIntermediate" => {
            if side == "left" {
                "leftLittleProximal"
            } else {
                "rightLittleProximal"
            }
        }
        "LittleDistal" => {
            if side == "left" {
                "leftLittleIntermediate"
            } else {
                "rightLittleIntermediate"
            }
        }
        _ => return None,
    })
}

/// Child whose rest position defines a bone's rest direction. Missing children
/// fall back to `pos(bone) - pos(parent)`.
fn spec_child(name: &str) -> Option<&'static str> {
    Some(match name {
        "hips" => "spine",
        "spine" => "chest",
        "chest" => "upperChest",
        "upperChest" => "neck",
        "neck" => "head",
        "leftShoulder" => "leftUpperArm",
        "rightShoulder" => "rightUpperArm",
        "leftUpperArm" => "leftLowerArm",
        "rightUpperArm" => "rightLowerArm",
        "leftLowerArm" => "leftHand",
        "rightLowerArm" => "rightHand",
        "leftHand" => "leftMiddleProximal",
        "rightHand" => "rightMiddleProximal",
        "leftThumbMetacarpal" => "leftThumbProximal",
        "rightThumbMetacarpal" => "rightThumbProximal",
        "leftThumbProximal" => "leftThumbDistal",
        "rightThumbProximal" => "rightThumbDistal",
        "leftIndexProximal" => "leftIndexIntermediate",
        "rightIndexProximal" => "rightIndexIntermediate",
        "leftIndexIntermediate" => "leftIndexDistal",
        "rightIndexIntermediate" => "rightIndexDistal",
        "leftMiddleProximal" => "leftMiddleIntermediate",
        "rightMiddleProximal" => "rightMiddleIntermediate",
        "leftMiddleIntermediate" => "leftMiddleDistal",
        "rightMiddleIntermediate" => "rightMiddleDistal",
        "leftRingProximal" => "leftRingIntermediate",
        "rightRingProximal" => "rightRingIntermediate",
        "leftRingIntermediate" => "leftRingDistal",
        "rightRingIntermediate" => "rightRingDistal",
        "leftLittleProximal" => "leftLittleIntermediate",
        "rightLittleProximal" => "rightLittleIntermediate",
        "leftLittleIntermediate" => "leftLittleDistal",
        "rightLittleIntermediate" => "rightLittleDistal",
        "leftUpperLeg" => "leftLowerLeg",
        "rightUpperLeg" => "rightLowerLeg",
        "leftLowerLeg" => "leftFoot",
        "rightLowerLeg" => "rightFoot",
        "leftFoot" => "leftToes",
        "rightFoot" => "rightToes",
        _ => return None,
    })
}

/// Bones in topological order (parents before children).
const BONE_ORDER: &[&str] = &[
    "hips",
    "spine",
    "chest",
    "upperChest",
    "neck",
    "head",
    "leftEye",
    "rightEye",
    "leftShoulder",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "leftThumbMetacarpal",
    "leftThumbProximal",
    "leftThumbDistal",
    "leftIndexProximal",
    "leftIndexIntermediate",
    "leftIndexDistal",
    "leftMiddleProximal",
    "leftMiddleIntermediate",
    "leftMiddleDistal",
    "leftRingProximal",
    "leftRingIntermediate",
    "leftRingDistal",
    "leftLittleProximal",
    "leftLittleIntermediate",
    "leftLittleDistal",
    "rightShoulder",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "rightThumbMetacarpal",
    "rightThumbProximal",
    "rightThumbDistal",
    "rightIndexProximal",
    "rightIndexIntermediate",
    "rightIndexDistal",
    "rightMiddleProximal",
    "rightMiddleIntermediate",
    "rightMiddleDistal",
    "rightRingProximal",
    "rightRingIntermediate",
    "rightRingDistal",
    "rightLittleProximal",
    "rightLittleIntermediate",
    "rightLittleDistal",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "leftToes",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "rightToes",
];

// ---------------------------------------------------------------------------
// Rig
// ---------------------------------------------------------------------------

/// Rest skeleton sent by the frontend once the VRM has loaded.
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RigPayload {
    /// Rest local y of the normalized `hips` node.
    pub hips_height: f32,
    /// Rest local positions of the normalized humanoid bones.
    pub bones: BTreeMap<String, [f32; 3]>,
}

/// Rest skeleton resolved into avatar-space world positions.
#[derive(Debug, Clone, Default)]
pub struct Rig {
    world: BTreeMap<String, Vec3>,
    hips_local: Vec3,
}

impl Rig {
    pub fn from_payload(payload: &RigPayload) -> Self {
        let mut local = BTreeMap::new();
        for (name, p) in &payload.bones {
            if p.iter().all(|v| v.is_finite()) {
                local.insert(name.clone(), Vec3::from_array(*p));
            }
        }

        // The normalized rig has identity rest rotations, so a bone's world rest
        // position is the sum of the local positions up its chain.
        let mut world = BTreeMap::new();
        for &name in BONE_ORDER {
            let Some(l) = local.get(name) else { continue };
            let base = spec_parent(name)
                .and_then(|p| {
                    let mut cur = Some(p);
                    while let Some(c) = cur {
                        if let Some(w) = world.get(c) {
                            return Some(*w);
                        }
                        cur = spec_parent(c);
                    }
                    None
                })
                .unwrap_or(Vec3::ZERO);
            world.insert(name.to_string(), base + *l);
        }

        let hips_local = local.get("hips").copied().unwrap_or(Vec3::new(
            0.0,
            if payload.hips_height.is_finite() && payload.hips_height > 0.0 {
                payload.hips_height
            } else {
                0.9
            },
            0.0,
        ));

        Self {
            world,
            hips_local,
        }
    }

    /// Rest local position of `hips` (avatar space, metres above the floor).
    pub fn hips_local(&self) -> Vec3 {
        self.hips_local
    }

    pub fn contains(&self, name: &str) -> bool {
        self.world.contains_key(name)
    }

    pub fn bone_names(&self) -> impl Iterator<Item = &str> {
        self.world.keys().map(|s| s.as_str())
    }

    fn world_pos(&self, name: &str) -> Option<Vec3> {
        self.world.get(name).copied()
    }

    /// Nearest ancestor that the payload actually provided.
    fn parent(&self, name: &str) -> Option<&str> {
        let mut cur = spec_parent(name);
        while let Some(p) = cur {
            if self.world.contains_key(p) {
                return Some(p);
            }
            cur = spec_parent(p);
        }
        None
    }

    /// Unit rest direction of a bone in avatar space.
    fn rest_dir(&self, name: &str) -> Option<Vec3> {
        let a = self.world_pos(name)?;
        let child = spec_child(name).filter(|c| self.world.contains_key(*c));
        let b = match child {
            Some(c) => self.world_pos(c)?,
            None => self.world_pos(self.parent(name)?)?,
        };
        let d = if child.is_some() { b - a } else { a - b };
        (d.length_squared() > 1e-12).then(|| d.normalize())
    }
}

// ---------------------------------------------------------------------------
// Per-frame measurement bundle
// ---------------------------------------------------------------------------

/// Unprojected, filtered landmark positions for one frame.
struct Targets {
    pose: [Vec3; VT_POSE_COUNT],
    left_hand: [Vec3; VT_HAND_COUNT],
    right_hand: [Vec3; VT_HAND_COUNT],
    pose_ok: [bool; VT_POSE_COUNT],
    left_ok: [bool; VT_HAND_COUNT],
    right_ok: [bool; VT_HAND_COUNT],
}

impl Targets {
    #[inline]
    fn p(&self, i: usize) -> Option<Vec3> {
        self.pose_ok[i].then(|| self.pose[i])
    }

    #[inline]
    fn h(&self, hand: &[Vec3; VT_HAND_COUNT], ok: &[bool; VT_HAND_COUNT], i: usize) -> Option<Vec3> {
        ok[i].then(|| hand[i])
    }

    fn pelvis(&self) -> Option<Vec3> {
        Some((self.p(P_LEFT_HIP)? + self.p(P_RIGHT_HIP)?) * 0.5)
    }

    fn shoulder_mid(&self) -> Option<Vec3> {
        Some((self.p(P_LEFT_SHOULDER)? + self.p(P_RIGHT_SHOULDER)?) * 0.5)
    }

    fn ear_mid(&self) -> Option<Vec3> {
        Some((self.p(P_LEFT_EAR)? + self.p(P_RIGHT_EAR)?) * 0.5)
    }

    /// Torso frame from the hip and shoulder lines: (right, up, forward).
    fn torso_basis(&self) -> Option<(Vec3, Vec3, Vec3)> {
        let up = (self.shoulder_mid()? - self.pelvis()?).normalize_or_zero();
        let raw_right = self.p(P_LEFT_SHOULDER)? - self.p(P_RIGHT_SHOULDER)?;
        let right = (raw_right - up * raw_right.dot(up)).normalize_or_zero();
        if up == Vec3::ZERO || right == Vec3::ZERO {
            return None;
        }
        let forward = right.cross(up).normalize_or_zero();
        (forward != Vec3::ZERO).then_some((right, up, forward))
    }

    /// Head frame from the ear line and the nose.
    fn head_basis(&self) -> Option<(Vec3, Vec3, Vec3)> {
        let right = (self.p(P_LEFT_EAR)? - self.p(P_RIGHT_EAR)?).normalize_or_zero();
        let forward0 = (self.p(P_NOSE)? - self.ear_mid()?).normalize_or_zero();
        if right == Vec3::ZERO || forward0 == Vec3::ZERO {
            return None;
        }
        let up = forward0.cross(right).normalize_or_zero();
        let forward = right.cross(up).normalize_or_zero();
        (up != Vec3::ZERO && forward != Vec3::ZERO).then_some((right, up, forward))
    }

    /// Palm frame: (finger direction, index->little axis, palm normal).
    fn hand_basis(
        &self,
        hand: &[Vec3; VT_HAND_COUNT],
        ok: &[bool; VT_HAND_COUNT],
    ) -> Option<(Vec3, Vec3, Vec3)> {
        let wrist = self.h(hand, ok, H_WRIST)?;
        let middle = self.h(hand, ok, H_MIDDLE_MCP)?;
        let index = self.h(hand, ok, finger_mcp(0))?;
        let little = self.h(hand, ok, finger_mcp(3))?;
        let f = (middle - wrist).normalize_or_zero();
        let s0 = index - little;
        let s = (s0 - f * s0.dot(f)).normalize_or_zero();
        if f == Vec3::ZERO || s == Vec3::ZERO {
            return None;
        }
        let n = f.cross(s);
        Some((f, s, n))
    }
}

// ---------------------------------------------------------------------------
// Filtering
// ---------------------------------------------------------------------------

/// Smoothing presets. Landmark positions are filtered in avatar space (metres),
/// so `beta` is in "extra Hz per m/s".
const POSE_FILTER: (f32, f32, f32) = (1.2, 1.6, 1.0);
const HAND_FILTER: (f32, f32, f32) = (1.6, 0.8, 1.0);

struct Filters {
    pose: Vec<Vec3Filter>,
    left_hand: Vec<Vec3Filter>,
    right_hand: Vec<Vec3Filter>,
}

impl Filters {
    fn new() -> Self {
        let mk = |n: usize, p: (f32, f32, f32)| {
            (0..n)
                .map(|_| Vec3Filter::new(p.0, p.1, p.2))
                .collect::<Vec<_>>()
        };
        Self {
            pose: mk(VT_POSE_COUNT, POSE_FILTER),
            left_hand: mk(VT_HAND_COUNT, HAND_FILTER),
            right_hand: mk(VT_HAND_COUNT, HAND_FILTER),
        }
    }

    fn reset(&mut self) {
        for f in self
            .pose
            .iter_mut()
            .chain(self.left_hand.iter_mut())
            .chain(self.right_hand.iter_mut())
        {
            f.reset();
        }
    }
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------

/// One solved frame, ready to be serialized to the webview.
#[derive(Debug, Clone)]
pub struct VtFrameData {
    pub frame_id: u64,
    pub timestamp_ms: f64,
    pub hips: Vec3,
    pub bones: BTreeMap<String, Quat>,
    pub expressions: BTreeMap<String, f32>,
}

/// Stateful landmark -> rig solver.
pub struct Solver {
    rig: Option<Rig>,
    filters: Filters,
    /// Pelvis position on the first solved frame; motion is relative to it.
    pelvis_ref: Option<Vec3>,
    /// Head basis captured on the first usable frame. Real faces do not have the
    /// nose level with the ear line, so the raw geometric basis carries a
    /// constant pitch bias; measuring against the calibration pose cancels it.
    head_cal: Option<Mat3>,
    /// Neutral direction per torso-chain bone, captured on the first solved
    /// frame. The proxies behind the spine and neck (`shoulder_mid - pelvis`,
    /// `ear_mid - shoulder_mid`) are not the rig's rest directions, so solving
    /// against `rest_dir` would bake in a constant tilt. Limbs are excluded on
    /// purpose: for them the rest direction is the T-pose and the proxy
    /// measures the real limb pose.
    dir_cal: BTreeMap<String, Vec3>,
    /// Torso frame on the first usable frame. The hips bone carries the whole
    /// torso orientation (the spine chain's world direction is already fully
    /// determined by it), so it is calibrated the same way the head is: the
    /// first frame is "facing the camera, upright", whatever the user's actual
    /// stance in front of the lens is.
    torso_cal: Option<Mat3>,
    /// Previous quaternion per bone, used to keep the double cover continuous.
    prev: BTreeMap<String, Quat>,
    last_ts: Option<f64>,
}

impl Default for Solver {
    fn default() -> Self {
        Self::new()
    }
}

impl Solver {
    pub fn new() -> Self {
        Self {
            rig: None,
            filters: Filters::new(),
            pelvis_ref: None,
            head_cal: None,
            dir_cal: BTreeMap::new(),
            torso_cal: None,
            prev: BTreeMap::new(),
            last_ts: None,
        }
    }
    /// Installs a new rest skeleton. Calibration is dropped because the rig
    /// (and therefore every rest direction) changed.
    pub fn set_rig(&mut self, rig: Rig) {
        self.rig = Some(rig);
        self.reset();
    }

    pub fn rig(&self) -> Option<&Rig> {
        self.rig.as_ref()
    }

    /// Drops filter history and the pelvis reference, e.g. after `vt_start`.
    pub fn reset(&mut self) {
        self.filters.reset();
        self.pelvis_ref = None;
        self.head_cal = None;
        self.dir_cal.clear();
        self.torso_cal = None;
        self.prev.clear();
        self.last_ts = None;
    }

    /// Solves one tracker frame. Returns `None` when the frame is unusable or no
    /// rig has been installed yet.
    pub fn solve(&mut self, frame: &vt_frame) -> Option<VtFrameData> {
        if frame.valid == 0 || self.rig.is_none() {
            return None;
        }

        let dt = match self.last_ts {
            Some(prev) if frame.timestamp_ms > prev => ((frame.timestamp_ms - prev) / 1000.0) as f32,
            _ => 1.0 / 60.0,
        }
        .clamp(1e-4, 0.25);
        self.last_ts = Some(frame.timestamp_ms);

        let aspect = aspect_of(frame.image_width, frame.image_height);
        let targets = self.measure(frame, aspect, dt);
        let hips = self.solve_hips_position(&targets);

        // First usable head measurement is the neutral pose; later frames are
        // expressed relative to it (see `head_cal`).
        if self.head_cal.is_none() {
            if let Some((r, u, f)) = targets.head_basis() {
                self.head_cal = Some(Mat3::from_cols(r, u, f));
            }
        }
        // Same idea for the torso: the first frame with a pelvis and a shoulder
        // line defines "upright and facing forward".
        if self.torso_cal.is_none() {
            if let Some((r, u, f)) = targets.torso_basis() {
                self.torso_cal = Some(Mat3::from_cols(r, u, f));
            }
        }
        if self.dir_cal.is_empty() {
            if let (Some(mid), Some(pelvis)) = (targets.shoulder_mid(), targets.pelvis()) {
                let up = (mid - pelvis).normalize_or_zero();
                if up != Vec3::ZERO {
                    for name in ["spine", "chest", "upperChest"] {
                        self.dir_cal.insert(name.to_string(), up);
                    }
                }
            }
            if let (Some(ears), Some(mid)) = (targets.ear_mid(), targets.shoulder_mid()) {
                let up = (ears - mid).normalize_or_zero();
                if up != Vec3::ZERO {
                    self.dir_cal.insert("neck".to_string(), up);
                }
            }
        }

        // `rig` and `prev` are both borrowed from `self`, so they are moved out
        // for the bone walk and put back afterwards.
        let rig = self.rig.take()?;
        let prev = std::mem::take(&mut self.prev);
        let mut bones = BTreeMap::new();
        let mut world: BTreeMap<&str, Quat> = BTreeMap::new();

        for &name in BONE_ORDER {
            if !rig.contains(name) {
                continue;
            }
            let q_parent = rig
                .parent(name)
                .and_then(|p| world.get(p).copied())
                .unwrap_or(Quat::IDENTITY);

            let q_local = match self.target(name, &targets, &rig) {
                Some(Target::World(qw)) => q_parent.inverse() * qw,
                Some(Target::Dir(dir)) => {
                    let local_dir = (q_parent.inverse() * dir).normalize_or_zero();
                    if local_dir == Vec3::ZERO {
                        Quat::IDENTITY
                    } else if let Some(neutral) = self.dir_cal.get(name).copied() {
                        shortest_arc(neutral, local_dir)
                    } else {
                        match rig.rest_dir(name) {
                            Some(rest) => shortest_arc(rest, local_dir),
                            None => Quat::IDENTITY,
                        }
                    }
                }
                None => Quat::IDENTITY,
            };

            let mut q_local = q_local.normalize();
            if !q_local.is_finite() {
                q_local = Quat::IDENTITY;
            }
            // q and -q are the same rotation; keep the sign stable so linear
            // interpolation on the render side never takes the long way round.
            if let Some(previous) = prev.get(name) {
                if q_local.dot(*previous) < 0.0 {
                    q_local = -q_local;
                }
            }
            self.prev.insert(name.to_string(), q_local);

            let q_world = (q_parent * q_local).normalize();
            world.insert(name, q_world);
            bones.insert(name.to_string(), q_local);
        }
        self.rig = Some(rig);

        Some(VtFrameData {
            frame_id: frame.frame_id,
            timestamp_ms: frame.timestamp_ms,
            hips,
            bones,
            expressions: map_blendshapes(&frame.blendshapes),
        })
    }

    /// Unprojects and filters every landmark once per frame.
    fn measure(&mut self, frame: &vt_frame, aspect: f32, dt: f32) -> Targets {
        let mut pose = [Vec3::ZERO; VT_POSE_COUNT];
        let mut pose_ok = [false; VT_POSE_COUNT];
        for i in 0..VT_POSE_COUNT {
            let lm = &frame.pose[i];
            if usable(lm) {
                pose[i] = self.filters.pose[i].filter(unproject(lm, aspect), dt);
                pose_ok[i] = true;
            } else {
                self.filters.pose[i].reset();
            }
        }

        let mut left_hand = [Vec3::ZERO; VT_HAND_COUNT];
        let mut left_ok = [false; VT_HAND_COUNT];
        let mut right_hand = [Vec3::ZERO; VT_HAND_COUNT];
        let mut right_ok = [false; VT_HAND_COUNT];
        for i in 0..VT_HAND_COUNT {
            if usable(&frame.left_hand[i]) {
                left_hand[i] = self.filters.left_hand[i].filter(unproject(&frame.left_hand[i], aspect), dt);
                left_ok[i] = true;
            } else {
                self.filters.left_hand[i].reset();
            }
            if usable(&frame.right_hand[i]) {
                right_hand[i] =
                    self.filters.right_hand[i].filter(unproject(&frame.right_hand[i], aspect), dt);
                right_ok[i] = true;
            } else {
                self.filters.right_hand[i].reset();
            }
        }

        Targets {
            pose,
            left_hand,
            right_hand,
            pose_ok,
            left_ok,
            right_ok,
        }
    }

    /// Hips local position = rest + pelvis displacement since the first frame.
    fn solve_hips_position(&mut self, t: &Targets) -> Vec3 {
        let rest = self
            .rig
            .as_ref()
            .map(|r| r.hips_local())
            .unwrap_or(Vec3::new(0.0, 0.9, 0.0));
        let Some(pelvis) = t.pelvis() else {
            return rest;
        };
        let reference = *self.pelvis_ref.get_or_insert(pelvis);
        rest + (pelvis - reference)
    }

    /// Target orientation or direction for one bone, in avatar space.
    fn target(&self, name: &str, t: &Targets, rig: &Rig) -> Option<Target> {
        // --- torso ---------------------------------------------------------
        match name {
            "hips" => {
                return Some(match t.torso_basis() {
                    Some((r, u, f)) => {
                        let raw = Mat3::from_cols(r, u, f);
                        let cal = self.torso_cal?;
                        Target::World(
                            Quat::from_mat3(&(raw * cal.transpose())).normalize(),
                        )
                    }
                    None => Target::Dir(t.shoulder_mid()? - t.pelvis()?),
                });
            }
            "spine" | "chest" | "upperChest" => {
                return Some(Target::Dir(t.shoulder_mid()? - t.pelvis()?));
            }
            "neck" => {
                let dir = t.ear_mid()? - t.shoulder_mid()?;
                return Some(Target::Dir(dir));
            }
            "head" => {
                // With no usable face the head keeps its rest orientation
                // relative to the neck: the ear/shoulder proxy points up the
                // spine, which is not a usable facing direction.
                let (r, u, f) = t.head_basis()?;
                let cal = self.head_cal?;
                let raw = Mat3::from_cols(r, u, f);
                return Some(Target::World(
                    Quat::from_mat3(&(raw * cal.transpose())).normalize(),
                ));
            }
            "leftEye" | "rightEye" => return None,
            // Shoulders stay at rest: the arm rotation is applied on upperArm,
            // and there is no landmark that separates clavicle from humerus.
            "leftShoulder" | "rightShoulder" => return None,
            _ => {}
        }

        // --- limbs ---------------------------------------------------------
        // Each limb bone points from its own joint to the next one. Toes have
        // no landmark of their own, so they keep the rest pose.
        let (from, to) = match name {
            "leftUpperArm" => (t.p(P_LEFT_SHOULDER)?, t.p(P_LEFT_ELBOW)?),
            "rightUpperArm" => (t.p(P_RIGHT_SHOULDER)?, t.p(P_RIGHT_ELBOW)?),
            "leftLowerArm" => (t.p(P_LEFT_ELBOW)?, t.p(P_LEFT_WRIST)?),
            "rightLowerArm" => (t.p(P_RIGHT_ELBOW)?, t.p(P_RIGHT_WRIST)?),
            "leftUpperLeg" => (t.p(P_LEFT_HIP)?, t.p(P_LEFT_KNEE)?),
            "rightUpperLeg" => (t.p(P_RIGHT_HIP)?, t.p(P_RIGHT_KNEE)?),
            "leftLowerLeg" => (t.p(P_LEFT_KNEE)?, t.p(P_LEFT_ANKLE)?),
            "rightLowerLeg" => (t.p(P_RIGHT_KNEE)?, t.p(P_RIGHT_ANKLE)?),
            "leftFoot" => (t.p(P_LEFT_ANKLE)?, t.p(P_LEFT_FOOT_INDEX)?),
            "rightFoot" => (t.p(P_RIGHT_ANKLE)?, t.p(P_RIGHT_FOOT_INDEX)?),
            _ => {
                // --- hands and fingers --------------------------------------
                return self.target_hand(name, t, rig);
            }
        };
        Some(Target::Dir(to - from))
    }

    fn target_hand(&self, name: &str, t: &Targets, rig: &Rig) -> Option<Target> {
        let (side, rest) = if let Some(r) = name.strip_prefix("left") {
            (Side::Left, r)
        } else if let Some(r) = name.strip_prefix("right") {
            (Side::Right, r)
        } else {
            return None;
        };
        let (hand_lms, ok) = match side {
            Side::Left => (&t.left_hand, &t.left_ok),
            Side::Right => (&t.right_hand, &t.right_ok),
        };
        let get = |i: usize| t.h(hand_lms, ok, i);

        if rest == "Hand" {
            // Full palm orientation, with the rest basis taken from the rig.
            let (f, s, n) = t.hand_basis(hand_lms, ok)?;
            let rest_basis = rig_hand_basis(rig, side)?;
            let rest_m = Mat3::from_cols(rest_basis.0, rest_basis.1, rest_basis.2);
            let live_m = Mat3::from_cols(f, s, n);
            let q = Quat::from_mat3(&(live_m * rest_m.transpose()));
            return q.is_finite().then_some(Target::World(q));
        }

        // Finger segments: each bone points at the next landmark along the ray.
        let wrist = get(H_WRIST)?;
        let dir = match (rest, side) {
            ("ThumbMetacarpal", _) => get(H_THUMB_CMC)? - wrist,
            ("ThumbProximal", _) => get(H_THUMB_MCP)? - get(H_THUMB_CMC)?,
            ("ThumbDistal", _) => get(H_THUMB_IP)? - get(H_THUMB_MCP)?,
            ("IndexProximal", _) => get(finger_mcp(0))? - wrist,
            ("IndexIntermediate", _) => get(finger_mcp(0) + 1)? - get(finger_mcp(0))?,
            ("IndexDistal", _) => get(finger_mcp(0) + 2)? - get(finger_mcp(0) + 1)?,
            ("MiddleProximal", _) => get(finger_mcp(1))? - wrist,
            ("MiddleIntermediate", _) => get(finger_mcp(1) + 1)? - get(finger_mcp(1))?,
            ("MiddleDistal", _) => get(finger_mcp(1) + 2)? - get(finger_mcp(1) + 1)?,
            ("RingProximal", _) => get(finger_mcp(2))? - wrist,
            ("RingIntermediate", _) => get(finger_mcp(2) + 1)? - get(finger_mcp(2))?,
            ("RingDistal", _) => get(finger_mcp(2) + 2)? - get(finger_mcp(2) + 1)?,
            ("LittleProximal", _) => get(finger_mcp(3))? - wrist,
            ("LittleIntermediate", _) => get(finger_mcp(3) + 1)? - get(finger_mcp(3))?,
            ("LittleDistal", _) => get(finger_mcp(3) + 2)? - get(finger_mcp(3) + 1)?,
            _ => return None,
        };
        Some(Target::Dir(dir))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Side {
    Left,
    Right,
}

enum Target {
    /// Full orientation, already in world space.
    World(Quat),
    /// Direction in world space; the caller turns it into a shortest-arc local
    /// rotation relative to the rest direction.
    Dir(Vec3),
}

/// Rest palm basis read from the rig: (finger direction, index->little, normal).
fn rig_hand_basis(rig: &Rig, side: Side) -> Option<(Vec3, Vec3, Vec3)> {
    let (hand, middle, index, little) = match side {
        Side::Left => (
            "leftHand",
            "leftMiddleProximal",
            "leftIndexProximal",
            "leftLittleProximal",
        ),
        Side::Right => (
            "rightHand",
            "rightMiddleProximal",
            "rightIndexProximal",
            "rightLittleProximal",
        ),
    };
    let h = rig.world_pos(hand)?;
    let f = (rig.world_pos(middle)? - h).normalize_or_zero();
    let s0 = rig.world_pos(index)? - rig.world_pos(little)?;
    let s = (s0 - f * s0.dot(f)).normalize_or_zero();
    if f == Vec3::ZERO || s == Vec3::ZERO {
        return None;
    }
    let n = f.cross(s);
    Some((f, s, n))
}

/// Shortest-arc rotation from `from` to `to` (both unit length).
#[inline]
fn shortest_arc(from: Vec3, to: Vec3) -> Quat {
    let from = from.normalize_or_zero();
    let to = to.normalize_or_zero();
    if from == Vec3::ZERO || to == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_arc(from, to).normalize()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::VT_BLENDSHAPE_COUNT;

    /// Solves `f` once and then `n` more times, returning the last result.
    /// Assertions about a stepped input use this: the 1EUR filter only moves a
    /// fraction of the way towards a step change on the first frame.
    fn settle(solver: &mut Solver, f: &vt_frame, n: usize) -> VtFrameData {
        let mut out = solver.solve(f).expect("frame solved");
        for _ in 0..n {
            out = solver.solve(f).expect("frame solved");
        }
        out
    }

    /// A rig whose rest pose matches `backend_synthetic.cpp`'s joint layout, so
    /// projecting its rest positions reproduces a landmark stream exactly.
    fn synth_rig_payload() -> RigPayload {
        let mut bones = BTreeMap::new();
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
        put("leftMiddleProximal", [0.0, 0.0, 0.0]);
        put("leftIndexProximal", [0.0, 0.01, 0.0]);
        put("leftLittleProximal", [0.0, -0.01, 0.0]);
        put("rightShoulder", [-0.15, 0.06, 0.0]);
        put("rightUpperArm", [-0.27, 0.0, 0.0]);
        put("rightLowerArm", [-0.25, 0.0, 0.0]);
        put("rightHand", [-0.055, 0.0, 0.0]);
        put("rightMiddleProximal", [0.0, 0.0, 0.0]);
        put("rightIndexProximal", [0.0, 0.01, 0.0]);
        put("rightLittleProximal", [0.0, -0.01, 0.0]);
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

    fn frame() -> vt_frame {
        let mut f = vt_frame::default();
        f.abi_version = crate::ffi::VT_ABI_VERSION;
        f.struct_size = std::mem::size_of::<vt_frame>() as u32;
        f.valid = 1;
        f.image_width = 1280;
        f.image_height = 720;
        f
    }

    /// Projects the rig's rest world positions into a landmark frame.
    fn rest_frame(rig: &Rig) -> vt_frame {
        let aspect = DEFAULT_ASPECT;
        let mut f = frame();
        let at = |n: &str| rig.world_pos(n).unwrap();
        f.pose[P_LEFT_SHOULDER] = project(at("leftUpperArm"), aspect);
        f.pose[P_RIGHT_SHOULDER] = project(at("rightUpperArm"), aspect);
        f.pose[P_LEFT_ELBOW] = project(at("leftLowerArm"), aspect);
        f.pose[P_RIGHT_ELBOW] = project(at("rightLowerArm"), aspect);
        f.pose[P_LEFT_WRIST] = project(at("leftHand"), aspect);
        f.pose[P_RIGHT_WRIST] = project(at("rightHand"), aspect);
        f.pose[P_LEFT_HIP] = project(at("leftUpperLeg"), aspect);
        f.pose[P_RIGHT_HIP] = project(at("rightUpperLeg"), aspect);
        f.pose[P_LEFT_KNEE] = project(at("leftLowerLeg"), aspect);
        f.pose[P_RIGHT_KNEE] = project(at("rightLowerLeg"), aspect);
        f.pose[P_LEFT_ANKLE] = project(at("leftFoot"), aspect);
        f.pose[P_RIGHT_ANKLE] = project(at("rightFoot"), aspect);
        f.pose[P_LEFT_FOOT_INDEX] = project(at("leftToes"), aspect);
        f.pose[P_RIGHT_FOOT_INDEX] = project(at("rightToes"), aspect);
        let head = at("head");
        f.pose[P_NOSE] = project(head + Vec3::new(0.0, 0.05, 0.09), aspect);
        f.pose[P_LEFT_EAR] = project(head + Vec3::new(0.085, 0.03, 0.0), aspect);
        f.pose[P_RIGHT_EAR] = project(head + Vec3::new(-0.085, 0.03, 0.0), aspect);
        f
    }

    #[test]
    fn unproject_inverts_project() {
        let p = Vec3::new(0.21, 1.42, -0.35);
        let lm = project(p, DEFAULT_ASPECT);
        let back = unproject(&lm, DEFAULT_ASPECT);
        assert!((back - p).length() < 1e-5, "{back:?} != {p:?}");
    }

    #[test]
    fn unproject_uses_default_aspect_when_unknown() {
        let lm = project(Vec3::new(0.3, 1.0, 0.2), DEFAULT_ASPECT);
        let a = unproject(&lm, 0.0);
        let b = unproject(&lm, DEFAULT_ASPECT);
        assert!((a - b).length() < 1e-6);
    }

    #[test]
    fn rest_pose_solves_to_identity() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let out = solver.solve(&rest_frame(&rig)).expect("frame solved");
        assert!(!out.bones.is_empty());
        for (name, q) in &out.bones {
            let angle = q.to_axis_angle().1.abs();
            assert!(angle < 1e-3, "{name} rotated by {angle} rad at rest");
        }
    }

    #[test]
    fn quaternions_are_unit_and_finite() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let mut f = rest_frame(&rig);
        // Raise the left arm above the shoulder.
        f.pose[P_LEFT_ELBOW] = project(Vec3::new(0.55, 1.45, 0.0), DEFAULT_ASPECT);
        let out = solver.solve(&f).unwrap();
        for (name, q) in &out.bones {
            assert!(q.is_finite(), "{name} not finite");
            assert!((q.length() - 1.0).abs() < 1e-4, "{name} not unit: {}", q.length());
        }
    }

    #[test]
    fn raised_arm_rotates_upper_arm_only() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let mut f = rest_frame(&rig);
        let shoulder = Vec3::new(0.42, 1.30, 0.0);
        f.pose[P_LEFT_SHOULDER] = project(shoulder, DEFAULT_ASPECT);
        f.pose[P_LEFT_ELBOW] = project(shoulder + Vec3::new(0.0, 0.27, 0.0), DEFAULT_ASPECT);
        f.pose[P_LEFT_WRIST] = project(shoulder + Vec3::new(0.0, 0.52, 0.0), DEFAULT_ASPECT);
        let out = solver.solve(&f).unwrap();
        let upper = out.bones["leftUpperArm"].to_axis_angle().1.abs();
        let lower = out.bones["leftLowerArm"].to_axis_angle().1.abs();
        assert!(upper > 1.0, "upper arm barely moved: {upper}");
        assert!(lower < 1e-3, "lower arm should stay straight: {lower}");
        // The left arm was along +X; it now points +Y.
        let dir = out.bones["leftUpperArm"] * Vec3::X;
        assert!((dir - Vec3::Y).length() < 1e-2, "arm points {dir:?}");
    }

    #[test]
    fn hips_follow_pelvis_displacement() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let rest = rest_frame(&rig);
        let first = solver.solve(&rest).unwrap();
        assert!((first.hips - Vec3::new(0.0, 0.93, 0.0)).length() < 1e-3);

        // Second frame: everything 5 cm higher.
        let mut lifted = rest;
        for lm in lifted.pose.iter_mut() {
            lm.y -= 0.05 * FOCAL;
        }
        // Run a few frames so the 1EUR filter settles.
        let mut out = None;
        for _ in 0..240 {
            out = solver.solve(&lifted);
        }
        let hips = out.unwrap().hips;
        assert!((hips.y - 0.98).abs() < 2e-3, "hips y = {}", hips.y);
    }

    #[test]
    fn invalid_frame_is_ignored() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let mut f = rest_frame(&rig);
        f.valid = 0;
        assert!(solver.solve(&f).is_none());
    }

    #[test]
    fn no_rig_means_no_frame() {
        let mut solver = Solver::new();
        assert!(solver.solve(&frame()).is_none());
    }

    #[test]
    fn missing_landmarks_fall_back_to_rest() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let mut f = rest_frame(&rig);
        for lm in f.pose.iter_mut() {
            lm.visibility = 0.0;
            lm.presence = 0.0;
        }
        let out = solver.solve(&f).unwrap();
        for (name, q) in &out.bones {
            let angle = q.to_axis_angle().1.abs();
            assert!(angle < 1e-3, "{name} moved without landmarks: {angle}");
        }
    }

    #[test]
    fn expressions_are_mapped_from_blendshapes() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let mut f = rest_frame(&rig);
        f.blendshapes = [0.0; VT_BLENDSHAPE_COUNT];
        f.blendshapes[crate::expressions::bs::JAW_OPEN] = 0.8;
        f.blendshapes[crate::expressions::bs::EYE_BLINK_LEFT] = 1.0;
        f.blendshapes[crate::expressions::bs::EYE_BLINK_RIGHT] = 1.0;
        let out = solver.solve(&f).unwrap();
        assert!((out.expressions["aa"] - 0.8).abs() < 1e-6);
        assert!((out.expressions["blink"] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rig_payload_deserializes_camel_case() {
        let json = r#"{"hipsHeight":0.9,"bones":{"hips":[0,0.9,0],"spine":[0,0.05,0]}}"#;
        let p: RigPayload = serde_json::from_str(json).unwrap();
        assert_eq!(p.hips_height, 0.9);
        assert_eq!(p.bones["spine"], [0.0, 0.05, 0.0]);
        let rig = Rig::from_payload(&p);
        assert_eq!(rig.world_pos("spine"), Some(Vec3::new(0.0, 0.95, 0.0)));
    }

    /// Frame with the head landmark cluster (nose and ears) rotated by `q`
    /// about the head joint, the way `backend_synthetic.cpp` moves it.
    fn turned_head_frame(rig: &Rig, q: Quat) -> vt_frame {
        let mut f = rest_frame(rig);
        let pivot = rig.world_pos("head").unwrap();
        let rotate = |p: Vec3| pivot + q * (p - pivot);
        f.pose[P_NOSE] = project(rotate(pivot + Vec3::new(0.0, 0.05, 0.09)), DEFAULT_ASPECT);
        f.pose[P_LEFT_EAR] = project(rotate(pivot + Vec3::new(0.085, 0.03, 0.0)), DEFAULT_ASPECT);
        f.pose[P_RIGHT_EAR] = project(rotate(pivot + Vec3::new(-0.085, 0.03, 0.0)), DEFAULT_ASPECT);
        f
    }

    #[test]
    fn head_turn_rotates_head_locally() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        // Neutral frame first: the head basis is calibrated here.
        solver.solve(&rest_frame(&rig)).unwrap();

        // Turn the head 90 degrees so the nose ends up pointing at +X.
        let yaw = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let out = settle(&mut solver, &turned_head_frame(&rig, yaw), 40);
        let q = out.bones["head"];
        // Local +Z (the rest facing direction) should now point along +X.
        let facing = q * Vec3::Z;
        assert!((facing - Vec3::X).length() < 0.2, "facing {facing:?}");
    }

    #[test]
    fn head_nod_pitches_the_head() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        solver.solve(&rest_frame(&rig)).unwrap();

        // Look down 36 degrees: the whole head cluster pitches forward.
        let nod = Quat::from_rotation_x(std::f32::consts::PI / 5.0);
        let out = settle(&mut solver, &turned_head_frame(&rig, nod), 40);
        let q = out.bones["head"];
        let facing = q * Vec3::Z;
        assert!(facing.y < -0.3, "head should look down, facing {facing:?}");
        assert!(facing.z > 0.5, "and still mostly forward, facing {facing:?}");
    }

    #[test]
    fn uncalibrated_head_is_neutral_on_first_frame() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        let out = solver.solve(&rest_frame(&rig)).unwrap();
        let angle = out.bones["head"].to_axis_angle().1.abs();
        assert!(angle < 1e-3, "first frame head rotated {angle} rad");
    }

    #[test]
    fn leg_bends_follow_knee_landmarks() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        solver.solve(&rest_frame(&rig)).unwrap();

        // Bend the left knee forward: the foot stays put, the knee moves +Z.
        let mut f = rest_frame(&rig);
        let knee = rig.world_pos("leftLowerLeg").unwrap();
        let ankle = rig.world_pos("leftFoot").unwrap();
        f.pose[P_LEFT_KNEE] = project(knee + Vec3::new(0.0, 0.0, 0.25), DEFAULT_ASPECT);
        // Keep the ankle where it is in rest space so the shin must point back.
        f.pose[P_LEFT_ANKLE] = project(ankle, DEFAULT_ASPECT);
        let out = settle(&mut solver, &f, 40);
        let thigh = out.bones["leftUpperLeg"];
        let shin = out.bones["leftLowerLeg"];
        assert!(thigh.to_axis_angle().1.abs() > 0.2, "thigh did not move");
        assert!(shin.to_axis_angle().1.abs() > 0.2, "shin did not move");
        // The lower leg points from knee to ankle: roughly -Y and -Z.
        let shin_dir = shin * Vec3::NEG_Y;
        assert!(shin_dir.z < -0.1, "shin should point back, got {shin_dir:?}");
        // The right leg is untouched.
        let other = out.bones["rightUpperLeg"].to_axis_angle().1.abs();
        assert!(other < 1e-3, "right thigh moved: {other}");
    }

    #[test]
    fn torso_lean_rotates_the_hips() {
        let payload = synth_rig_payload();
        let rig = Rig::from_payload(&payload);
        let mut solver = Solver::new();
        solver.set_rig(rig.clone());
        solver.solve(&rest_frame(&rig)).unwrap();

        // Lean the upper body to the character's left: shoulders shift +X 0.25 m.
        let mut f = rest_frame(&rig);
        for i in [P_LEFT_SHOULDER, P_RIGHT_SHOULDER, P_LEFT_EAR, P_RIGHT_EAR, P_NOSE] {
            let p = unproject(&f.pose[i], DEFAULT_ASPECT) + Vec3::new(0.25, 0.0, 0.0);
            f.pose[i] = project(p, DEFAULT_ASPECT);
        }
        let out = settle(&mut solver, &f, 40);
        // The hips carry the whole torso orientation; the spine chain's world
        // direction is fully implied by the hip frame, so their locals stay
        // near identity while the body leans.
        let up = out.bones["hips"] * Vec3::Y;
        assert!(up.x > 0.3, "hips should lean left, got {up:?}");
        let spine_local = out.bones["spine"].to_axis_angle().1.abs();
        assert!(spine_local < 0.2, "spine should not add lean, got {spine_local}");
        // And after enough frames the lean is stable (calibrated, no drift).
        let mut last = out.bones["hips"];
        for _ in 0..120 {
            last = solver.solve(&f).unwrap().bones["hips"];
        }
        assert!((last * Vec3::Y).x > 0.3, "hips returned to rest");
    }
}
