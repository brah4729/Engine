//! Maps MediaPipe's 52 face blendshapes onto VRM 1.0 expression presets.
//!
//! MediaPipe gives one score per facial action unit; VRM presets are coarse
//! emotional states plus five vowels. The mapping below is deliberately simple
//! and defensible: each preset is a weighted mix of the action units that
//! anatomically produce it. Scores are clamped to `[0, 1]` and tiny weights are
//! dropped so the renderer does not accumulate float noise.

use std::collections::BTreeMap;

use crate::ffi::VT_BLENDSHAPE_COUNT;

/// Indices into `vt_frame::blendshapes`, matching MediaPipe's canonical order
/// (also mirrored in `backend.h::BlendshapeIndex`).
pub mod bs {
    pub const BROW_DOWN_LEFT: usize = 1;
    pub const BROW_DOWN_RIGHT: usize = 2;
    pub const BROW_INNER_UP: usize = 3;
    pub const CHEEK_SQUINT_LEFT: usize = 7;
    pub const CHEEK_SQUINT_RIGHT: usize = 8;
    pub const EYE_BLINK_LEFT: usize = 9;
    pub const EYE_BLINK_RIGHT: usize = 10;
    pub const EYE_LOOK_DOWN_LEFT: usize = 11;
    pub const EYE_LOOK_DOWN_RIGHT: usize = 12;
    pub const EYE_LOOK_IN_LEFT: usize = 13;
    pub const EYE_LOOK_IN_RIGHT: usize = 14;
    pub const EYE_LOOK_OUT_LEFT: usize = 15;
    pub const EYE_LOOK_OUT_RIGHT: usize = 16;
    pub const EYE_LOOK_UP_LEFT: usize = 17;
    pub const EYE_LOOK_UP_RIGHT: usize = 18;
    pub const EYE_SQUINT_LEFT: usize = 19;
    pub const EYE_SQUINT_RIGHT: usize = 20;
    pub const EYE_WIDE_LEFT: usize = 21;
    pub const EYE_WIDE_RIGHT: usize = 22;
    pub const JAW_OPEN: usize = 25;
    pub const MOUTH_FROWN_LEFT: usize = 30;
    pub const MOUTH_FROWN_RIGHT: usize = 31;
    pub const MOUTH_FUNNEL: usize = 32;
    pub const MOUTH_PRESS_LEFT: usize = 36;
    pub const MOUTH_PRESS_RIGHT: usize = 37;
    pub const MOUTH_PUCKER: usize = 38;
    pub const MOUTH_SHRUG_LOWER: usize = 42;
    pub const MOUTH_SMILE_LEFT: usize = 44;
    pub const MOUTH_SMILE_RIGHT: usize = 45;
    pub const MOUTH_STRETCH_LEFT: usize = 46;
    pub const MOUTH_STRETCH_RIGHT: usize = 47;
    pub const MOUTH_UPPER_UP_LEFT: usize = 48;
    pub const MOUTH_UPPER_UP_RIGHT: usize = 49;
}

/// Weights below this are dropped from the emitted expression map.
pub const EPSILON: f32 = 0.01;

#[inline]
fn sat(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn avg(a: f32, b: f32) -> f32 {
    sat(0.5 * (a + b))
}

#[inline]
fn max(a: f32, b: f32) -> f32 {
    sat(if a > b { a } else { b })
}

/// Converts a 52-entry blendshape array into VRM expression preset weights.
///
/// Only presets with a weight `>= EPSILON` are returned; the caller resets the
/// expression manager each frame, so absent keys mean zero.
pub fn map_blendshapes(scores: &[f32; VT_BLENDSHAPE_COUNT]) -> BTreeMap<String, f32> {
    let s = |i: usize| sat(scores[i]);

    let blink_l = s(bs::EYE_BLINK_LEFT);
    let blink_r = s(bs::EYE_BLINK_RIGHT);
    let smile = avg(s(bs::MOUTH_SMILE_LEFT), s(bs::MOUTH_SMILE_RIGHT));
    let squint = avg(s(bs::EYE_SQUINT_LEFT), s(bs::EYE_SQUINT_RIGHT));
    let cheek = avg(s(bs::CHEEK_SQUINT_LEFT), s(bs::CHEEK_SQUINT_RIGHT));
    let brow_down = avg(s(bs::BROW_DOWN_LEFT), s(bs::BROW_DOWN_RIGHT));
    let brow_up = s(bs::BROW_INNER_UP);
    let frown = avg(s(bs::MOUTH_FROWN_LEFT), s(bs::MOUTH_FROWN_RIGHT));
    let wide = avg(s(bs::EYE_WIDE_LEFT), s(bs::EYE_WIDE_RIGHT));
    let jaw = s(bs::JAW_OPEN);
    let funnel = s(bs::MOUTH_FUNNEL);
    let pucker = s(bs::MOUTH_PUCKER);
    let stretch = avg(s(bs::MOUTH_STRETCH_LEFT), s(bs::MOUTH_STRETCH_RIGHT));
    let upper_up = avg(s(bs::MOUTH_UPPER_UP_LEFT), s(bs::MOUTH_UPPER_UP_RIGHT));
    let press = avg(s(bs::MOUTH_PRESS_LEFT), s(bs::MOUTH_PRESS_RIGHT));

    // A smile also raises the cheeks and narrows the eyes, so fold a little of
    // each into `happy` and keep the rest for `relaxed`.
    let happy = sat(0.85 * smile + 0.15 * cheek);
    let relaxed = sat(0.55 * squint + 0.25 * smile * (1.0 - happy));
    // Surprise is brows up plus eyes wide; fear and anger both narrow the eyes,
    // so they are kept separate from the blink channel.
    let surprised = sat(0.6 * wide + 0.4 * brow_up);
    let angry = sat(0.8 * brow_down + 0.2 * press);
    let sad = sat(0.7 * frown + 0.3 * brow_up * (1.0 - surprised));

    // Vowels: `jawOpen` is the main articulator, the lip shapes disambiguate.
    let aa = sat(jaw);
    let oh = sat(jaw.min(funnel) * 1.2);
    let ou = sat(pucker * (0.6 + 0.4 * jaw));
    let ee = sat(stretch * 0.8);
    let ih = sat(upper_up * 0.6 + stretch * 0.2);

    // Gaze: VRM only has one look axis per preset, so left/right take the
    // average of both eyes while up/down do the same.
    let look_left = max(s(bs::EYE_LOOK_OUT_LEFT), s(bs::EYE_LOOK_IN_RIGHT));
    let look_right = max(s(bs::EYE_LOOK_OUT_RIGHT), s(bs::EYE_LOOK_IN_LEFT));
    let look_up = avg(s(bs::EYE_LOOK_UP_LEFT), s(bs::EYE_LOOK_UP_RIGHT));
    let look_down = avg(s(bs::EYE_LOOK_DOWN_LEFT), s(bs::EYE_LOOK_DOWN_RIGHT));

    let mut out = BTreeMap::new();
    let mut push = |name: &str, v: f32| {
        if v >= EPSILON {
            out.insert(name.to_string(), sat(v));
        }
    };
    push("blink", avg(blink_l, blink_r));
    push("blinkLeft", blink_l);
    push("blinkRight", blink_r);
    push("happy", happy);
    push("relaxed", relaxed);
    push("surprised", surprised);
    push("angry", angry);
    push("sad", sad);
    push("aa", aa);
    push("ih", ih);
    push("ou", ou);
    push("ee", ee);
    push("oh", oh);
    push("lookUp", look_up);
    push("lookDown", look_down);
    push("lookLeft", look_left);
    push("lookRight", look_right);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn zeros() -> [f32; VT_BLENDSHAPE_COUNT] {
        [0.0; VT_BLENDSHAPE_COUNT]
    }

    #[test]
    fn neutral_input_produces_no_expressions() {
        assert!(map_blendshapes(&zeros()).is_empty());
    }

    #[test]
    fn blink_drives_both_sides() {
        let mut s = zeros();
        s[bs::EYE_BLINK_LEFT] = 1.0;
        s[bs::EYE_BLINK_RIGHT] = 1.0;
        let m = map_blendshapes(&s);
        assert_eq!(m.get("blink"), Some(&1.0));
        assert_eq!(m.get("blinkLeft"), Some(&1.0));
        assert_eq!(m.get("blinkRight"), Some(&1.0));
    }

    #[test]
    fn single_side_blink_stays_lateral() {
        let mut s = zeros();
        s[bs::EYE_BLINK_LEFT] = 1.0;
        let m = map_blendshapes(&s);
        assert_eq!(m.get("blinkLeft"), Some(&1.0));
        assert_eq!(m.get("blink"), Some(&0.5));
    }

    #[test]
    fn jaw_open_drives_aa() {
        let mut s = zeros();
        s[bs::JAW_OPEN] = 0.75;
        let m = map_blendshapes(&s);
        assert!((m["aa"] - 0.75).abs() < 1e-6);
    }

    #[test]
    fn smile_drives_happy() {
        let mut s = zeros();
        s[bs::MOUTH_SMILE_LEFT] = 0.8;
        s[bs::MOUTH_SMILE_RIGHT] = 0.8;
        let m = map_blendshapes(&s);
        assert!(m["happy"] > 0.6, "happy={}", m["happy"]);
    }

    #[test]
    fn out_of_range_and_nan_scores_are_clamped() {
        let mut s = zeros();
        s[bs::JAW_OPEN] = 5.0;
        s[bs::EYE_BLINK_LEFT] = f32::NAN;
        let m = map_blendshapes(&s);
        assert_eq!(m.get("aa"), Some(&1.0));
        assert!(!m.contains_key("blinkLeft"));
        for v in m.values() {
            assert!(v.is_finite() && (0.0..=1.0).contains(v));
        }
    }

    #[test]
    fn weights_are_only_emitted_above_epsilon() {
        let mut s = zeros();
        s[bs::JAW_OPEN] = EPSILON * 0.5;
        assert!(map_blendshapes(&s).is_empty());
    }
}
