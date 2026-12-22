//! The 1EUR filter (Casiez, Roussel & Vogel 2012), hand written over `f32`.
//!
//! The filter has two stages: the derivative of the signal is low passed to
//! estimate the current speed, and that speed drives the cutoff of a second low
//! pass on the signal itself. Slow motion is smoothed hard (no jitter), fast
//! motion is smoothed lightly (no lag). The tracker's landmark stream is noisy
//! and occasionally drops frames, so the filter is driven by the real
//! inter-frame `dt` rather than a nominal frame rate.

use glam::Vec3;

#[inline]
fn alpha(cutoff: f32, dt: f32) -> f32 {
    // tau = 1 / (2*pi*fc); alpha = dt / (dt + tau)
    let tau = 1.0 / (std::f32::consts::TAU * cutoff.max(1e-6));
    dt / (dt + tau)
}

/// Single channel 1EUR filter.
#[derive(Debug, Clone)]
pub struct OneEuro {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuro {
    /// `min_cutoff` is the smoothing applied when the signal is still (Hz, lower
    /// = smoother), `beta` is how much the cutoff opens up with speed, and
    /// `d_cutoff` smooths the speed estimate itself.
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff: min_cutoff.max(1e-4),
            beta: beta.max(0.0),
            d_cutoff: d_cutoff.max(1e-4),
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    pub fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
    }

    pub fn filter(&mut self, x: f32, dt: f32) -> f32 {
        let dt = dt.clamp(1e-4, 0.25);
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(x);
            self.dx_prev = 0.0;
            return x;
        };

        // Speed estimate, itself low passed.
        let dx = (x - prev) / dt;
        let a_d = alpha(self.d_cutoff, dt);
        let dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev;
        self.dx_prev = dx_hat;

        // Speed-dependent cutoff.
        let cutoff = self.min_cutoff + self.beta * dx_hat.abs();
        let a = alpha(cutoff, dt);
        let x_hat = a * x + (1.0 - a) * prev;

        self.x_prev = Some(x_hat);
        x_hat
    }
}

/// Three channel 1EUR filter for a vector (landmark position or bone direction).
#[derive(Debug, Clone)]
pub struct Vec3Filter {
    x: OneEuro,
    y: OneEuro,
    z: OneEuro,
}

impl Vec3Filter {
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            x: OneEuro::new(min_cutoff, beta, d_cutoff),
            y: OneEuro::new(min_cutoff, beta, d_cutoff),
            z: OneEuro::new(min_cutoff, beta, d_cutoff),
        }
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.y.reset();
        self.z.reset();
    }

    pub fn filter(&mut self, v: Vec3, dt: f32) -> Vec3 {
        Vec3::new(
            self.x.filter(v.x, dt),
            self.y.filter(v.y, dt),
            self.z.filter(v.z, dt),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_sample_passes_through() {
        let mut f = OneEuro::new(1.0, 0.0, 1.0);
        assert_eq!(f.filter(0.42, 0.016), 0.42);
    }

    #[test]
    fn constant_signal_is_preserved() {
        let mut f = OneEuro::new(1.0, 0.5, 1.0);
        let mut out = 0.0;
        for _ in 0..200 {
            out = f.filter(3.0, 0.016);
        }
        assert!((out - 3.0).abs() < 1e-3, "got {out}");
    }

    #[test]
    fn step_is_smoothed_but_converges() {
        let mut f = OneEuro::new(1.0, 0.0, 1.0);
        f.filter(0.0, 0.016);
        let first = f.filter(1.0, 0.016);
        assert!(first > 0.0 && first < 0.5, "step jumped: {first}");
        let mut out = first;
        for _ in 0..500 {
            out = f.filter(1.0, 0.016);
        }
        assert!((out - 1.0).abs() < 1e-3, "did not converge: {out}");
    }

    #[test]
    fn higher_beta_tracks_faster() {
        let mut slow = OneEuro::new(1.0, 0.0, 1.0);
        let mut fast = OneEuro::new(1.0, 50.0, 1.0);
        slow.filter(0.0, 0.016);
        fast.filter(0.0, 0.016);
        let s = slow.filter(1.0, 0.016);
        let q = fast.filter(1.0, 0.016);
        assert!(q > s, "beta had no effect: fast={q} slow={s}");
    }

    #[test]
    fn reset_clears_history() {
        let mut f = OneEuro::new(1.0, 0.0, 1.0);
        f.filter(5.0, 0.016);
        f.reset();
        assert_eq!(f.filter(-2.0, 0.016), -2.0);
    }
}
