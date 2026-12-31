//! Spectral power distributions on one grid, and the CIE 1931 observer.

/// The grid's first wavelength, in nm.
pub const START: f64 = 380.0;
/// The grid's step, in nm.
pub const STEP: f64 = 5.0;
/// Samples on the grid: 380, 385, …, 780 nm.
pub const LEN: usize = 81;

/// A spectral distribution (power, reflectance or sensitivity) sampled on
/// the grid, 380–780 nm at 5 nm: rawtoaces-data's own.
#[derive(Debug, Clone, PartialEq)]
pub struct Spd(pub [f64; LEN]);

impl Spd {
    /// The wavelength of sample `i`, in nm.
    pub fn wavelength(i: usize) -> f64 {
        START + STEP * i as f64
    }

    /// `f` at every grid wavelength.
    pub fn from_fn(f: impl Fn(f64) -> f64) -> Spd {
        Spd(std::array::from_fn(|i| f(Spd::wavelength(i))))
    }

    /// Samples at ascending wavelengths `nm`, taken onto the grid by linear
    /// interpolation between the two samples either side (a grid point that
    /// is a sample is that sample exactly). A grid point outside the
    /// samples' range is an error: nothing is extrapolated.
    pub fn resample(nm: &[f64], values: &[f64]) -> Result<Spd, String> {
        if nm.len() != values.len() || nm.len() < 2 {
            return Err(format!(
                "{} wavelengths and {} values",
                nm.len(),
                values.len()
            ));
        }
        if nm.array_windows().any(|[a, b]| b <= a) {
            return Err("the wavelengths are not ascending".into());
        }
        let mut out = [0.0; LEN];
        for (i, v) in out.iter_mut().enumerate() {
            let w = Spd::wavelength(i);
            let k = nm.partition_point(|&x| x < w);
            *v = if k < nm.len() && nm[k] == w {
                values[k]
            } else if k == 0 || k == nm.len() {
                return Err(format!(
                    "{w} nm lies outside the samples ({}–{} nm)",
                    nm[0],
                    nm[nm.len() - 1]
                ));
            } else {
                let t = (w - nm[k - 1]) / (nm[k] - nm[k - 1]);
                values[k - 1] + t * (values[k] - values[k - 1])
            };
        }
        Ok(Spd(out))
    }

    /// The sample at `nm`, which must be a grid wavelength.
    pub fn at(&self, nm: f64) -> f64 {
        let i = ((nm - START) / STEP).round() as usize;
        assert_eq!(Spd::wavelength(i), nm, "{nm} nm is not on the grid");
        self.0[i]
    }

    /// Wavelength by wavelength.
    pub fn times(&self, other: &Spd) -> Spd {
        Spd(std::array::from_fn(|i| self.0[i] * other.0[i]))
    }

    pub fn scaled(&self, k: f64) -> Spd {
        Spd(self.0.map(|v| v * k))
    }

    /// `Σ self(λ) other(λ)` over the grid (the 5 nm step left out: every
    /// use here is a ratio).
    pub fn dot(&self, other: &Spd) -> f64 {
        self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum()
    }
}

/// The CIE 1931 2° standard colorimetric observer on the grid.
#[derive(Debug, Clone)]
pub struct Observer {
    pub x: Spd,
    pub y: Spd,
    pub z: Spd,
}

impl Observer {
    /// The tristimulus values of a stimulus (a light, or a light times a
    /// reflectance), by summation at 5 nm (CIE 015:2018 §7.1), unscaled.
    pub fn tristimulus(&self, stimulus: &Spd) -> [f64; 3] {
        [
            stimulus.dot(&self.x),
            stimulus.dot(&self.y),
            stimulus.dot(&self.z),
        ]
    }

    /// The XYZ of reflectance `r` under `light`, scaled so that the perfect
    /// reflector under that light has `Y = 1`.
    pub fn xyz(&self, light: &Spd, r: &Spd) -> [f64; 3] {
        let k = 1.0 / light.dot(&self.y);
        self.tristimulus(&light.times(r)).map(|v| v * k)
    }

    /// The light's own white (the perfect reflector), `Y = 1`.
    pub fn white(&self, light: &Spd) -> [f64; 3] {
        self.xyz(light, &Spd([1.0; LEN]))
    }
}

/// CIE 1931 xy of an XYZ.
pub fn xy(xyz: [f64; 3]) -> [f64; 2] {
    let s = xyz[0] + xyz[1] + xyz[2];
    [xyz[0] / s, xyz[1] / s]
}

/// McCamy's correlated colour temperature of a chromaticity (1992): within
/// a few kelvin of the Robertson method between 2000 and 12 500 K, which is
/// all the harness asks of it (naming a light's temperature).
pub fn mccamy_cct(xy: [f64; 2]) -> f64 {
    let n = (xy[0] - 0.3320) / (0.1858 - xy[1]);
    449.0 * n.powi(3) + 3525.0 * n.powi(2) + 6823.3 * n + 5520.33
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resampling_keeps_grid_samples_and_interpolates_between() {
        let nm: Vec<f64> = (0..=50).map(|i| 370.0 + 10.0 * i as f64).collect();
        let values: Vec<f64> = nm.iter().map(|w| 2.0 * w).collect();
        let s = Spd::resample(&nm, &values).unwrap();
        for i in 0..LEN {
            assert_eq!(s.0[i], 2.0 * Spd::wavelength(i));
        }
        assert!(Spd::resample(&nm[2..], &values[2..]).is_err());
    }
}
