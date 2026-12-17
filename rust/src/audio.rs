//! Whisper audio front end. Samples after resampling are always 16 kHz.
use rustfft::{FftPlanner, num_complex::Complex32};
use std::f64::consts::PI;

fn i0(x: f64) -> f64 {
    let mut term = 1.;
    let mut sum = 1.;
    for i in 1..18 {
        term *= (x / (2. * i as f64)).powi(2);
        sum += term;
    }
    sum
}

// Polyphase Kaiser-windowed sinc, matching scipy.signal.resample_poly's default filter.
pub fn pcm(data: &[u8], rate: usize) -> Vec<f32> {
    let x: Vec<_> = data
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.)
        .collect();
    if rate == 16000 {
        return x;
    }
    resample(&x, 16000, rate)
}
pub fn resample(x: &[f32], target: usize, rate: usize) -> Vec<f32> {
    let mut gcd = target;
    let mut b = rate;
    while b != 0 {
        (gcd, b) = (b, gcd % b);
    }
    let (up, down) = (target / gcd, rate / gcd);
    let width = up.max(down) as isize;
    let mut phases = vec![vec![]; up];
    let mut sum = 0.;
    for k in -10 * width..=10 * width {
        let t = k as f64 / width as f64;
        let sinc = if k == 0 {
            1.
        } else {
            (PI * t).sin() / (PI * t)
        };
        let weight = sinc * i0(5. * (1. - t * t / 100.).sqrt());
        sum += weight;
        phases[k.rem_euclid(up as isize) as usize].push((k.div_euclid(up as isize), weight));
    }
    (0..(x.len() * up).div_ceil(down))
        .map(|i| {
            let pos = i * down;
            let total = phases[pos % up]
                .iter()
                .map(|&(offset, w)| {
                    x.get((pos / up).wrapping_add_signed(-offset))
                        .copied()
                        .unwrap_or_default() as f64
                        * w
                })
                .sum::<f64>();
            (total * up as f64 / sum) as f32
        })
        .collect()
}

fn modulated(x: &[f32]) -> bool {
    if x.len() < 4000 {
        return false;
    }
    let mut levels: Vec<_> = x
        .as_chunks::<400>()
        .0
        .iter()
        .map(|c| {
            let mean = c.iter().sum::<f32>() / 400.;
            (c.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 400.).sqrt()
        })
        .collect();
    levels.sort_unstable_by(f32::total_cmp);
    let percentile = |q: f32| {
        let p = (levels.len() - 1) as f32 * q;
        levels[p as usize] * (1. - p.fract()) + levels[p.ceil() as usize] * p.fract()
    };
    percentile(0.95) > 0.0001 && percentile(0.95) > 1.25 * percentile(0.1)
}

pub fn chunks(mut x: &[f32]) -> impl Iterator<Item = &[f32]> {
    std::iter::from_fn(move || {
        if x.is_empty() {
            return None;
        }
        let end = if x.len() > 464000 {
            let quiet = x[336000..448000]
                .as_chunks::<1600>()
                .0
                .iter()
                .map(|c| c.iter().map(|v| v * v).sum::<f32>())
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap()
                .0;
            336800 + quiet * 1600
        } else {
            x.len()
        };
        let (head, tail) = x.split_at(end);
        x = tail;
        Some(head)
    })
    .filter(|c| modulated(c))
}

pub fn mel(x: &[f32]) -> Vec<f32> {
    let filters: Vec<Vec<_>> = include_bytes!("mel.bin")
        .chunks_exact(201 * 4)
        .map(|row| {
            row.as_chunks::<4>()
                .0
                .iter()
                .enumerate()
                .filter_map(|(i, b)| {
                    let w = f32::from_le_bytes(*b);
                    (w != 0.).then_some((i, w))
                })
                .collect()
        })
        .collect();
    let fft = FftPlanner::new().plan_fft_forward(400);
    let hann: [f32; 400] =
        std::array::from_fn(|i| (0.5 - 0.5 * (PI * i as f64 / 200.).cos()) as f32);
    let mut buf = [Complex32::default(); 400];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let mut y = vec![-10f32; 3000 * 80];
    for (t, row) in y.as_chunks_mut::<80>().0.iter_mut().enumerate() {
        if t * 160 >= x.len() + 200 {
            break;
        }
        for (i, v) in buf.iter_mut().enumerate() {
            *v = Complex32::from(
                x.get((t * 160 + i).abs_diff(200))
                    .copied()
                    .unwrap_or_default()
                    * hann[i],
            );
        }
        fft.process_with_scratch(&mut buf, &mut scratch);
        for (out, f) in row.iter_mut().zip(&filters) {
            *out = f
                .iter()
                .map(|&(i, w)| w * buf[i].norm_sqr())
                .sum::<f32>()
                .max(1e-10)
                .log10();
        }
    }
    let floor = y.iter().copied().fold(-10., f32::max) - 8.;
    for v in &mut y {
        *v = (v.max(floor) + 4.) / 4.;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scipy_impulse_response() {
        let mut buf = [0; 192];
        buf[63] = 64;
        for (rate, expected) in [
            (48000, [-0.03313162, 0.13757387, 0.06827611]),
            (44100, [0.01607721, -0.03135559, 0.16360521]),
        ] {
            let y = pcm(&buf, rate);
            for (a, b) in y[9..12].iter().zip(expected) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn mlx_reflected_hann_and_padding() {
        let mut x = [0.; 1600];
        x[80] = 1.;
        let m = mel(&x);
        assert_eq!(m.len(), 240000);
        for (i, target) in [
            (0, 0.4023505),
            (122, 0.5058706),
            (192, -1.3467383),
            (239999, -1.3467383),
        ] {
            assert!((m[i] - target).abs() < 1e-5, "{}", m[i]);
        }
    }

    #[test]
    fn ignores_short_silent_and_stationary() {
        assert_eq!(chunks(&[1.; 3999]).count(), 0);
        assert_eq!(chunks(&[0.; 8000]).count(), 0);
        assert!(!modulated(&[0., 1.].repeat(4000)));
    }

    #[test]
    fn splits_on_pause_without_dropping_samples() {
        let mut x = [0., 1.].repeat(300000);
        for c in x.chunks_mut(4000) {
            c[..800].fill(0.);
        }
        x[352000..353600].fill(0.);
        assert_eq!(
            chunks(&x).map(|c| c.len()).collect::<Vec<_>>(),
            [352800, 247200]
        );
    }
}
