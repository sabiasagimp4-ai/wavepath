//! Two-dimensional FFT on row-major c32 grids.
use rayon::prelude::*;
use rustfft::{Fft, FftPlanner};
use std::sync::{Arc, Mutex};
pub type C32 = num_complex::Complex<f32>;

static PLANNER: Mutex<Option<FftPlanner<f32>>> = Mutex::new(None);
fn plan(n: usize, inverse: bool) -> Arc<dyn Fft<f32>> {
    let mut g = PLANNER.lock().unwrap();
    let p = g.get_or_insert_with(FftPlanner::new);
    if inverse { p.plan_fft_inverse(n) } else { p.plan_fft_forward(n) }
}
/// Smallest 2^a 3^b 5^c not below n.
pub fn good_size(n: usize) -> usize {
    let mut best = n.next_power_of_two();
    let mut c = 1;
    while c < best {
        let mut b = c;
        while b < best {
            let mut a = b;
            while a < n {
                a *= 2;
            }
            best = best.min(a);
            b *= 3;
        }
        c *= 5;
    }
    best
}
pub fn rows(d: &mut [C32], w: usize, inverse: bool) {
    let f = plan(w, inverse);
    d.par_chunks_mut(w * 16).for_each(|c| {
        let mut s = vec![C32::default(); f.get_inplace_scratch_len()];
        f.process_with_scratch(c, &mut s);
    });
}
/// Transpose of a w-wide grid.
pub fn transpose(a: &[C32], w: usize) -> Vec<C32> {
    let mut o = vec![C32::default(); a.len()];
    transpose_into(a, w, &mut o);
    o
}
/// Same, into an existing buffer (fresh pages cost more than the transform).
pub fn transpose_into(a: &[C32], w: usize, o: &mut [C32]) {
    let h = a.len() / w;
    const B: usize = 32;
    o.par_chunks_mut(h * B).enumerate().for_each(|(bi, c)| {
        let x0 = bi * B;
        let nb = c.len() / h;
        for y0 in (0..h).step_by(B) {
            for y in y0..(y0 + B).min(h) {
                let r = &a[y * w + x0..y * w + x0 + nb];
                for (x, v) in r.iter().enumerate() {
                    c[x * h + y] = *v;
                }
            }
        }
    });
}
/// Unnormalised transform of `d`; the transposed result replaces `d`, `tmp` is
/// scratch of any size.
pub fn fft2_swap(d: &mut Vec<C32>, tmp: &mut Vec<C32>, w: usize, inverse: bool) {
    let h = d.len() / w;
    rows(d, w, inverse);
    tmp.resize(d.len(), C32::default());
    transpose_into(d, w, tmp);
    rows(tmp, h, inverse);
    std::mem::swap(d, tmp);
}
/// Unnormalised transform; the result is transposed (x major).
pub fn fft2_t(mut d: Vec<C32>, w: usize, inverse: bool) -> Vec<C32> {
    let h = d.len() / w;
    rows(&mut d, w, inverse);
    let mut t = transpose(&d, w);
    drop(d);
    rows(&mut t, h, inverse);
    t
}
/// Frequency index of bin i of n, in -n/2..n/2.
pub fn freq(i: usize, n: usize) -> f64 {
    if 2 * i < n { i as f64 } else { i as f64 - n as f64 }
}
