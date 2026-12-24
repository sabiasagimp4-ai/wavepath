//! wavepath: spectral, polarised light transport in which every path carries a
//! complex amplitude and an optical path length.  Geometric optics and wave
//! optics differ only in *where the modulus is squared*.
//!
//! Conventions: lengths in mm, wavelengths in nm at the API and mm inside
//! phases, time factor e^{-iwt} (so absorbing media have n + i kappa, kappa>0).
pub mod film;
pub mod math;
pub mod physics;
pub mod scene;
pub mod spectrum;
pub mod transport;
pub mod wave;
