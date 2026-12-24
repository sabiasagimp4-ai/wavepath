//! Following light through a scene.  `carrier` moves complex amplitudes along
//! rays, `families` finds which event sequences carry power, `path` is the
//! incoherent (Stokes/Mueller) Monte Carlo path tracer.
pub mod carrier;
pub mod families;
pub mod path;
pub mod light;
