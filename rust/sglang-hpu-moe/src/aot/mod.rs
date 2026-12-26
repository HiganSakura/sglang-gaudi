//! Hot-path graphs compiled ahead of time, with no card: built here through the Synapse graph API, compiled by
//! `synGraphCompile` for Gaudi2 and written with `synRecipeSerialize`; a serving process reads them back and launches
//! them at the addresses of its own tensors. Nothing on the hot path is traced or compiled while serving.

pub mod h3;
pub mod ops;
pub mod qwen;
pub mod qwen4;
pub mod qwen4_decode;
pub mod qwen_prefill;
pub mod runtime;

pub use runtime::{LaunchTensor, Program, Recipe};
