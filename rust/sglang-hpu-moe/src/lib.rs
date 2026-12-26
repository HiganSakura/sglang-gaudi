//! Native MoE engine for single-card DeepSeek-V4.1 on Gaudi.
//!
//! Stage 0 holds the CPU expert lane (a missed routed expert computed on the host, straight from the checkpoint's MXFP4
//! tensors, instead of being paged onto the card) and the Synapse bindings the per-layer launch chain will use.

pub mod aot;
pub mod checkpoint;
pub mod lane;
pub mod mailbox;
pub mod mxfp4;
pub mod program;
pub mod replay;
pub mod spin;
pub mod synapse;

#[cfg(feature = "python")]
mod python;
