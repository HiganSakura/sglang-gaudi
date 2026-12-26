//! Habana Synapse: the generated C bindings and the few safe helpers the launch chain needs.

#![allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]

pub mod ffi {
    include!(concat!(env!("OUT_DIR"), "/synapse.rs"));
}

/// The kernels' node parameters (`perf_lib_layer_params.h`): `params::root::ns_Sdpa::ParamsV7` and so on.
pub mod params {
    include!(concat!(env!("OUT_DIR"), "/kernel_params.rs"));
}

use std::ffi::CString;

pub use ffi::{synDeviceId, synEventHandle, synRecipeHandle, synStreamHandle};

#[derive(Debug)]
pub struct SynapseError {
    pub call: &'static str,
    pub status: ffi::synStatus,
}

impl std::fmt::Display for SynapseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} failed with synStatus {}", self.call, self.status)
    }
}

impl std::error::Error for SynapseError {}

pub type Result<T> = std::result::Result<T, SynapseError>;

pub fn check(call: &'static str, status: ffi::synStatus) -> Result<()> {
    if status == ffi::synSuccess { Ok(()) } else { Err(SynapseError { call, status }) }
}

/// A graph under construction: persistent tensors (each in its own persistent section) and TPC nodes.
pub struct GraphBuilder {
    pub graph: ffi::synGraphHandle,
    names: Vec<CString>,
}

impl GraphBuilder {
    pub fn new() -> Result<Self> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: plain C constructor with an out-pointer.
        check("synGraphCreate", unsafe { ffi::synGraphCreate(&mut graph, ffi::synDeviceGaudi2) })?;
        Ok(Self { graph, names: Vec::new() })
    }

    /// A persistent tensor of `sizes` (innermost first, Synapse's order) and `dtype`, bound by name at launch.
    pub fn persistent(&mut self, name: &str, dtype: ffi::synDataType, sizes: &[u64]) -> Result<ffi::synTensor> {
        self.tensor(ffi::DATA_TENSOR, name, dtype, sizes)
    }

    /// A tensor the kernels read straight from host memory mapped to the card (`synHostMap`); launched as a
    /// HOST_TO_DEVICE_TENSOR at the host address. A DATA_TENSOR at a host address fails the launch's HBM range check.
    pub fn host_mapped(&mut self, name: &str, dtype: ffi::synDataType, sizes: &[u64]) -> Result<ffi::synTensor> {
        let tensor = self.tensor(ffi::HOST_TO_DEVICE_TENSOR, name, dtype, sizes)?;
        // The compile needs a host pointer; the launch supplies the real one.
        let mut placeholder = [0u8; 1];
        // SAFETY: the buffer is copied (last argument) before the call returns.
        check("synTensorSetHostPtr", unsafe {
            ffi::synTensorSetHostPtr(tensor, placeholder.as_mut_ptr().cast(), 1, dtype, true)
        })?;
        Ok(tensor)
    }

    fn tensor(&mut self, kind: ffi::synTensorType, name: &str, dtype: ffi::synDataType, sizes: &[u64]) -> Result<ffi::synTensor> {
        // The C tensor API: `synTensorDescriptor` is defined only for C++ (`synapse_common_types.hpp`).
        let name = CString::new(name).unwrap();
        let mut geometry = ffi::synTensorGeometry { dims: sizes.len() as u32, ..Default::default() };
        geometry.sizes[..sizes.len()].copy_from_slice(sizes);
        let mut section = std::ptr::null_mut();
        let mut tensor = std::ptr::null_mut();
        // SAFETY: the geometry and the name outlive the calls; the graph is live.
        unsafe {
            check("synTensorHandleCreate", ffi::synTensorHandleCreate(&mut tensor, self.graph, kind, name.as_ptr()))?;
            check("synTensorSetGeometry", ffi::synTensorSetGeometry(tensor, &geometry, ffi::synGeometrySizes))?;
            check("synTensorSetDeviceDataType", ffi::synTensorSetDeviceDataType(tensor, dtype))?;
            check("synSectionCreate", ffi::synSectionCreate(&mut section, 0, self.graph))?;
            check("synSectionSetPersistent", ffi::synSectionSetPersistent(section, true))?;
            check("synTensorAssignToSection", ffi::synTensorAssignToSection(tensor, section, 0))?;
        }
        self.names.push(name);
        Ok(tensor)
    }

    pub fn node(&mut self, guid: &str, name: &str, inputs: &[ffi::synTensor], outputs: &[ffi::synTensor]) -> Result<()> {
        self.create_node(guid, name, inputs, outputs, std::ptr::null(), 0)
    }

    /// A node with its kernel's parameter struct (`params::root::ns_...`). A null input is an absent optional operand.
    pub fn node_with<P: Copy>(
        &mut self,
        guid: &str,
        name: &str,
        inputs: &[ffi::synTensor],
        outputs: &[ffi::synTensor],
        params: &P,
    ) -> Result<()> {
        self.create_node(guid, name, inputs, outputs, (params as *const P).cast(), std::mem::size_of::<P>() as u32)
    }

    /// A tensor internal to the graph: no section, the compiler places it in the recipe's workspace.
    pub fn intermediate(&mut self, name: &str, dtype: ffi::synDataType, sizes: &[u64]) -> Result<ffi::synTensor> {
        let c_name = CString::new(name).unwrap();
        let mut geometry = ffi::synTensorGeometry { dims: sizes.len() as u32, ..Default::default() };
        geometry.sizes[..sizes.len()].copy_from_slice(sizes);
        let mut tensor = std::ptr::null_mut();
        // SAFETY: the geometry and the name outlive the calls; the graph is live.
        unsafe {
            check("synTensorHandleCreate", ffi::synTensorHandleCreate(&mut tensor, self.graph, ffi::DATA_TENSOR, c_name.as_ptr()))?;
            check("synTensorSetGeometry", ffi::synTensorSetGeometry(tensor, &geometry, ffi::synGeometrySizes))?;
            check("synTensorSetDeviceDataType", ffi::synTensorSetDeviceDataType(tensor, dtype))?;
        }
        self.names.push(c_name);
        Ok(tensor)
    }

    fn create_node(
        &mut self,
        guid: &str,
        name: &str,
        inputs: &[ffi::synTensor],
        outputs: &[ffi::synTensor],
        params: *const std::ffi::c_void,
        params_size: u32,
    ) -> Result<()> {
        let guid = CString::new(guid).unwrap();
        let name = CString::new(name).unwrap();
        // SAFETY: the tensor arrays, the parameter struct and the strings outlive the call (Synapse copies them).
        check("synNodeCreate", unsafe {
            ffi::synNodeCreate(
                self.graph,
                inputs.as_ptr(),
                outputs.as_ptr(),
                inputs.len() as u32,
                outputs.len() as u32,
                params,
                params_size,
                guid.as_ptr(),
                name.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })?;
        self.names.push(guid);
        self.names.push(name);
        Ok(())
    }

    pub fn compile(self, name: &str) -> Result<ffi::synRecipeHandle> {
        let name = CString::new(name).unwrap();
        let mut recipe = std::ptr::null_mut();
        // SAFETY: the graph is complete; the recipe is independent of it once compiled.
        unsafe {
            check("synGraphCompile", ffi::synGraphCompile(&mut recipe, self.graph, name.as_ptr(), std::ptr::null()))?;
            check("synGraphDestroy", ffi::synGraphDestroy(self.graph))?;
        }
        Ok(recipe)
    }
}
