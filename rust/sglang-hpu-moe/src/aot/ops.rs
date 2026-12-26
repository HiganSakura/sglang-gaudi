//! A typed Synapse graph for ahead-of-time compilation: tensors carry their PyTorch shape and dtype, and each op is
//! lowered to the node (GUID, parameters, input order) the PyTorch bridge lowers it to
//! (`3rdparty/gaudi-pytorch-bridge/hpu_ops/backend`), so a graph built here computes what the eager PyTorch path does.
//! Shapes are given in PyTorch order (outermost first); Synapse's innermost-first order is applied here only.

use std::collections::HashMap;
use std::ffi::CString;

use crate::synapse::params::root as kernel;
use crate::synapse::{Result, check, ffi};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    I32,
    I64,
    /// Booleans as the comparison kernels produce them.
    I8,
    /// E4M3.
    Fp8,
}

impl Dtype {
    fn syn(self) -> ffi::synDataType {
        match self {
            Dtype::Bf16 => ffi::syn_type_bf16,
            Dtype::F16 => ffi::syn_type_fp16,
            Dtype::F32 => ffi::syn_type_single,
            Dtype::I32 => ffi::syn_type_int32,
            Dtype::I64 => ffi::syn_type_int64,
            Dtype::I8 => ffi::syn_type_int8,
            Dtype::Fp8 => ffi::syn_type_fp8_143,
        }
    }

    /// The kernel-name suffix.
    fn tag(self) -> &'static str {
        match self {
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
            Dtype::F32 => "f32",
            Dtype::I32 => "i32",
            Dtype::I64 => "i64",
            Dtype::I8 => "i8",
            Dtype::Fp8 => "f8",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub raw: ffi::synTensor,
    /// PyTorch order.
    pub shape: Vec<u64>,
    pub dtype: Dtype,
}

impl Tensor {
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// PyTorch dim (negative counts from the end) to Synapse's innermost-first axis.
    fn axis(&self, dim: i64) -> u32 {
        let rank = self.rank() as i64;
        let dim = if dim < 0 { dim + rank } else { dim };
        assert!((0..rank).contains(&dim), "dim {dim} of a rank-{rank} tensor");
        (rank - 1 - dim) as u32
    }

    fn dim(&self, dim: i64) -> usize {
        let rank = self.rank() as i64;
        (if dim < 0 { dim + rank } else { dim }) as usize
    }
}

/// `sdpa_recomp_fwd`'s knobs: `softmax_mode` a `SdpaSoftmaxMode_t`, `stats` keeps the row statistics (not inference).
#[derive(Clone, Copy, Debug, Default)]
pub struct SdpaOptions {
    pub softmax_mode: u32,
    pub stats: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmParams {
    transpose_a: bool,
    transpose_b: bool,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TransposeParams {
    permutation: [u32; 5],
    tensor_dim: u32,
}

pub struct Graph {
    graph: ffi::synGraphHandle,
    names: Vec<CString>,
    sections: HashMap<usize, ffi::synSectionHandle>,
    // Each persistent tensor's launch name, for naming the copies written in place.
    persistent_names: HashMap<usize, String>,
    count: usize,
    // The unique id of the last node created (`order` takes these).
    last_node: ffi::synNodeId,
}

impl Graph {
    pub fn new() -> Result<Self> {
        let mut graph = std::ptr::null_mut();
        // SAFETY: plain C constructor with an out-pointer.
        check("synGraphCreate", unsafe { ffi::synGraphCreate(&mut graph, ffi::synDeviceGaudi2) })?;
        Ok(Self { graph, names: Vec::new(), sections: HashMap::new(), persistent_names: HashMap::new(), count: 0, last_node: 0 })
    }

    fn create(&mut self, name: &str, dtype: Dtype, shape: &[u64]) -> Result<ffi::synTensor> {
        assert!(shape.len() <= ffi::HABANA_DIM_MAX as usize);
        let c_name = CString::new(name).unwrap();
        let mut geometry = ffi::synTensorGeometry { dims: shape.len() as u32, ..Default::default() };
        for (slot, &size) in geometry.sizes.iter_mut().zip(shape.iter().rev()) {
            *slot = size;
        }
        let mut tensor = std::ptr::null_mut();
        // SAFETY: the geometry and the name outlive the calls; the graph is live.
        unsafe {
            check("synTensorHandleCreate", ffi::synTensorHandleCreate(&mut tensor, self.graph, ffi::DATA_TENSOR, c_name.as_ptr()))?;
            check("synTensorSetGeometry", ffi::synTensorSetGeometry(tensor, &geometry, ffi::synGeometrySizes))?;
            check("synTensorSetDeviceDataType", ffi::synTensorSetDeviceDataType(tensor, dtype.syn()))?;
        }
        self.names.push(c_name);
        Ok(tensor)
    }

    fn assign(&mut self, tensor: ffi::synTensor, section: ffi::synSectionHandle) -> Result<()> {
        // SAFETY: both handles belong to this graph.
        check("synTensorAssignToSection", unsafe { ffi::synTensorAssignToSection(tensor, section, 0) })?;
        self.sections.insert(tensor as usize, section);
        Ok(())
    }

    /// A tensor the launch binds by `name` to the caller's memory.
    pub fn input(&mut self, name: &str, dtype: Dtype, shape: &[u64]) -> Result<Tensor> {
        let raw = self.create(name, dtype, shape)?;
        let mut section = std::ptr::null_mut();
        // SAFETY: an out-pointer and a live graph.
        unsafe {
            check("synSectionCreate", ffi::synSectionCreate(&mut section, 0, self.graph))?;
            check("synSectionSetPersistent", ffi::synSectionSetPersistent(section, true))?;
        }
        self.assign(raw, section)?;
        self.persistent_names.insert(raw as usize, name.to_string());
        Ok(Tensor { raw, shape: shape.to_vec(), dtype })
    }

    /// The written copy of a persistent tensor: the same memory, as the output of an op that updates it in place.
    /// Named `<name>#<n>`; `runtime::Recipe::bind` binds it with its base.
    pub fn written(&mut self, of: &Tensor) -> Result<Tensor> {
        let section = *self.sections.get(&(of.raw as usize)).expect("written() of a non-persistent tensor");
        self.count += 1;
        // A copy of a copy is still named after the tensor the launch binds.
        let base = self.persistent_names[&(of.raw as usize)].clone();
        let raw = self.create(&format!("{base}#{}", self.count), of.dtype, &of.shape)?;
        self.assign(raw, section)?;
        self.persistent_names.insert(raw as usize, base);
        Ok(Tensor { raw, shape: of.shape.clone(), dtype: of.dtype })
    }

    /// A tensor internal to the graph, in the recipe's workspace.
    pub fn tmp(&mut self, dtype: Dtype, shape: &[u64]) -> Result<Tensor> {
        self.count += 1;
        let raw = self.create(&format!("t{}", self.count), dtype, shape)?;
        Ok(Tensor { raw, shape: shape.to_vec(), dtype })
    }

    fn add_node(&mut self, guid: &str, inputs: &[Option<&Tensor>], outputs: &[&Tensor], params: Option<(*const u8, usize)>) -> Result<()> {
        self.count += 1;
        let ins: Vec<ffi::synTensor> = inputs.iter().map(|t| t.map_or(std::ptr::null_mut(), |t| t.raw)).collect();
        let outs: Vec<ffi::synTensor> = outputs.iter().map(|t| t.raw).collect();
        let c_guid = CString::new(guid).unwrap();
        let c_name = CString::new(format!("{guid}_{}", self.count)).unwrap();
        let (ptr, size) = params.unwrap_or((std::ptr::null(), 0));
        // SAFETY: the arrays, parameters and strings outlive the call (Synapse copies them).
        let mut id: ffi::synNodeId = 0;
        check("synNodeCreateWithId", unsafe {
            ffi::synNodeCreateWithId(
                self.graph,
                ins.as_ptr(),
                outs.as_ptr(),
                ins.len() as u32,
                outs.len() as u32,
                ptr.cast(),
                size as u32,
                c_guid.as_ptr(),
                c_name.as_ptr(),
                &mut id,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        })
        .map_err(|e| {
            eprintln!("node {guid}: inputs {:?}, outputs {:?}", inputs.iter().map(|t| t.map(|t| (&t.shape, t.dtype))).collect::<Vec<_>>(),
                      outputs.iter().map(|t| (&t.shape, t.dtype)).collect::<Vec<_>>());
            e
        })?;
        self.last_node = id;
        Ok(())
    }

    /// The unique id of the node created last.
    pub fn last_node(&self) -> ffi::synNodeId {
        self.last_node
    }

    /// Node `after` runs after node `before` (a control edge): what the graph compiler needs between nodes that touch
    /// the same memory through different tensors (`written` copies of one persistent buffer).
    pub fn order(&mut self, before: ffi::synNodeId, after: ffi::synNodeId) -> Result<()> {
        // SAFETY: one id each side, both from this graph.
        check("synNodeDependencySet", unsafe { ffi::synNodeDependencySet(self.graph, &before, &after, 1, 1) })
    }

    /// A node whose outputs are new graph tensors.
    pub fn node<P: Copy>(&mut self, guid: &str, inputs: &[Option<&Tensor>], out: &[(Dtype, &[u64])], params: Option<&P>) -> Result<Vec<Tensor>> {
        let outputs: Vec<Tensor> = out.iter().map(|(d, s)| self.tmp(*d, s)).collect::<Result<_>>()?;
        let refs: Vec<&Tensor> = outputs.iter().collect();
        self.add_node(guid, inputs, &refs, params.map(|p| ((p as *const P).cast(), std::mem::size_of::<P>())))?;
        Ok(outputs)
    }

    /// A node writing into existing tensors.
    pub fn node_into<P: Copy>(&mut self, guid: &str, inputs: &[Option<&Tensor>], outputs: &[&Tensor], params: Option<&P>) -> Result<()> {
        self.add_node(guid, inputs, outputs, params.map(|p| ((p as *const P).cast(), std::mem::size_of::<P>())))
    }

    fn one<P: Copy>(&mut self, guid: &str, inputs: &[Option<&Tensor>], dtype: Dtype, shape: &[u64], params: Option<&P>) -> Result<Tensor> {
        Ok(self.node(guid, inputs, &[(dtype, shape)], params)?.remove(0))
    }

    pub fn compile(self, name: &str) -> Result<ffi::synRecipeHandle> {
        let c_name = CString::new(name).unwrap();
        let mut recipe = std::ptr::null_mut();
        // SAFETY: the graph is complete; the recipe is independent of it once compiled.
        unsafe {
            check("synGraphCompile", ffi::synGraphCompile(&mut recipe, self.graph, c_name.as_ptr(), std::ptr::null()))?;
            check("synGraphDestroy", ffi::synGraphDestroy(self.graph))?;
        }
        Ok(recipe)
    }

    // ---------------- elementwise ----------------

    pub fn cast(&mut self, x: &Tensor, to: Dtype) -> Result<Tensor> {
        if x.dtype == to {
            return Ok(x.clone());
        }
        let params = kernel::ns_CastKernel::Params::default();
        self.one(&format!("cast_{}_to_{}", x.dtype.tag(), to.tag()), &[Some(x)], to, &x.shape.clone(), Some(&params))
    }

    /// `x` cast into the existing tensor `out` (a graph output bound at launch).
    pub fn cast_into(&mut self, x: &Tensor, out: &Tensor) -> Result<()> {
        assert_eq!(x.shape, out.shape);
        if x.dtype == out.dtype {
            return self.node_into::<u8>("memcpy", &[Some(x)], &[out], None);
        }
        let params = kernel::ns_CastKernel::Params::default();
        self.node_into(&format!("cast_{}_to_{}", x.dtype.tag(), out.dtype.tag()), &[Some(x)], &[out], Some(&params))
    }

    /// `x`'s bytes as `to` in `shape` (the last dimension rescaled by the element sizes): the bridge's
    /// `reinterpret_cast` node, no data moved.
    pub fn reinterpret(&mut self, x: &Tensor, to: Dtype, shape: &[u64]) -> Result<Tensor> {
        self.one::<u8>("reinterpret_cast", &[Some(x)], to, shape, None)
    }

    pub fn unary(&mut self, op: &str, x: &Tensor) -> Result<Tensor> {
        self.one::<u8>(&format!("{op}_fwd_{}", x.dtype.tag()), &[Some(x)], x.dtype, &x.shape.clone(), None)
    }

    fn broadcast_shape(a: &Tensor, b: &Tensor) -> Vec<u64> {
        assert_eq!(a.rank(), b.rank(), "elementwise operands of ranks {:?} and {:?}", a.shape, b.shape);
        a.shape
            .iter()
            .zip(&b.shape)
            .map(|(&x, &y)| {
                assert!(x == y || x == 1 || y == 1, "shapes {:?} and {:?} do not broadcast", a.shape, b.shape);
                x.max(y)
            })
            .collect()
    }

    fn with_alpha(&mut self, a: &Tensor, b: &Tensor, mode: kernel::BinaryWithAlphaMode_t) -> Result<Tensor> {
        assert_eq!(a.dtype, b.dtype);
        let shape = Self::broadcast_shape(a, b);
        let mut params = kernel::ns_BinaryWithAlphaKernel::Params::default();
        // The kernel reads alpha in the operands' type.
        match a.dtype {
            Dtype::F32 | Dtype::Bf16 => params.alpha.f = 1.0,
            _ => params.alpha.i = 1,
        }
        params.mode = mode;
        self.one(&format!("binary_with_alpha_fwd_{}", a.dtype.tag()), &[Some(a), Some(b)], a.dtype, &shape, Some(&params))
    }

    pub fn add(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.with_alpha(a, b, kernel::BinaryWithAlphaMode_t_BINARY_WITH_ALPHA_MODE_ADD)
    }

    pub fn sub(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.with_alpha(a, b, kernel::BinaryWithAlphaMode_t_BINARY_WITH_ALPHA_MODE_SUB)
    }

    fn binary(&mut self, guid: &str, a: &Tensor, b: &Tensor, out: Dtype) -> Result<Tensor> {
        let shape = Self::broadcast_shape(a, b);
        self.one::<u8>(guid, &[Some(a), Some(b)], out, &shape, None)
    }

    pub fn mul(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(&format!("mult_fwd_{}", a.dtype.tag()), a, b, a.dtype)
    }

    pub fn div(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(&format!("div_{}", a.dtype.tag()), a, b, a.dtype)
    }

    pub fn maximum(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(&format!("max_fwd_{}", a.dtype.tag()), a, b, a.dtype)
    }

    pub fn minimum(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(&format!("min_fwd_{}", a.dtype.tag()), a, b, a.dtype)
    }

    /// An I32 tensor times a constant.
    pub fn scale_i32(&mut self, x: &Tensor, value: i32) -> Result<Tensor> {
        let ones = vec![1u64; x.rank()];
        let c = self.constant(Dtype::I32, &ones, value as f32)?;
        self.mul(x, &c)
    }

    /// `op` one of greater, less, less_equal, ...; booleans as I8.
    pub fn compare(&mut self, op: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary(&format!("{op}_fwd_{}", a.dtype.tag()), a, b, Dtype::I8)
    }

    pub fn and(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        self.binary("and_fwd_i8", a, b, Dtype::I8)
    }

    pub fn where_(&mut self, cond: &Tensor, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let shape = Self::broadcast_shape(&Self::broadcast_shape_t(cond, a), b);
        self.one::<u8>(&format!("where_fwd_{}", a.dtype.tag()), &[Some(cond), Some(a), Some(b)], a.dtype, &shape, None)
    }

    fn broadcast_shape_t(a: &Tensor, b: &Tensor) -> Tensor {
        Tensor { raw: std::ptr::null_mut(), shape: Self::broadcast_shape(a, b), dtype: a.dtype }
    }

    /// `x` where `mask` (I8) is false, `value` where it is true.
    pub fn masked_fill(&mut self, x: &Tensor, mask: &Tensor, value: f32) -> Result<Tensor> {
        let shape = Self::broadcast_shape(x, mask);
        let mut params = kernel::ns_MaskedFill::Params::default();
        params.value.f = value;
        self.one(&format!("masked_fill_fwd_{}", x.dtype.tag()), &[Some(x), Some(mask)], x.dtype, &shape, Some(&params))
    }

    /// A tensor of `shape` filled with `value`.
    pub fn constant(&mut self, dtype: Dtype, shape: &[u64], value: f32) -> Result<Tensor> {
        let mut params = kernel::ns_ConstantKernel::Params::default();
        match dtype {
            Dtype::F32 | Dtype::Bf16 => params.constant.f = value,
            _ => params.constant.i = value as i32,
        }
        self.one(&format!("constant_{}", dtype.tag()), &[], dtype, shape, Some(&params))
    }

    /// `x` scaled by a constant (as `x * constant`).
    pub fn scale(&mut self, x: &Tensor, value: f32) -> Result<Tensor> {
        let ones = vec![1u64; x.rank()];
        let c = self.constant(x.dtype, &ones, value)?;
        self.mul(x, &c)
    }

    // ---------------- reductions ----------------

    fn reduce(&mut self, op: &str, x: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
        let mut params = kernel::ns_Reduction::ParamsV2::default();
        let mut shape = x.shape.clone();
        for &d in dims {
            params.reductionDimensionMask |= 1 << x.axis(d);
            shape[x.dim(d)] = 1;
        }
        params.keepDim = keepdim;
        if !keepdim {
            let reduced: Vec<usize> = dims.iter().map(|&d| x.dim(d)).collect();
            shape = shape.iter().enumerate().filter(|(i, _)| !reduced.contains(i)).map(|(_, &s)| s).collect();
        }
        self.one(&format!("{op}_multi_dim_fwd_{}", x.dtype.tag()), &[Some(x)], x.dtype, &shape, Some(&params))
    }

    pub fn sum(&mut self, x: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
        self.reduce("reduce_sum", x, dims, keepdim)
    }

    pub fn amax(&mut self, x: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
        self.reduce("reduce_max", x, dims, keepdim)
    }

    // ---------------- data movement ----------------

    pub fn reshape(&mut self, x: &Tensor, shape: &[u64]) -> Result<Tensor> {
        assert_eq!(x.shape.iter().product::<u64>(), shape.iter().product::<u64>(), "reshape {:?} to {:?}", x.shape, shape);
        self.one::<u8>("reshape", &[Some(x)], x.dtype, shape, None)
    }

    /// `x` expanded to `shape` (dims of size 1 repeated).
    pub fn expand(&mut self, x: &Tensor, shape: &[u64]) -> Result<Tensor> {
        if x.shape == shape {
            return Ok(x.clone());
        }
        self.one::<u8>("broadcast", &[Some(x)], x.dtype, shape, None)
    }

    /// `permute(perm)` in PyTorch dims.
    pub fn permute(&mut self, x: &Tensor, perm: &[usize]) -> Result<Tensor> {
        let rank = x.rank();
        assert!(rank <= 5 && perm.len() == rank);
        let mut params = TransposeParams { tensor_dim: rank as u32, ..Default::default() };
        // Synapse axis i of the output is PyTorch dim rank-1-i of the output, which reads input dim perm[that].
        for (axis, slot) in params.permutation.iter_mut().enumerate().take(rank) {
            *slot = (rank - 1 - perm[rank - 1 - axis]) as u32;
        }
        let shape: Vec<u64> = perm.iter().map(|&p| x.shape[p]).collect();
        self.one("transpose", &[Some(x)], x.dtype, &shape, Some(&params))
    }

    /// `x[..., start:end, ...]` along `dim`.
    pub fn slice(&mut self, x: &Tensor, dim: i64, start: u64, end: u64) -> Result<Tensor> {
        let rank = x.rank();
        assert!(rank <= 5);
        let mut params = ffi::synSliceParams::default();
        let mut shape = x.shape.clone();
        for axis in 0..rank {
            params.axes[axis] = axis as u32;
            params.starts[axis] = 0;
            params.ends[axis] = x.shape[rank - 1 - axis] as u32;
            params.steps[axis] = 1;
        }
        let axis = x.axis(dim) as usize;
        params.starts[axis] = start as u32;
        params.ends[axis] = end as u32;
        shape[x.dim(dim)] = end - start;
        self.one("slice", &[Some(x)], x.dtype, &shape, Some(&params))
    }

    pub fn concat(&mut self, xs: &[&Tensor], dim: i64) -> Result<Tensor> {
        let first = xs[0];
        let d = first.dim(dim);
        let mut shape = first.shape.clone();
        shape[d] = xs.iter().map(|x| x.shape[d]).sum();
        let params = ffi::synAxisParams { axis: first.axis(dim) };
        let inputs: Vec<Option<&Tensor>> = xs.iter().map(|x| Some(*x)).collect();
        self.one("concat", &inputs, first.dtype, &shape, Some(&params))
    }

    /// `x.index_select(dim, index)`.
    pub fn index_select(&mut self, x: &Tensor, dim: i64, index: &Tensor) -> Result<Tensor> {
        assert_eq!(index.rank(), 1);
        let mut shape = x.shape.clone();
        shape[x.dim(dim)] = index.shape[0];
        let params = kernel::ns_GatherKernel::Params { axis: x.axis(dim) as i32 };
        self.one(&format!("gather_fwd_{}", x.dtype.tag()), &[Some(x), Some(index)], x.dtype, &shape, Some(&params))
    }

    /// The indices (I32) of the `k` largest elements of the 1-D `x`, in no promised order: Synapse's `topk` node
    /// (a graph-compiler node, not a TPC GUID).
    pub fn topk_indices(&mut self, x: &Tensor, k: u64) -> Result<Tensor> {
        assert_eq!(x.rank(), 1);
        // synapse_common_types.hpp synBeamParams.
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BeamParams {
            bsw: u32,
            axis: u32,
            bottom_k: bool,
            pad1: u8,
            pad2: u16,
        }
        let params = BeamParams { bsw: k as u32, axis: 0, bottom_k: false, pad1: 0, pad2: 0 };
        let mut outs = self.node(
            "topk",
            &[Some(x)],
            &[(x.dtype, &[k]), (Dtype::I32, &[k])],
            Some(&params),
        )?;
        Ok(outs.pop().unwrap())
    }

    /// The `k` largest elements along the last dim of `x` and their indices (I32), largest first: Synapse's `topk`
    /// node (`torch.topk(x, k, dim=-1)`).
    pub fn topk(&mut self, x: &Tensor, k: u64) -> Result<(Tensor, Tensor)> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BeamParams {
            bsw: u32,
            axis: u32,
            bottom_k: bool,
            pad1: u8,
            pad2: u16,
        }
        let params = BeamParams { bsw: k as u32, axis: 0, bottom_k: false, pad1: 0, pad2: 0 };
        let mut shape = x.shape.clone();
        *shape.last_mut().unwrap() = k;
        let mut outs = self.node("topk", &[Some(x)], &[(x.dtype, &shape), (Dtype::I32, &shape)], Some(&params))?;
        let indices = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), indices))
    }

    /// `base.index_copy(dim, index, source)` out of place: a new tensor, `base` with the rows `index` replaced.
    pub fn scatter(&mut self, base: &Tensor, dim: i64, index: &Tensor, source: &Tensor) -> Result<Tensor> {
        let params = kernel::ns_IndexCopy::Params { axis: base.dim(dim) as i32 };
        self.one(&format!("index_copy_fwd_{}", base.dtype.tag()), &[Some(base), Some(index), Some(source)], base.dtype, &base.shape.clone(), Some(&params))
    }

    /// `base.scatter(dim, index, source)` out of place (`index` and `source` of one shape): Synapse's `scatter_fwd`.
    pub fn scatter_dim(&mut self, base: &Tensor, dim: i64, index: &Tensor, source: &Tensor) -> Result<Tensor> {
        let mut params = kernel::ns_ScatterKernel::ParamsReduce::default();
        params._base._base._base.axis = base.axis(dim) as i32;
        self.one(&format!("scatter_fwd_{}", base.dtype.tag()), &[Some(base), Some(index), Some(source)], base.dtype, &base.shape.clone(), Some(&params))
    }

    /// `pool.index_copy_(dim, index, source)` in place (`pool` persistent); returns the written pool.
    pub fn index_copy_(&mut self, pool: &Tensor, dim: i64, index: &Tensor, source: &Tensor) -> Result<Tensor> {
        let written = self.written(pool)?;
        let params = kernel::ns_IndexCopy::Params { axis: pool.dim(dim) as i32 };
        self.node_into(&format!("index_copy_fwd_{}", pool.dtype.tag()), &[Some(pool), Some(index), Some(source)], &[&written], Some(&params))?;
        Ok(written)
    }

    /// `torch.cumsum(x, dim)`.
    pub fn cumsum(&mut self, x: &Tensor, dim: i64) -> Result<Tensor> {
        let params = kernel::ns_CumSumKernel::Params { axis: x.axis(dim) as i32, exclusive: 0, reverse: 0 };
        self.one(&format!("cumsum_fwd_{}", x.dtype.tag()), &[Some(x)], x.dtype, &x.shape.clone(), Some(&params))
    }

    /// Fused attention (`hpu::sdpa_recomp_fwd`, FP32 softmax) of q [B, H, Lq, D] over k/v [B, H, Lk, D] where the I8
    /// `mask` (broadcast to [B, H, Lq, Lk]) is true: (output, row max [B, H, Lq, 1] F32, inverse row sum against it
    /// [B, H, Lq, 1] F32), for merging passes.
    pub fn sdpa_stats(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, mask: &Tensor, scale: f32) -> Result<(Tensor, Tensor, Tensor)> {
        // BF16 exp on the TPC: the softmax, not the MME, bounds prefill attention at head_dim 256 (an 8K-key block
        // 15.9 -> 7.3 ms). The row statistics stay exact enough to merge blocks (1% relative on a layer's output).
        self.sdpa_with_stats(q, k, v, Some(mask), scale, kernel::_SdpaSoftmaxMode_t_SDPA_FAST_SOFTMAX)
    }

    /// `sdpa_stats` with the exact softmax (`FusedSDPA`'s default) and an optional `mask`: I8 true where attended, or
    /// BF16 added to the scores (0 or -inf; far cheaper than I8 at a few thousand queries).
    pub fn sdpa_exact_stats(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f32) -> Result<(Tensor, Tensor, Tensor)> {
        self.sdpa_with_stats(q, k, v, mask, scale, kernel::_SdpaSoftmaxMode_t_SDPA_DEFAULT_SOFTMAX)
    }

    fn sdpa_with_stats(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f32,
        softmax_mode: kernel::SdpaSoftmaxMode_t,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let mut params = kernel::ns_Sdpa::ParamsV7::default();
        params._base._base._base._base._base._base.scale = scale;
        params._base._base._base._base._base._base.is_inference = false; // keep the row statistics
        params._base._base._base._base._base.softmax_mode = softmax_mode;
        params.wl = -1;
        params.wr = -1;
        let (b, h, lq) = (q.shape[0], q.shape[1], q.shape[2]);
        let out_shape = [b, h, lq, *v.shape.last().unwrap()];
        let stat = [b, h, lq, 1];
        let mut inputs: Vec<Option<&Tensor>> = vec![Some(q), Some(k), Some(v), mask, None];
        inputs.extend(std::iter::repeat_n(None, 7));
        let mut outs = self.node(
            &format!("sdpa_recomp_fwd_{}", q.dtype.tag()),
            &inputs,
            &[(q.dtype, &out_shape), (Dtype::F32, &stat), (Dtype::F32, &stat)],
            Some(&params),
        )?;
        let inv_sum = outs.pop().unwrap();
        let row_max = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), row_max, inv_sum))
    }

    /// Inference attention (`FusedSDPA` with recompute and the exact softmax, as `hpu::sdpa_recomp_fwd` lowers it with
    /// no grad) of q [B, H, Lq, D] over k/v [B, H, Lk, D], every key attended: the kernel streams key blocks, so no
    /// score matrix is materialized. (Its valid-sequence-length input is ignored without a causal mask: measured.)
    pub fn sdpa(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Result<Tensor> {
        let mut params = kernel::ns_Sdpa::ParamsV7::default();
        params._base._base._base._base._base._base.scale = scale;
        params._base._base._base._base._base._base.is_inference = true;
        params._base._base._base._base._base.softmax_mode = kernel::_SdpaSoftmaxMode_t_SDPA_DEFAULT_SOFTMAX;
        params.wl = -1;
        params.wr = -1;
        let out_shape = [q.shape[0], q.shape[1], q.shape[2], *v.shape.last().unwrap()];
        // q, k, v, mask, seed, seven unused.
        let mut inputs: Vec<Option<&Tensor>> = vec![Some(q), Some(k), Some(v), None, None];
        inputs.extend(std::iter::repeat_n(None, 7));
        self.one(&format!("sdpa_recomp_fwd_{}", q.dtype.tag()), &inputs, q.dtype, &out_shape, Some(&params))
    }

    /// `sdpa_recomp_fwd` of q [B, H, Lq, D] over k/v [B, H, Lk, D] with `options`' softmax mode and an optional `mask`
    /// (I8 true where attended, or BF16 added to the scores).
    pub fn sdpa_with(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>, scale: f32, options: SdpaOptions) -> Result<Tensor> {
        Ok(self.sdpa_full(q, k, v, mask, scale, options)?.0)
    }

    /// `sdpa_with` returning the output and, with `options.stats`, the row max and the inverse row sum against it
    /// [B, H, Lq, 1] F32.
    pub fn sdpa_full(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        scale: f32,
        options: SdpaOptions,
    ) -> Result<(Tensor, Option<(Tensor, Tensor)>)> {
        let mut params = kernel::ns_Sdpa::ParamsV7::default();
        params._base._base._base._base._base._base.scale = scale;
        params._base._base._base._base._base._base.is_inference = !options.stats;
        params._base._base._base._base._base.softmax_mode = options.softmax_mode as kernel::SdpaSoftmaxMode_t;
        params.wl = -1;
        params.wr = -1;
        let (b, h, lq) = (q.shape[0], q.shape[1], q.shape[2]);
        let out_shape = [b, h, lq, *v.shape.last().unwrap()];
        let mut inputs: Vec<Option<&Tensor>> = vec![Some(q), Some(k), Some(v), mask, None];
        inputs.extend(std::iter::repeat_n(None, 7));
        let guid = format!("sdpa_recomp_fwd_{}", q.dtype.tag());
        if !options.stats {
            return Ok((self.one(&guid, &inputs, q.dtype, &out_shape, Some(&params))?, None));
        }
        let stat = [b, h, lq, 1];
        let mut outs = self.node(&guid, &inputs, &[(q.dtype, &out_shape), (Dtype::F32, &stat), (Dtype::F32, &stat)], Some(&params))?;
        let inv_sum = outs.pop().unwrap();
        let row_max = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), Some((row_max, inv_sum))))
    }

    /// FP8 inference attention (`fp8_sdpa_recomp_fwd`, `sdpa_recomp_fwd_hf8`): E4M3 q, k, v [B, H, L, D] with their
    /// per-tensor dequantization scales [1] F32; the probabilities are quantized for the PV product at 240 (they are
    /// at most 1). Output BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn sdpa_fp8(&mut self, q: &Tensor, k: &Tensor, v: &Tensor, q_scale: &Tensor, k_scale: &Tensor, v_scale: &Tensor, scale: f32, options: SdpaOptions) -> Result<Tensor> {
        let mut params = kernel::ns_Sdpa::ParamsV7::default();
        params._base._base._base._base._base._base.scale = scale;
        params._base._base._base._base._base._base.is_inference = true;
        params._base._base._base._base._base.softmax_mode = options.softmax_mode as kernel::SdpaSoftmaxMode_t;
        // SdpaFlags_t (perf_lib_layer_params.h; not bound): D_SCALE_Q, D_SCALE_K, D_SCALE_V, Q_SCALE_S, D_SCALE_S.
        params._base._base._base._base.flags = (1 << 8) | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 13);
        params.wl = -1;
        params.wr = -1;
        let s_quant = self.constant(Dtype::F32, &[1], 240.0)?;
        let s_dequant = self.constant(Dtype::F32, &[1], 1.0 / 240.0)?;
        let out_shape = [q.shape[0], q.shape[1], q.shape[2], *v.shape.last().unwrap()];
        // q, k, v, mask, seed, d_scale_q, d_scale_k, d_scale_v, q_scale_s, q_scale_o, d_scale_s, valid_seq_len.
        let inputs: Vec<Option<&Tensor>> =
            vec![Some(q), Some(k), Some(v), None, None, Some(q_scale), Some(k_scale), Some(v_scale), Some(&s_quant), None, Some(&s_dequant), None];
        self.one("sdpa_recomp_fwd_hf8", &inputs, Dtype::Bf16, &out_shape, Some(&params))
    }

    /// MiniMax-H3's `minimax_h3_exp2_rows_f16` (csrc/hpu/minimax_h3): FP16 log2-unit `scores` [B, H, R, L]
    /// (L <= 131072) -> (2^(scores - row max) BF16 [B, H, R, L], their row sums F32 [B, H, R, 1]); keys from `live`
    /// (I32 [1]) on are excluded and get 0.
    pub fn exp2_rows(&mut self, scores: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor)> {
        self.exp2_rows_guid("minimax_h3_exp2_rows_f16", scores, live)
    }

    /// MiniMax-H3's `minimax_h3_exp2_shift_f16` (csrc/hpu/minimax_h3, experimental library): FP16 log2-unit `scores`
    /// [B, H, R, L] (L a multiple of 640) and a per-row `shift` F32 [B, H, R, 1] -> (2^(scores - shift) BF16
    /// [B, H, R, L], each 640-key group's largest live score F32 [B, H, R, L / 640]); keys from `live` on get 0.
    pub fn exp2_shift(&mut self, scores: &Tensor, shift: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut max_shape = scores.shape.clone();
        *max_shape.last_mut().unwrap() /= 640;
        let mut outs = self.node::<u8>(
            "minimax_h3_exp2_shift_f16",
            &[Some(scores), Some(shift), Some(live)],
            &[(Dtype::Bf16, &scores.shape), (Dtype::F32, &max_shape)],
            None,
        )?;
        let group_max = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), group_max))
    }

    /// MiniMax-H3's `minimax_h3_exp2_cols_f16` over a transposed score tile `scores_t` [K, Q] FP16 (Q a multiple of
    /// 128): (probabilities transposed BF16 [K, Q], sums F32 [Q], maxima F32 [Q]); keys from `live` on get 0. The
    /// kernel writes sums and maxima as [Q / 128, 2, 64] (even, odd queries of each 128); interleaved back here.
    pub fn exp2_cols(&mut self, scores_t: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        self.exp2_cols_guid("minimax_h3_exp2_cols_f16", scores_t, live)
    }

    /// `exp2_cols` over a named kernel GUID (`minimax_h3_exp2_cols_lin_f16`: 2^x linear in the mantissa).
    pub fn exp2_cols_guid(&mut self, guid: &str, scores_t: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (keys, queries) = (scores_t.shape[0], scores_t.shape[1]);
        assert!(scores_t.rank() == 2 && queries % 128 == 0, "exp2_cols takes [K, Q], Q a multiple of 128");
        let split = [queries / 128, 2, 64];
        let mut outs = self.node::<u8>(
            guid,
            &[Some(scores_t), Some(live)],
            &[(Dtype::Bf16, &[keys, queries]), (Dtype::F32, &split), (Dtype::F32, &split)],
            None,
        )?;
        let maxima = outs.pop().unwrap();
        let sums = outs.pop().unwrap();
        let natural = |g: &mut Self, x: &Tensor| -> Result<Tensor> {
            let x = g.permute(x, &[0, 2, 1])?;
            g.reshape(&x, &[queries])
        };
        let (sums, maxima) = (natural(self, &sums)?, natural(self, &maxima)?);
        Ok((outs.pop().unwrap(), sums, maxima))
    }

    /// `exp2_cols` with the probabilities written into `probs_t` (a persistent tensor or its `written` copy): (sums,
    /// maxima, the kernel node's id).
    pub fn exp2_cols_into(
        &mut self,
        guid: &str,
        scores_t: &Tensor,
        live: &Tensor,
        probs_t: &Tensor,
    ) -> Result<(Tensor, Tensor, ffi::synNodeId)> {
        let (keys, queries) = (scores_t.shape[0], scores_t.shape[1]);
        assert!(scores_t.rank() == 2 && queries % 128 == 0, "exp2_cols takes [K, Q], Q a multiple of 128");
        assert_eq!(probs_t.shape, vec![keys, queries]);
        let split = [queries / 128, 2, 64];
        let sums = self.tmp(Dtype::F32, &split)?;
        let maxima = self.tmp(Dtype::F32, &split)?;
        self.node_into::<u8>(guid, &[Some(scores_t), Some(live)], &[probs_t, &sums, &maxima], None)?;
        let node = self.last_node;
        let natural = |g: &mut Self, x: &Tensor| -> Result<Tensor> {
            let x = g.permute(x, &[0, 2, 1])?;
            g.reshape(&x, &[queries])
        };
        Ok((natural(self, &sums)?, natural(self, &maxima)?, node))
    }

    /// `a`^T `b` for 2-D `a` [K, M], `b` [K, N]: [M, N] of `out`.
    pub fn gemm_ta(&mut self, a: &Tensor, b: &Tensor, out: Dtype) -> Result<Tensor> {
        assert!(a.rank() == 2 && b.rank() == 2 && a.shape[0] == b.shape[0], "gemm_ta {:?} x {:?}", a.shape, b.shape);
        let params = GemmParams { transpose_a: true, transpose_b: false };
        self.one("gemm", &[Some(a), Some(b)], out, &[a.shape[1], b.shape[1]], Some(&params))
    }

    /// `exp2_rows` that also returns the row maxima F32 [B, H, R, 1] (`minimax_h3_exp2_rows_max_f16`): (probabilities,
    /// sums, maxima).
    pub fn exp2_rows_max(&mut self, scores: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let mut row_shape = scores.shape.clone();
        *row_shape.last_mut().unwrap() = 1;
        let mut outs = self.node::<u8>(
            "minimax_h3_exp2_rows_max_f16",
            &[Some(scores), Some(live)],
            &[(Dtype::Bf16, &scores.shape), (Dtype::F32, &row_shape), (Dtype::F32, &row_shape)],
            None,
        )?;
        let maxima = outs.pop().unwrap();
        let sums = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), sums, maxima))
    }

    /// One-pass `exp2_rows` against a given per-row `shift` F32 [B, H, R, 1] (`minimax_h3_exp2_rows_shift_f16`): (probabilities BF16, row sums F32, row maxima F32 for the next shift).
    pub fn exp2_rows_shift(&mut self, scores: &Tensor, live: &Tensor, shift: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let mut row_shape = scores.shape.clone();
        *row_shape.last_mut().unwrap() = 1;
        let mut outs = self.node::<u8>(
            "minimax_h3_exp2_rows_shift_f16",
            &[Some(scores), Some(live), Some(shift)],
            &[(Dtype::Bf16, &scores.shape), (Dtype::F32, &row_shape), (Dtype::F32, &row_shape)],
            None,
        )?;
        let maxima = outs.pop().unwrap();
        let sums = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), sums, maxima))
    }

    /// `exp2_rows` with the probabilities written into `probs` (a persistent tensor or its `written` copy), and the
    /// row maxima F32 too: (sums, maxima), each [B, H, R, 1] (`minimax_h3_exp2_rows_max_f16`, experimental library).
    pub fn exp2_rows_max_into(&mut self, scores: &Tensor, live: &Tensor, probs: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut row_shape = scores.shape.clone();
        *row_shape.last_mut().unwrap() = 1;
        let sums = self.tmp(Dtype::F32, &row_shape)?;
        let maxima = self.tmp(Dtype::F32, &row_shape)?;
        self.node_into::<u8>("minimax_h3_exp2_rows_max_f16", &[Some(scores), Some(live)], &[probs, &sums, &maxima], None)?;
        Ok((sums, maxima))
    }

    /// `exp2_rows` through another GUID of the same signature (probes: the experimental kernel library's
    /// `minimax_h3_exp2_rows_f16_v<N>`).
    pub fn exp2_rows_guid(&mut self, guid: &str, scores: &Tensor, live: &Tensor) -> Result<(Tensor, Tensor)> {
        let mut sums_shape = scores.shape.clone();
        *sums_shape.last_mut().unwrap() = 1;
        let mut outs = self.node::<u8>(
            guid,
            &[Some(scores), Some(live)],
            &[(Dtype::Bf16, &scores.shape), (Dtype::F32, &sums_shape)],
            None,
        )?;
        let sums = outs.pop().unwrap();
        Ok((outs.pop().unwrap(), sums))
    }

    /// E4M3 `x` times `scale` (F32, broadcast) as `to` (BF16 or F32): the bridge's `cast_from_fp8`.
    pub fn convert_from_fp8(&mut self, x: &Tensor, scale: &Tensor, to: Dtype) -> Result<Tensor> {
        let params = kernel::ns_ConvertFromFp8::Params::default();
        Ok(self.node(&format!("convert_from_fp8_{}", to.tag()), &[Some(x), Some(scale)], &[(to, &x.shape)], Some(&params))?.remove(0))
    }

    /// `x` (BF16) times `inverse_scale` (F32, broadcast) as E4M3.
    pub fn convert_to_fp8(&mut self, x: &Tensor, inverse_scale: &Tensor) -> Result<Tensor> {
        let params = kernel::ns_ConvertToFp8::ParamsV2::default();
        Ok(self.node(&format!("convert_to_fp8_{}", x.dtype.tag()), &[Some(x), Some(inverse_scale)], &[(Dtype::Fp8, &x.shape)], Some(&params))?.remove(0))
    }

    // ---------------- matmul ----------------

    /// `a @ b` over the trailing two dims, batched over the leading ones (equal on both sides).
    pub fn bmm(&mut self, a: &Tensor, b: &Tensor, transpose_b: bool) -> Result<Tensor> {
        self.bmm_to(a, b, transpose_b, a.dtype)
    }

    /// `bmm` with the product written in `out` (an F32 product of BF16 operands keeps the accumulator's precision).
    /// `bmm_to` written into the existing `out` (a persistent tensor or its `written` copy).
    pub fn bmm_into(&mut self, a: &Tensor, b: &Tensor, transpose_b: bool, out: &Tensor) -> Result<()> {
        let r = a.rank();
        let (m, n) = (a.shape[r - 2], if transpose_b { b.shape[r - 2] } else { b.shape[r - 1] });
        assert_eq!((out.shape[r - 2], out.shape[r - 1]), (m, n), "bmm {:?} x {:?} into {:?}", a.shape, b.shape, out.shape);
        let params = GemmParams { transpose_a: false, transpose_b };
        let guid = if r == 2 { "gemm" } else { "batch_gemm" };
        self.node_into(guid, &[Some(a), Some(b)], &[out], Some(&params))
    }

    /// `a @ b` of FP8 operands over the trailing two dims, batched over the leading ones (equal on both sides), BF16
    /// out with no scales (`torch.ops.hpu.fp8_gemm_v2(a, False, b, False, None, bfloat16)`).
    pub fn fp8_bmm(&mut self, a: &Tensor, b: &Tensor) -> Result<Tensor> {
        let r = a.rank();
        assert_eq!(r, b.rank());
        assert_eq!(a.shape[r - 1], b.shape[r - 2], "fp8_bmm {:?} x {:?}", a.shape, b.shape);
        let mut shape = a.shape.clone();
        shape[r - 1] = b.shape[r - 1];
        let params = kernel::ns_Fp8Gemm::ParamsV2::default();
        self.one("fp8_gemm_bf16", &[Some(a), Some(b), None, None, None, None, None], Dtype::Bf16, &shape, Some(&params))
    }

    /// `fp8_bmm` with `b` optionally transposed and the product written in `out` (BF16 or F32), no scales.
    pub fn fp8_bmm_to(&mut self, a: &Tensor, b: &Tensor, transpose_b: bool, out: Dtype) -> Result<Tensor> {
        let r = a.rank();
        assert_eq!(r, b.rank());
        let (m, k) = (a.shape[r - 2], a.shape[r - 1]);
        let (kb, n) = if transpose_b { (b.shape[r - 1], b.shape[r - 2]) } else { (b.shape[r - 2], b.shape[r - 1]) };
        assert_eq!(k, kb, "fp8_bmm {:?} x {:?}", a.shape, b.shape);
        let mut shape = a.shape.clone();
        shape[r - 2] = m;
        shape[r - 1] = n;
        let mut params = kernel::ns_Fp8Gemm::ParamsV2::default();
        params._base.transpose_b = transpose_b;
        self.one(&format!("fp8_gemm_{}", out.tag()), &[Some(a), Some(b), None, None, None, None, None], out, &shape, Some(&params))
    }

    pub fn bmm_to(&mut self, a: &Tensor, b: &Tensor, transpose_b: bool, out: Dtype) -> Result<Tensor> {
        let r = a.rank();
        assert_eq!(r, b.rank());
        let (m, k) = (a.shape[r - 2], a.shape[r - 1]);
        let (kb, n) = if transpose_b { (b.shape[r - 1], b.shape[r - 2]) } else { (b.shape[r - 2], b.shape[r - 1]) };
        assert_eq!(k, kb, "bmm {:?} x {:?}", a.shape, b.shape);
        let mut shape = a.shape.clone();
        shape[r - 2] = m;
        shape[r - 1] = n;
        let params = GemmParams { transpose_a: false, transpose_b };
        let guid = if r == 2 { "gemm" } else { "batch_gemm" };
        self.one(guid, &[Some(a), Some(b)], out, &shape, Some(&params))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A persistent tensor written in place twice (a pool every GDN layer updates) keeps binding under its base
    /// name: the second write's copy was looked up as if it were a base and panicked.
    #[test]
    fn repeated_in_place_writes_bind_under_the_base_name() {
        // SAFETY: process-wide initialization; no device is acquired.
        unsafe { check("synInitialize", ffi::synInitialize()).unwrap() };
        let mut g = Graph::new().unwrap();
        let pool = g.input("pool", Dtype::Bf16, &[8, 4]).unwrap();
        let index = g.input("index", Dtype::I64, &[2]).unwrap();
        let rows = g.input("rows", Dtype::Bf16, &[2, 4]).unwrap();
        let once = g.index_copy_(&pool, 0, &index, &rows).unwrap();
        let twice = g.index_copy_(&once, 0, &index, &rows).unwrap();
        for written in [&once, &twice] {
            assert!(g.persistent_names[&(written.raw as usize)] == "pool");
        }
    }
}
