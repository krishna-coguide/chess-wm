use cubecl::ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cubecl::{
    bytes::Bytes,
    future::block_on,
    server::{Handle, Overlap, ServerError},
    std::tensor::TensorHandle,
};

pub(crate) const BUFFER: BufferCompilationArg = BufferCompilationArg { inplace: None };

pub(crate) fn setup(units: u32) -> (KernelSettings, Arc<DeviceProperties>, Arc<TargetProperties>) {
    // Offline expansion inputs, not measured limits. Not evidence of device capabilities.
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 32,
        max_shared_memory_size: 65_536,
        max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
        max_units_per_cube: 1024,
        max_cube_dim: (1024, 1024, 1024),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        num_cpu_physical_cores: None,
        last_level_cache_size: None,
        max_vector_size: VectorSize::MAX,
        cube_mma_reserved_shared_memory: 0,
    };
    let properties = DeviceProperties::new(
        Default::default(),
        MemoryDeviceProperties::new(u64::MAX, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity::default(),
    );
    let settings = KernelSettings::new(
        *CubeDim::new_1d(units),
        ExecutionMode::Checked,
        AddressType::U32,
    );
    return (
        settings,
        Arc::new(properties),
        Arc::new(TargetProperties::default()),
    );
}

#[cfg(feature = "cuda")]
pub(crate) fn compile(definition: KernelDefinition, expected: &[BufferIOAttr]) {
    use cubecl::Compiler;
    use cubecl::cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
    use cubecl::ir::nvidia::SmArch;

    let mut options = CudaCompilationOptions {
        arch: Some(SmArch::new(120, true)),
        ..Default::default()
    };
    // SM120 passes the buffer length by value, including on the LLVM path.
    options.cpp.supports_features.grid_constants = true;
    let compiled = CudaCompiler::default()
        .compile(definition, &options)
        .unwrap();
    let CudaRepresentation::Llvm(module) = compiled else {
        panic!("expected LLVM to compile the kernel");
    };
    assert_eq!(module.io, expected);
    assert!(module.ptx.len() > 1, "empty PTX before the terminating NUL");
    println!(
        "{}: {} shared bytes",
        module.entrypoint, module.shared_memory_size
    );
}

#[cfg(feature = "cuda")]
pub(crate) fn on_cuda(run: impl FnOnce(Client) + std::panic::UnwindSafe) {
    use cubecl::Device;

    let device = Device::cuda(0).expect("CUDA device 0");
    let raw_id = cubecl::RuntimeId::strip(device.to_id());
    // Initialization can start a runner. Drop every client before the device-wide stop.
    let outcome = std::panic::catch_unwind(|| {
        let client = device.client();
        assert_eq!(client.service_id().device, raw_id);
        let identity = &client.properties().identity;
        println!("{identity:?}");
        let card = identity.physical.as_ref().expect("physical CUDA device");
        assert!(card.pci_address.is_some(), "missing PCI address");
        run(client);
    });
    cubecl::device_handle::DeviceHandle::<Device>::shutdown(raw_id);
    if let Err(payload) = outcome {
        std::panic::resume_unwind(payload);
    }
    println!("CUDA stream drained; shutdown returned");
}

#[cfg(feature = "cuda")]
pub(crate) struct Trial {
    client: Client,
    handles: Vec<Handle>,
    folds: Vec<(TensorHandle, TensorHandle, usize, u32)>,
}

#[cfg(feature = "cuda")]
pub(crate) fn arg(tensor: &TensorHandle) -> BufferArg {
    return tensor.clone().binding().into_buffer_arg();
}

#[cfg(feature = "cuda")]
pub(crate) fn grid(cubes: usize) -> CubeCount {
    return CubeCount::Static(u32::try_from(cubes).unwrap(), 1, 1);
}

#[cfg(feature = "cuda")]
impl Trial {
    pub(crate) fn new(client: Client) -> Self {
        return Self {
            client,
            handles: Vec::new(),
            folds: Vec::new(),
        };
    }

    pub(crate) fn upload<T: CubeElement>(&mut self, values: Vec<T>) -> TensorHandle {
        let n = values.len();
        let bytes = T::as_bytes(&values).len();
        let handle = self.client.create(Bytes::from_elems(values));
        assert_eq!(handle.size_in_used(), u64::try_from(bytes).unwrap());
        assert_eq!(handle.service, self.client.service_id());
        assert_eq!(handle.offset_start.unwrap_or(0), 0);
        for other in &self.handles {
            assert_eq!(handle.overlap(other), Overlap::Disjoint);
        }
        self.handles.push(handle.clone());
        return TensorHandle::new_contiguous([n], handle, T::cube_type());
    }

    pub(crate) fn status(&mut self, n: usize, fields: usize, mut limit: u32) -> TensorHandle {
        let raw = self.upload(vec![limit.strict_add(1); n.strict_mul(fields)]);
        let mut input = raw.clone();
        loop {
            let length = input.shape()[0] / fields;
            let chunks = length.div_ceil(4096);
            let next = limit.strict_mul(u32::try_from(length.min(4096)).unwrap());
            let out = self.upload(vec![next.strict_add(1); chunks.strict_mul(fields)]);
            self.folds.push((input, out.clone(), fields, limit));
            if chunks == 1 {
                return raw;
            }
            limit = next;
            input = out;
        }
    }

    // A buffer claim can fail before the fence. Keep all handles until the drain.
    fn drain<T>(&self, result: Result<T, ServerError>) -> T {
        let result = result.inspect_err(|e| println!("CUDA: {e}"));
        block_on(self.client.sync()).expect("drain CUDA stream");
        return result.expect("CUDA operation");
    }

    pub(crate) fn wait(&self) {
        self.drain(block_on(self.client.sync_buffers(&self.handles)));
    }

    pub(crate) fn read<T: CubeElement>(&self, tensor: &TensorHandle) -> Vec<T> {
        let bytes = self.drain(self.client.read_one(tensor.handle.clone()));
        assert_eq!(
            u64::try_from(bytes.len()).unwrap(),
            tensor.handle.size_in_used()
        );
        assert_eq!(T::cube_type(), tensor.dtype);
        return T::from_bytes(&bytes).to_vec();
    }

    pub(crate) fn check_status(&mut self, seeded: bool) {
        for (input, out, fields, _) in &self.folds {
            crate::expansion::ff_totals::launch(
                &self.client,
                grid(out.shape()[0]),
                CubeDim::new_1d(256),
                arg(input),
                arg(out),
                *fields,
            );
        }
        self.wait();
        for (input, out, fields, limit) in &self.folds {
            let values = self.read::<u32>(input);
            let actual = self.read::<u32>(out);
            // The only allowed nonzeros are clipping and underflow on seeded packs.
            let allowed = if seeded { *limit } else { 0 };
            assert!(
                values.iter().all(|&count| count <= allowed),
                "status exceeds {allowed}"
            );
            let width = values.len() / *fields;
            let expected: Vec<_> = values
                .chunks(width)
                .flat_map(|field| {
                    field
                        .chunks(4096)
                        .map(|chunk| chunk.iter().copied().fold(0u32, u32::strict_add))
                })
                .collect();
            assert_eq!(actual, expected);
        }
        self.folds.clear();
    }
}
