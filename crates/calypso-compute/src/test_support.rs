use cubecl::ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
use cubecl::prelude::*;
use cubecl::profile::TimingMethod;
use std::sync::Arc;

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
