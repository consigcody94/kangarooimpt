//! Compute pipeline setup with cross-platform optimization support

use super::platform::{GpuPlatform, ShaderOptimizations};
use super::GpuContext;
use crate::gpu_crypto::shaders::ShaderVariant;
use anyhow::Result;
use std::sync::Arc;
use tracing::info;
use wgpu::{BindGroupLayout, ComputePipeline};

/// Kangaroo compute pipeline (Clone is cheap - wgpu types are Arc-wrapped)
#[derive(Clone)]
pub struct KangarooPipeline {
    pub pipeline: Arc<ComputePipeline>,
    pub bind_group_layout: Arc<BindGroupLayout>,
    pub workgroup_size: u32,
    pub shader_variant: ShaderVariant,
}

impl KangarooPipeline {
    /// Create a new pipeline with automatic shader selection based on platform
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let platform = ctx.platform();
        let variant = Self::select_shader_variant(platform);
        Self::new_with_variant(ctx, variant)
    }

    /// Create a new pipeline with a specific shader variant
    pub fn new_with_variant(ctx: &GpuContext, variant: ShaderVariant) -> Result<Self> {
        let platform = ctx.platform();
        let opts = ctx.shader_optimizations();

        info!(
            "Creating pipeline for {} ({:?}) with {:?} shaders",
            platform.device_name, platform.architecture, variant
        );
        info!(
            "Optimizations: workgroup_size={}, subgroup_ops={}, vectorized={}",
            opts.workgroup_size, opts.use_subgroup_ops, opts.use_vectorized_field
        );

        let field = variant.field_shader();
        let curve = crate::gpu_crypto::shaders::CURVE_WGSL;
        let kangaroo = variant.kangaroo_shader();

        info!("Creating shader module...");
        let shader = ctx.create_shader_module("Kangaroo Shader", &[field, curve, kangaroo]);
        info!("Shader module created");

        info!("Creating bind group layout...");
        // Create bind group layout
        let bind_group_layout =
            ctx.device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("Kangaroo Bind Group Layout"),
                    entries: &[
                        // Config (uniform)
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // Jump points (storage, read_only)
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // Jump distances (storage, read_only)
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: true },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // Kangaroos (storage, read_write)
                        wgpu::BindGroupLayoutEntry {
                            binding: 3,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // DP buffer (storage, read_write)
                        wgpu::BindGroupLayoutEntry {
                            binding: 4,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                        // DP count (storage, read_write atomic)
                        wgpu::BindGroupLayoutEntry {
                            binding: 5,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Storage { read_only: false },
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
        info!("Bind group layout created");

        info!("Creating pipeline layout...");
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Kangaroo Pipeline Layout"),
                bind_group_layouts: &[&bind_group_layout],
                push_constant_ranges: &[],
            });
        info!("Pipeline layout created");

        info!("Creating compute pipeline...");
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Kangaroo Compute Pipeline"),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        info!("Compute pipeline created");

        let workgroup_size = opts.workgroup_size;

        Ok(Self {
            pipeline: Arc::new(pipeline),
            bind_group_layout: Arc::new(bind_group_layout),
            workgroup_size,
            shader_variant: variant,
        })
    }

    /// Select the best shader variant for the given platform
    fn select_shader_variant(platform: &GpuPlatform) -> ShaderVariant {
        use super::platform::GpuArchitecture;

        // Use optimized shaders for well-tested architectures
        match platform.architecture {
            // NVIDIA - well tested, use optimized
            GpuArchitecture::NvidiaAdaLovelace
            | GpuArchitecture::NvidiaBlackwell
            | GpuArchitecture::NvidiaAmpere
            | GpuArchitecture::NvidiaTuring => ShaderVariant::Optimized,

            // AMD RDNA2/3 - well tested on Vulkan
            GpuArchitecture::AmdRdna3 | GpuArchitecture::AmdRdna4 | GpuArchitecture::AmdRdna2 => {
                if platform.backend == wgpu::Backend::Vulkan {
                    ShaderVariant::Optimized
                } else {
                    ShaderVariant::Standard
                }
            }

            // Intel Arc - use optimized for discrete GPUs
            GpuArchitecture::IntelArc | GpuArchitecture::IntelArcBg => ShaderVariant::Optimized,

            // Apple Silicon - Metal is well optimized
            GpuArchitecture::AppleM3
            | GpuArchitecture::AppleM4
            | GpuArchitecture::AppleM2
            | GpuArchitecture::AppleM1 => ShaderVariant::Optimized,

            // Older/unknown - use standard for safety
            _ => ShaderVariant::Standard,
        }
    }

    /// Get the configured workgroup size
    pub fn workgroup_size(&self) -> u32 {
        self.workgroup_size
    }
}
