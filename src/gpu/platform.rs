//! Cross-platform GPU capability detection and optimization
//!
//! Provides platform-specific optimizations for:
//! - AMD GPUs (RDNA/RDNA2/RDNA3) via Vulkan
//! - Intel Arc via Vulkan/DX12
//! - Apple M-series via Metal
//! - NVIDIA via Vulkan/DX12
//! - Integrated graphics

use std::fmt;

/// GPU vendor identification
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Qualcomm,
    Unknown,
}

impl GpuVendor {
    /// Detect vendor from adapter info
    pub fn from_adapter_info(info: &wgpu::AdapterInfo) -> Self {
        let name_lower = info.name.to_lowercase();
        let vendor_id = info.vendor;

        // Check by vendor ID first (most reliable)
        match vendor_id {
            0x10DE => return Self::Nvidia,
            0x1002 | 0x1022 => return Self::Amd,
            0x8086 => return Self::Intel,
            0x106B => return Self::Apple,
            0x5143 => return Self::Qualcomm,
            _ => {}
        }

        // Fallback to name detection
        if name_lower.contains("nvidia") || name_lower.contains("geforce") || name_lower.contains("rtx") || name_lower.contains("gtx") {
            Self::Nvidia
        } else if name_lower.contains("amd") || name_lower.contains("radeon") || name_lower.contains("rx ") {
            Self::Amd
        } else if name_lower.contains("intel") || name_lower.contains("arc") || name_lower.contains("iris") || name_lower.contains("uhd") {
            Self::Intel
        } else if name_lower.contains("apple") || name_lower.contains("m1") || name_lower.contains("m2") || name_lower.contains("m3") || name_lower.contains("m4") {
            Self::Apple
        } else if name_lower.contains("adreno") || name_lower.contains("qualcomm") {
            Self::Qualcomm
        } else {
            Self::Unknown
        }
    }
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Nvidia => write!(f, "NVIDIA"),
            Self::Amd => write!(f, "AMD"),
            Self::Intel => write!(f, "Intel"),
            Self::Apple => write!(f, "Apple"),
            Self::Qualcomm => write!(f, "Qualcomm"),
            Self::Unknown => write!(f, "Unknown"),
        }
    }
}

/// GPU architecture generation (for tuning)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuArchitecture {
    // NVIDIA
    NvidiaTuring,      // RTX 20xx, GTX 16xx
    NvidiaAmpere,      // RTX 30xx
    NvidiaAdaLovelace, // RTX 40xx
    NvidiaBlackwell,   // RTX 50xx
    NvidiaOther,

    // AMD
    AmdRdna1,  // RX 5xxx
    AmdRdna2,  // RX 6xxx
    AmdRdna3,  // RX 7xxx
    AmdRdna4,  // RX 8xxx (Navi 4x)
    AmdGcn,    // Older GCN
    AmdOther,

    // Intel
    IntelArc,      // Arc A-series (Alchemist)
    IntelArcBg,    // Arc B-series (Battlemage)
    IntelXe,       // Xe integrated
    IntelGen12,    // Gen12 (Tiger Lake/Alder Lake iGPU)
    IntelOther,

    // Apple
    AppleM1,
    AppleM2,
    AppleM3,
    AppleM4,
    AppleOther,

    // Generic
    Unknown,
}

impl GpuArchitecture {
    /// Detect architecture from adapter info
    pub fn from_adapter_info(info: &wgpu::AdapterInfo) -> Self {
        let name_lower = info.name.to_lowercase();
        let vendor = GpuVendor::from_adapter_info(info);

        match vendor {
            GpuVendor::Nvidia => {
                if name_lower.contains("rtx 50") || name_lower.contains("5090") || name_lower.contains("5080") {
                    Self::NvidiaBlackwell
                } else if name_lower.contains("rtx 40") || name_lower.contains("4090") || name_lower.contains("4080") || name_lower.contains("4070") || name_lower.contains("4060") {
                    Self::NvidiaAdaLovelace
                } else if name_lower.contains("rtx 30") || name_lower.contains("3090") || name_lower.contains("3080") || name_lower.contains("3070") || name_lower.contains("3060") {
                    Self::NvidiaAmpere
                } else if name_lower.contains("rtx 20") || name_lower.contains("gtx 16") {
                    Self::NvidiaTuring
                } else {
                    Self::NvidiaOther
                }
            }
            GpuVendor::Amd => {
                if name_lower.contains("rx 8") || name_lower.contains("navi 4") {
                    Self::AmdRdna4
                } else if name_lower.contains("rx 7") || name_lower.contains("7900") || name_lower.contains("7800") || name_lower.contains("7700") || name_lower.contains("7600") {
                    Self::AmdRdna3
                } else if name_lower.contains("rx 6") || name_lower.contains("6900") || name_lower.contains("6800") || name_lower.contains("6700") || name_lower.contains("6600") {
                    Self::AmdRdna2
                } else if name_lower.contains("rx 5") || name_lower.contains("5700") || name_lower.contains("5600") || name_lower.contains("5500") {
                    Self::AmdRdna1
                } else if name_lower.contains("vega") || name_lower.contains("rx 5") {
                    Self::AmdGcn
                } else {
                    Self::AmdOther
                }
            }
            GpuVendor::Intel => {
                if name_lower.contains("arc b") || name_lower.contains("battlemage") {
                    Self::IntelArcBg
                } else if name_lower.contains("arc a") || name_lower.contains("a770") || name_lower.contains("a750") || name_lower.contains("a580") || name_lower.contains("a380") {
                    Self::IntelArc
                } else if name_lower.contains("xe") {
                    Self::IntelXe
                } else if name_lower.contains("iris") || name_lower.contains("uhd") {
                    Self::IntelGen12
                } else {
                    Self::IntelOther
                }
            }
            GpuVendor::Apple => {
                if name_lower.contains("m4") {
                    Self::AppleM4
                } else if name_lower.contains("m3") {
                    Self::AppleM3
                } else if name_lower.contains("m2") {
                    Self::AppleM2
                } else if name_lower.contains("m1") {
                    Self::AppleM1
                } else {
                    Self::AppleOther
                }
            }
            _ => Self::Unknown,
        }
    }
}

/// Platform-specific shader optimization parameters
#[derive(Debug, Clone)]
pub struct ShaderOptimizations {
    /// Optimal workgroup size for this GPU
    pub workgroup_size: u32,
    /// Whether to use subgroup operations (wave intrinsics)
    pub use_subgroup_ops: bool,
    /// Subgroup size (wave/warp size) - 32 for NVIDIA/Intel, 32 or 64 for AMD
    pub subgroup_size: u32,
    /// Whether to use vectorized (vec4) field operations
    pub use_vectorized_field: bool,
    /// Number of unrolled iterations in loops
    pub loop_unroll_factor: u32,
    /// Use shared memory for batch inversion
    pub use_shared_memory_inversion: bool,
    /// Maximum steps per dispatch to avoid TDR
    pub max_steps_per_call: u32,
    /// Prefer occupancy (more threads) vs throughput (more work per thread)
    pub prefer_occupancy: bool,
}

impl Default for ShaderOptimizations {
    fn default() -> Self {
        Self {
            workgroup_size: 64,
            use_subgroup_ops: false,
            subgroup_size: 32,
            use_vectorized_field: true,
            loop_unroll_factor: 4,
            use_shared_memory_inversion: true,
            max_steps_per_call: 256,
            prefer_occupancy: true,
        }
    }
}

impl ShaderOptimizations {
    /// Get optimizations for a specific GPU architecture
    pub fn for_architecture(arch: GpuArchitecture, backend: wgpu::Backend) -> Self {
        let mut opts = Self::default();

        match arch {
            // NVIDIA - warp size 32, good at FP32, high occupancy
            GpuArchitecture::NvidiaAdaLovelace | GpuArchitecture::NvidiaBlackwell => {
                opts.workgroup_size = 128;  // 4 warps for good occupancy
                opts.subgroup_size = 32;
                opts.use_subgroup_ops = true;
                opts.loop_unroll_factor = 8;
                opts.max_steps_per_call = 512;
                opts.prefer_occupancy = false; // Ada has large register file
            }
            GpuArchitecture::NvidiaAmpere | GpuArchitecture::NvidiaTuring => {
                opts.workgroup_size = 64;
                opts.subgroup_size = 32;
                opts.use_subgroup_ops = true;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 256;
            }

            // AMD RDNA - wave32 mode preferred, excellent compute throughput
            GpuArchitecture::AmdRdna3 | GpuArchitecture::AmdRdna4 => {
                opts.workgroup_size = 64;  // 2x wave32 or 1x wave64
                opts.subgroup_size = 32;   // RDNA prefers wave32
                opts.use_subgroup_ops = backend == wgpu::Backend::Vulkan;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 512;
                opts.use_vectorized_field = true;
            }
            GpuArchitecture::AmdRdna2 | GpuArchitecture::AmdRdna1 => {
                opts.workgroup_size = 64;
                opts.subgroup_size = 32;
                opts.use_subgroup_ops = backend == wgpu::Backend::Vulkan;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 256;
            }
            GpuArchitecture::AmdGcn | GpuArchitecture::AmdOther => {
                opts.workgroup_size = 64;  // GCN wavefront is 64
                opts.subgroup_size = 64;
                opts.use_subgroup_ops = false;  // GCN has issues with some subgroup ops
                opts.loop_unroll_factor = 2;
                opts.max_steps_per_call = 128;
            }

            // Intel Arc - EU-based, benefits from high occupancy
            GpuArchitecture::IntelArc | GpuArchitecture::IntelArcBg => {
                opts.workgroup_size = 32;  // Intel Arc EUs work well with 32
                opts.subgroup_size = 16;   // Intel uses SIMD16/32
                opts.use_subgroup_ops = true;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 256;
                opts.prefer_occupancy = true;
            }
            GpuArchitecture::IntelXe | GpuArchitecture::IntelGen12 | GpuArchitecture::IntelOther => {
                opts.workgroup_size = 32;
                opts.subgroup_size = 16;
                opts.use_subgroup_ops = false;  // Integrated may not support all ops
                opts.loop_unroll_factor = 2;
                opts.max_steps_per_call = 64;
                opts.prefer_occupancy = true;
            }

            // Apple Silicon - unified memory, high bandwidth
            GpuArchitecture::AppleM3 | GpuArchitecture::AppleM4 => {
                opts.workgroup_size = 64;
                opts.subgroup_size = 32;
                opts.use_subgroup_ops = true;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 512;
                opts.use_vectorized_field = true;
            }
            GpuArchitecture::AppleM1 | GpuArchitecture::AppleM2 | GpuArchitecture::AppleOther => {
                opts.workgroup_size = 64;
                opts.subgroup_size = 32;
                opts.use_subgroup_ops = true;
                opts.loop_unroll_factor = 4;
                opts.max_steps_per_call = 256;
            }

            // Unknown/Other - conservative defaults
            _ => {
                opts.workgroup_size = 64;
                opts.use_subgroup_ops = false;
                opts.loop_unroll_factor = 2;
                opts.max_steps_per_call = 128;
            }
        }

        opts
    }
}

/// Complete GPU platform profile
#[derive(Debug, Clone)]
pub struct GpuPlatform {
    pub vendor: GpuVendor,
    pub architecture: GpuArchitecture,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub device_name: String,
    pub optimizations: ShaderOptimizations,
}

impl GpuPlatform {
    /// Create platform profile from adapter info
    pub fn from_adapter_info(info: &wgpu::AdapterInfo) -> Self {
        let vendor = GpuVendor::from_adapter_info(info);
        let architecture = GpuArchitecture::from_adapter_info(info);
        let optimizations = ShaderOptimizations::for_architecture(architecture, info.backend);

        Self {
            vendor,
            architecture,
            backend: info.backend,
            device_type: info.device_type,
            device_name: info.name.clone(),
            optimizations,
        }
    }

    /// Check if this GPU is well-suited for compute workloads
    pub fn is_compute_capable(&self) -> bool {
        matches!(
            self.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::VirtualGpu
        )
    }

    /// Estimated relative performance tier (1-10, 10 being fastest)
    pub fn performance_tier(&self) -> u32 {
        match self.architecture {
            GpuArchitecture::NvidiaBlackwell => 10,
            GpuArchitecture::NvidiaAdaLovelace | GpuArchitecture::AmdRdna4 => 9,
            GpuArchitecture::NvidiaAmpere | GpuArchitecture::AmdRdna3 => 8,
            GpuArchitecture::NvidiaTuring | GpuArchitecture::AmdRdna2 | GpuArchitecture::IntelArcBg => 7,
            GpuArchitecture::AmdRdna1 | GpuArchitecture::IntelArc | GpuArchitecture::AppleM4 => 6,
            GpuArchitecture::AppleM3 | GpuArchitecture::AppleM2 => 5,
            GpuArchitecture::AppleM1 | GpuArchitecture::AmdGcn => 4,
            GpuArchitecture::IntelXe | GpuArchitecture::IntelGen12 => 3,
            _ => match self.device_type {
                wgpu::DeviceType::DiscreteGpu => 5,
                wgpu::DeviceType::IntegratedGpu => 2,
                _ => 1,
            },
        }
    }
}

impl fmt::Display for GpuPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} {:?} ({:?}) - Tier {}",
            self.vendor,
            self.architecture,
            self.backend,
            self.performance_tier()
        )
    }
}

/// Generate shader preprocessor defines for platform-specific optimization
pub fn generate_shader_defines(opts: &ShaderOptimizations) -> String {
    let mut defines = String::new();

    defines.push_str(&format!(
        "const WORKGROUP_SIZE: u32 = {}u;\n",
        opts.workgroup_size
    ));
    defines.push_str(&format!(
        "const SUBGROUP_SIZE: u32 = {}u;\n",
        opts.subgroup_size
    ));
    defines.push_str(&format!(
        "const USE_SUBGROUP_OPS: bool = {};\n",
        opts.use_subgroup_ops
    ));
    defines.push_str(&format!(
        "const USE_VECTORIZED_FIELD: bool = {};\n",
        opts.use_vectorized_field
    ));
    defines.push_str(&format!(
        "const LOOP_UNROLL_FACTOR: u32 = {}u;\n",
        opts.loop_unroll_factor
    ));
    defines.push_str(&format!(
        "const USE_SHARED_MEMORY_INVERSION: bool = {};\n",
        opts.use_shared_memory_inversion
    ));

    defines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vendor_detection() {
        // Test NVIDIA by vendor ID
        let info = wgpu::AdapterInfo {
            name: "Unknown GPU".into(),
            vendor: 0x10DE,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert_eq!(GpuVendor::from_adapter_info(&info), GpuVendor::Nvidia);

        // Test AMD by name
        let info = wgpu::AdapterInfo {
            name: "AMD Radeon RX 7900 XTX".into(),
            vendor: 0,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert_eq!(GpuVendor::from_adapter_info(&info), GpuVendor::Amd);
    }

    #[test]
    fn test_architecture_detection() {
        let info = wgpu::AdapterInfo {
            name: "NVIDIA GeForce RTX 4090".into(),
            vendor: 0x10DE,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert_eq!(
            GpuArchitecture::from_adapter_info(&info),
            GpuArchitecture::NvidiaAdaLovelace
        );

        let info = wgpu::AdapterInfo {
            name: "AMD Radeon RX 7900 XTX".into(),
            vendor: 0x1002,
            device: 0,
            device_type: wgpu::DeviceType::DiscreteGpu,
            driver: String::new(),
            driver_info: String::new(),
            backend: wgpu::Backend::Vulkan,
        };
        assert_eq!(
            GpuArchitecture::from_adapter_info(&info),
            GpuArchitecture::AmdRdna3
        );
    }
}
