//! WGSL shader sources for secp256k1 operations
//!
//! Provides both standard and optimized shader variants for cross-platform support.

/// Standard field arithmetic shader (compatible with all GPUs)
pub const FIELD_WGSL: &str = include_str!("shaders/field.wgsl");

/// Optimized field arithmetic shader with addition chain inversion
pub const FIELD_OPTIMIZED_WGSL: &str = include_str!("shaders/field_optimized.wgsl");

/// Elliptic curve operations (Jacobian coordinates)
pub const CURVE_WGSL: &str = include_str!("shaders/curve.wgsl");

/// Standard kangaroo kernel (workgroup size 64)
pub const KANGAROO_AFFINE_WGSL: &str = include_str!("../shaders/kangaroo_affine.wgsl");

/// Optimized kangaroo kernel (configurable workgroup size)
pub const KANGAROO_OPTIMIZED_WGSL: &str = include_str!("../shaders/kangaroo_optimized.wgsl");

/// Shader variant selection
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShaderVariant {
    /// Standard shaders - maximum compatibility
    #[default]
    Standard,
    /// Optimized shaders - better performance on supported GPUs
    Optimized,
}

impl ShaderVariant {
    /// Get the field shader source for this variant
    pub fn field_shader(&self) -> &'static str {
        match self {
            Self::Standard => FIELD_WGSL,
            Self::Optimized => FIELD_OPTIMIZED_WGSL,
        }
    }

    /// Get the kangaroo kernel source for this variant
    pub fn kangaroo_shader(&self) -> &'static str {
        match self {
            Self::Standard => KANGAROO_AFFINE_WGSL,
            Self::Optimized => KANGAROO_OPTIMIZED_WGSL,
        }
    }
}
