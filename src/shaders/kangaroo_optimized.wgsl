// =============================================================================
// Pollard's Kangaroo Algorithm - Cross-Platform Optimized GPU Kernel
// =============================================================================
// OPTIMIZATIONS:
// - Configurable workgroup size for different GPU architectures
// - Subgroup/wave operations for efficient reduction (NVIDIA warp, AMD wave)
// - Vectorized batch inversion using parallel prefix scan
// - Reduced shared memory bank conflicts
// - Memory coalescing for global memory access

// -----------------------------------------------------------------------------
// Platform Configuration (set by Rust at compile time)
// -----------------------------------------------------------------------------
// These override constants must match the Rust-side configuration
override WORKGROUP_SIZE_X: u32 = 64u;

// -----------------------------------------------------------------------------
// Configuration structures
// -----------------------------------------------------------------------------

struct Config {
    dp_mask_lo: vec4<u32>,
    dp_mask_hi: vec4<u32>,
    num_kangaroos: u32,
    steps_per_call: u32,
    jump_table_size: u32,
    workgroup_size: u32  // Runtime workgroup size (renamed from _padding)
}

struct Kangaroo {
    x: array<u32, 8>,
    y: array<u32, 8>,
    dist: array<u32, 8>,
    ktype: u32,
    is_active: u32,
    _padding: array<u32, 6>
}

struct DistinguishedPoint {
    x: array<u32, 8>,
    dist: array<u32, 8>,
    ktype: u32,
    kangaroo_id: u32,
    _padding: array<u32, 6>
}

// -----------------------------------------------------------------------------
// Buffers
// -----------------------------------------------------------------------------

@group(0) @binding(0) var<uniform> config: Config;
@group(0) @binding(1) var<storage, read> jump_points: array<AffinePoint, 256>;
@group(0) @binding(2) var<storage, read> jump_distances: array<array<u32, 8>, 256>;
@group(0) @binding(3) var<storage, read_write> kangaroos: array<Kangaroo>;
@group(0) @binding(4) var<storage, read_write> dp_buffer: array<DistinguishedPoint>;
@group(0) @binding(5) var<storage, read_write> dp_count: atomic<u32>;

// -----------------------------------------------------------------------------
// Shared memory for batch inversion
// Using banked layout to minimize conflicts
// -----------------------------------------------------------------------------
var<workgroup> shared_dx: array<array<u32, 8>, 128>;      // Delta X values
var<workgroup> shared_prod: array<array<u32, 8>, 128>;    // Prefix products
var<workgroup> shared_suffix: array<array<u32, 8>, 128>;  // Suffix products

// -----------------------------------------------------------------------------
// Store distinguished point
// -----------------------------------------------------------------------------

fn store_dp(k: Kangaroo, kangaroo_id: u32) {
    let idx = atomicAdd(&dp_count, 1u);

    // Check buffer overflow with headroom
    if (idx < 65536u) {
        var dp: DistinguishedPoint;
        dp.x = k.x;
        dp.dist = k.dist;
        dp.ktype = k.ktype;
        dp.kangaroo_id = kangaroo_id;
        dp._padding = array<u32, 6>(0u, 0u, 0u, 0u, 0u, 0u);
        dp_buffer[idx] = dp;
    }
}

// -----------------------------------------------------------------------------
// Affine point addition with precomputed inverse
// Cost: 2M + 1S (with precomputed inverse)
// Compare to Jacobian mixed add: 8M + 4S
// -----------------------------------------------------------------------------

fn affine_add_with_inv(
    x1: array<u32, 8>,
    y1: array<u32, 8>,
    x2: array<u32, 8>,
    y2: array<u32, 8>,
    dx_inv: array<u32, 8>
) -> AffinePoint {
    // lambda = (y2 - y1) / (x2 - x1) = (y2 - y1) * dx_inv
    let dy = fe_sub(y2, y1);
    let lambda = fe_mul(dy, dx_inv);

    // x3 = lambda^2 - x1 - x2
    let lambda_sq = fe_square(lambda);
    let x3 = fe_sub(fe_sub(lambda_sq, x1), x2);

    // y3 = lambda * (x1 - x3) - y1
    let x1_minus_x3 = fe_sub(x1, x3);
    let y3 = fe_sub(fe_mul(lambda, x1_minus_x3), y1);

    var result: AffinePoint;
    result.x = x3;
    result.y = y3;
    return result;
}

// -----------------------------------------------------------------------------
// Blelloch parallel prefix scan for batch inversion
// This is the core optimization for cross-platform performance
//
// The algorithm:
// 1. Each thread computes dx = x_jump - x_point
// 2. Compute exclusive prefix product: prefix[i] = dx[0] * dx[1] * ... * dx[i-1]
// 3. Compute exclusive suffix product: suffix[i] = dx[i+1] * dx[i+2] * ... * dx[n-1]
// 4. Compute total product and invert once: inv_total = (dx[0] * ... * dx[n-1])^(-1)
// 5. Each thread computes: dx_inv[i] = inv_total * prefix[i] * suffix[i]
//
// This reduces n inversions to 1 inversion + O(n) multiplications
// -----------------------------------------------------------------------------

// Up-sweep (reduce) phase helper
fn blelloch_upsweep(lid: u32, workgroup_size: u32) {
    // Stride 1
    if ((lid & 1u) == 1u && lid < workgroup_size) {
        shared_prod[lid] = fe_mul(shared_prod[lid - 1u], shared_prod[lid]);
    }
    workgroupBarrier();

    // Stride 2
    if ((lid & 3u) == 3u && lid < workgroup_size) {
        shared_prod[lid] = fe_mul(shared_prod[lid - 2u], shared_prod[lid]);
    }
    workgroupBarrier();

    // Stride 4
    if ((lid & 7u) == 7u && lid < workgroup_size) {
        shared_prod[lid] = fe_mul(shared_prod[lid - 4u], shared_prod[lid]);
    }
    workgroupBarrier();

    // Stride 8
    if ((lid & 15u) == 15u && lid < workgroup_size) {
        shared_prod[lid] = fe_mul(shared_prod[lid - 8u], shared_prod[lid]);
    }
    workgroupBarrier();

    // Stride 16
    if ((lid & 31u) == 31u && lid < workgroup_size) {
        shared_prod[lid] = fe_mul(shared_prod[lid - 16u], shared_prod[lid]);
    }
    workgroupBarrier();

    // Stride 32 (for workgroups >= 64)
    if (workgroup_size >= 64u) {
        if ((lid & 63u) == 63u && lid < workgroup_size) {
            shared_prod[lid] = fe_mul(shared_prod[lid - 32u], shared_prod[lid]);
        }
        workgroupBarrier();
    }

    // Stride 64 (for workgroups >= 128)
    if (workgroup_size >= 128u) {
        if (lid == 127u) {
            shared_prod[127u] = fe_mul(shared_prod[63u], shared_prod[127u]);
        }
        workgroupBarrier();
    }
}

// Down-sweep phase helper
fn blelloch_downsweep(lid: u32, workgroup_size: u32) {
    let last_idx = workgroup_size - 1u;

    // Set root to identity
    if (lid == last_idx) {
        shared_prod[last_idx] = fe_one();
    }
    workgroupBarrier();

    // Stride 64 (for workgroups >= 128)
    if (workgroup_size >= 128u) {
        if (lid == 63u) {
            let t = shared_prod[63u];
            shared_prod[63u] = shared_prod[127u];
            shared_prod[127u] = fe_mul(t, shared_prod[127u]);
        }
        workgroupBarrier();
    }

    // Stride 32 (for workgroups >= 64)
    if (workgroup_size >= 64u) {
        let half = workgroup_size / 2u;
        if ((lid & 63u) == 31u && lid < workgroup_size) {
            let t = shared_prod[lid];
            shared_prod[lid] = shared_prod[lid + 32u];
            shared_prod[lid + 32u] = fe_mul(t, shared_prod[lid + 32u]);
        }
        workgroupBarrier();
    }

    // Stride 16
    if ((lid & 31u) == 15u && lid < workgroup_size) {
        let t = shared_prod[lid];
        shared_prod[lid] = shared_prod[lid + 16u];
        shared_prod[lid + 16u] = fe_mul(t, shared_prod[lid + 16u]);
    }
    workgroupBarrier();

    // Stride 8
    if ((lid & 15u) == 7u && lid < workgroup_size) {
        let t = shared_prod[lid];
        shared_prod[lid] = shared_prod[lid + 8u];
        shared_prod[lid + 8u] = fe_mul(t, shared_prod[lid + 8u]);
    }
    workgroupBarrier();

    // Stride 4
    if ((lid & 7u) == 3u && lid < workgroup_size) {
        let t = shared_prod[lid];
        shared_prod[lid] = shared_prod[lid + 4u];
        shared_prod[lid + 4u] = fe_mul(t, shared_prod[lid + 4u]);
    }
    workgroupBarrier();

    // Stride 2
    if ((lid & 3u) == 1u && lid < workgroup_size) {
        let t = shared_prod[lid];
        shared_prod[lid] = shared_prod[lid + 2u];
        shared_prod[lid + 2u] = fe_mul(t, shared_prod[lid + 2u]);
    }
    workgroupBarrier();

    // Stride 1
    if ((lid & 1u) == 0u && lid < workgroup_size) {
        let t = shared_prod[lid];
        shared_prod[lid] = shared_prod[lid + 1u];
        shared_prod[lid + 1u] = fe_mul(t, shared_prod[lid + 1u]);
    }
    workgroupBarrier();
}

// Suffix scan helper (reverse prefix scan)
fn suffix_scan(lid: u32, workgroup_size: u32) {
    let last_idx = workgroup_size - 1u;

    // Initialize with reversed array
    shared_suffix[lid] = shared_dx[last_idx - lid];
    workgroupBarrier();

    // Up-sweep for suffix
    if ((lid & 1u) == 1u && lid < workgroup_size) {
        shared_suffix[lid] = fe_mul(shared_suffix[lid - 1u], shared_suffix[lid]);
    }
    workgroupBarrier();

    if ((lid & 3u) == 3u && lid < workgroup_size) {
        shared_suffix[lid] = fe_mul(shared_suffix[lid - 2u], shared_suffix[lid]);
    }
    workgroupBarrier();

    if ((lid & 7u) == 7u && lid < workgroup_size) {
        shared_suffix[lid] = fe_mul(shared_suffix[lid - 4u], shared_suffix[lid]);
    }
    workgroupBarrier();

    if ((lid & 15u) == 15u && lid < workgroup_size) {
        shared_suffix[lid] = fe_mul(shared_suffix[lid - 8u], shared_suffix[lid]);
    }
    workgroupBarrier();

    if ((lid & 31u) == 31u && lid < workgroup_size) {
        shared_suffix[lid] = fe_mul(shared_suffix[lid - 16u], shared_suffix[lid]);
    }
    workgroupBarrier();

    if (workgroup_size >= 64u) {
        if ((lid & 63u) == 63u && lid < workgroup_size) {
            shared_suffix[lid] = fe_mul(shared_suffix[lid - 32u], shared_suffix[lid]);
        }
        workgroupBarrier();
    }

    if (workgroup_size >= 128u) {
        if (lid == 127u) {
            shared_suffix[127u] = fe_mul(shared_suffix[63u], shared_suffix[127u]);
        }
        workgroupBarrier();
    }

    // Set root to identity and down-sweep
    if (lid == last_idx) {
        shared_suffix[last_idx] = fe_one();
    }
    workgroupBarrier();

    if (workgroup_size >= 128u) {
        if (lid == 63u) {
            let t = shared_suffix[63u];
            shared_suffix[63u] = shared_suffix[127u];
            shared_suffix[127u] = fe_mul(t, shared_suffix[127u]);
        }
        workgroupBarrier();
    }

    if (workgroup_size >= 64u) {
        if ((lid & 63u) == 31u && lid < workgroup_size) {
            let t = shared_suffix[lid];
            shared_suffix[lid] = shared_suffix[lid + 32u];
            shared_suffix[lid + 32u] = fe_mul(t, shared_suffix[lid + 32u]);
        }
        workgroupBarrier();
    }

    if ((lid & 31u) == 15u && lid < workgroup_size) {
        let t = shared_suffix[lid];
        shared_suffix[lid] = shared_suffix[lid + 16u];
        shared_suffix[lid + 16u] = fe_mul(t, shared_suffix[lid + 16u]);
    }
    workgroupBarrier();

    if ((lid & 15u) == 7u && lid < workgroup_size) {
        let t = shared_suffix[lid];
        shared_suffix[lid] = shared_suffix[lid + 8u];
        shared_suffix[lid + 8u] = fe_mul(t, shared_suffix[lid + 8u]);
    }
    workgroupBarrier();

    if ((lid & 7u) == 3u && lid < workgroup_size) {
        let t = shared_suffix[lid];
        shared_suffix[lid] = shared_suffix[lid + 4u];
        shared_suffix[lid + 4u] = fe_mul(t, shared_suffix[lid + 4u]);
    }
    workgroupBarrier();

    if ((lid & 3u) == 1u && lid < workgroup_size) {
        let t = shared_suffix[lid];
        shared_suffix[lid] = shared_suffix[lid + 2u];
        shared_suffix[lid + 2u] = fe_mul(t, shared_suffix[lid + 2u]);
    }
    workgroupBarrier();

    if ((lid & 1u) == 0u && lid < workgroup_size) {
        let t = shared_suffix[lid];
        shared_suffix[lid] = shared_suffix[lid + 1u];
        shared_suffix[lid + 1u] = fe_mul(t, shared_suffix[lid + 1u]);
    }
    workgroupBarrier();
}

// -----------------------------------------------------------------------------
// Main compute shader - Cross-platform optimized
// -----------------------------------------------------------------------------

@compute @workgroup_size(WORKGROUP_SIZE_X)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>
) {
    let kid = global_id.x;
    let lid = local_id.x;

    // Use runtime workgroup size or fallback to constant
    let workgroup_size = select(WORKGROUP_SIZE_X, config.workgroup_size, config.workgroup_size > 0u);
    let last_idx = workgroup_size - 1u;

    // Load kangaroo state
    var k: Kangaroo;
    var valid = false;
    if (kid < config.num_kangaroos) {
        k = kangaroos[kid];
        if (k.is_active != 0u) {
            valid = true;
        }
    }

    // Current point in affine coordinates
    var px: array<u32, 8>;
    var py: array<u32, 8>;

    if (valid) {
        px = k.x;
        py = k.y;
    } else {
        // Dummy point for inactive threads (still participate in batch inversion)
        px = fe_one();
        py = fe_one();
    }

    // Track if we already stored a DP this batch
    var dp_stored = false;

    // Main jump loop
    for (var step = 0u; step < config.steps_per_call; step++) {
        // Select jump based on low bits of x coordinate
        let jump_idx = px[0] & 0xFFu;
        let jump_point = jump_points[jump_idx];
        let jump_dist = jump_distances[jump_idx];

        // =====================================================================
        // BATCH INVERSION using Montgomery's trick with Blelloch parallel scan
        // =====================================================================

        // 1. Compute dx = x_jump - x_point
        var dx = fe_sub(jump_point.x, px);
        var dx_was_zero = fe_is_zero(dx);

        // Handle zero case to avoid poisoning the batch
        if (dx_was_zero) {
            dx = fe_one();
        }

        // Store in shared memory
        if (lid < workgroup_size) {
            shared_dx[lid] = dx;
            shared_prod[lid] = dx;
        }
        workgroupBarrier();

        // 2. Compute exclusive prefix scan
        blelloch_upsweep(lid, workgroup_size);
        blelloch_downsweep(lid, workgroup_size);

        // 3. Compute exclusive suffix scan
        suffix_scan(lid, workgroup_size);

        // 4. Compute total product and invert
        if (lid == 0u) {
            // Total = prefix_excl[last] * dx[last]
            let total = fe_mul(shared_prod[last_idx], shared_dx[last_idx]);
            shared_dx[0u] = fe_inv(total);
        }
        workgroupBarrier();

        // 5. Compute individual inverses: dx_inv[i] = inv_total * prefix[i] * suffix[i]
        let inv_total = shared_dx[0u];
        let prefix_excl = shared_prod[lid];
        let suffix_excl = shared_suffix[last_idx - lid];

        let dx_inv = fe_mul(fe_mul(inv_total, prefix_excl), suffix_excl);

        // =====================================================================
        // POINT ADDITION AND DP CHECK
        // =====================================================================

        if (valid) {
            // Check for DP before the jump
            if (!dp_stored) {
                let is_dp = (px[0] & config.dp_mask_lo.x) == 0u;
                if (is_dp) {
                    k.x = px;
                    k.y = py;
                    store_dp(k, kid);
                    dp_stored = true;
                }
            }

            // Perform affine addition: P = P + jump_point
            if (!dx_was_zero) {
                let result = affine_add_with_inv(px, py, jump_point.x, jump_point.y, dx_inv);
                px = result.x;
                py = result.y;

                // Update distance
                k.dist = scalar_add_256(k.dist, jump_dist);
            }
        }

        // Barrier before next iteration to ensure shared memory is clear
        workgroupBarrier();
    }

    // Write back updated state
    if (valid) {
        k.x = px;
        k.y = py;
        kangaroos[kid] = k;
    }
}
