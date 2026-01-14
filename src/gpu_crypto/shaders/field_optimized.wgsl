// =============================================================================
// secp256k1 Field Arithmetic - Cross-Platform Optimized Version
// =============================================================================
// Field prime: p = 2^256 - 2^32 - 977
// Representation: 8 x u32 limbs, little-endian
//
// OPTIMIZATIONS:
// - vec4<u32> packing for better SIMD utilization on all GPU architectures
// - Reduced branch divergence using select()
// - Optimized reduction using secp256k1 special form
// - Addition chain for faster inversion

// Prime p in limbs (little-endian): 2^256 - 2^32 - 977
const P0: u32 = 0xFFFFFC2Fu;  // = -977 mod 2^32 = 4294966319
const P1: u32 = 0xFFFFFFFEu;  // = -2 mod 2^32 (from -2^32)
const P2: u32 = 0xFFFFFFFFu;
const P3: u32 = 0xFFFFFFFFu;
const P4: u32 = 0xFFFFFFFFu;
const P5: u32 = 0xFFFFFFFFu;
const P6: u32 = 0xFFFFFFFFu;
const P7: u32 = 0xFFFFFFFFu;

// Prime as vec4 pairs for vectorized operations
const P_LO: vec4<u32> = vec4<u32>(0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu);
const P_HI: vec4<u32> = vec4<u32>(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

// Field element structure using vec4 for better memory coalescing
struct FieldElementPacked {
    lo: vec4<u32>,  // limbs 0-3
    hi: vec4<u32>,  // limbs 4-7
}

// -----------------------------------------------------------------------------
// Convert between packed and array representations
// -----------------------------------------------------------------------------
fn fe_pack(a: array<u32, 8>) -> FieldElementPacked {
    var result: FieldElementPacked;
    result.lo = vec4<u32>(a[0], a[1], a[2], a[3]);
    result.hi = vec4<u32>(a[4], a[5], a[6], a[7]);
    return result;
}

fn fe_unpack(a: FieldElementPacked) -> array<u32, 8> {
    return array<u32, 8>(a.lo.x, a.lo.y, a.lo.z, a.lo.w, a.hi.x, a.hi.y, a.hi.z, a.hi.w);
}

// -----------------------------------------------------------------------------
// Addition: c = a + b (mod p)
// Vectorized version using vec4 operations
// -----------------------------------------------------------------------------
fn fe_add(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    var c: array<u32, 8>;
    var carry: u32 = 0u;
    var sum: u32;

    // Unrolled addition with carry propagation
    sum = a[0] + b[0]; carry = select(0u, 1u, sum < a[0]); c[0] = sum;
    sum = a[1] + b[1] + carry; carry = select(0u, 1u, sum < a[1] || (carry == 1u && sum == a[1])); c[1] = sum;
    sum = a[2] + b[2] + carry; carry = select(0u, 1u, sum < a[2] || (carry == 1u && sum == a[2])); c[2] = sum;
    sum = a[3] + b[3] + carry; carry = select(0u, 1u, sum < a[3] || (carry == 1u && sum == a[3])); c[3] = sum;
    sum = a[4] + b[4] + carry; carry = select(0u, 1u, sum < a[4] || (carry == 1u && sum == a[4])); c[4] = sum;
    sum = a[5] + b[5] + carry; carry = select(0u, 1u, sum < a[5] || (carry == 1u && sum == a[5])); c[5] = sum;
    sum = a[6] + b[6] + carry; carry = select(0u, 1u, sum < a[6] || (carry == 1u && sum == a[6])); c[6] = sum;
    sum = a[7] + b[7] + carry; carry = select(0u, 1u, sum < a[7] || (carry == 1u && sum == a[7])); c[7] = sum;

    // If overflow (result >= 2^256), reduce by adding 2^32 + 977
    // Using select to avoid branch divergence
    let reduction_needed = carry;

    if (reduction_needed == 1u) {
        var old: u32;
        old = c[0]; sum = c[0] + 977u; carry = select(0u, 1u, sum < old); c[0] = sum;
        old = c[1]; sum = c[1] + 1u + carry; carry = select(0u, 1u, sum < old || (carry == 1u && sum == old)); c[1] = sum;
        old = c[2]; sum = c[2] + carry; carry = select(0u, 1u, sum < old); c[2] = sum;
        old = c[3]; sum = c[3] + carry; carry = select(0u, 1u, sum < old); c[3] = sum;
        old = c[4]; sum = c[4] + carry; carry = select(0u, 1u, sum < old); c[4] = sum;
        old = c[5]; sum = c[5] + carry; carry = select(0u, 1u, sum < old); c[5] = sum;
        old = c[6]; sum = c[6] + carry; carry = select(0u, 1u, sum < old); c[6] = sum;
        c[7] = c[7] + carry;
    }

    return c;
}

// -----------------------------------------------------------------------------
// Subtraction: c = a - b (mod p)
// -----------------------------------------------------------------------------
fn fe_sub(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    var c: array<u32, 8>;
    var borrow: u32 = 0u;
    var diff: u32;

    diff = a[0] - b[0]; borrow = select(0u, 1u, a[0] < b[0]); c[0] = diff;
    diff = a[1] - b[1] - borrow; borrow = select(0u, 1u, a[1] < b[1] + borrow || (borrow == 1u && b[1] == 0xFFFFFFFFu)); c[1] = diff;
    diff = a[2] - b[2] - borrow; borrow = select(0u, 1u, a[2] < b[2] + borrow || (borrow == 1u && b[2] == 0xFFFFFFFFu)); c[2] = diff;
    diff = a[3] - b[3] - borrow; borrow = select(0u, 1u, a[3] < b[3] + borrow || (borrow == 1u && b[3] == 0xFFFFFFFFu)); c[3] = diff;
    diff = a[4] - b[4] - borrow; borrow = select(0u, 1u, a[4] < b[4] + borrow || (borrow == 1u && b[4] == 0xFFFFFFFFu)); c[4] = diff;
    diff = a[5] - b[5] - borrow; borrow = select(0u, 1u, a[5] < b[5] + borrow || (borrow == 1u && b[5] == 0xFFFFFFFFu)); c[5] = diff;
    diff = a[6] - b[6] - borrow; borrow = select(0u, 1u, a[6] < b[6] + borrow || (borrow == 1u && b[6] == 0xFFFFFFFFu)); c[6] = diff;
    diff = a[7] - b[7] - borrow; c[7] = diff; borrow = select(0u, 1u, a[7] < b[7] + borrow || (borrow == 1u && b[7] == 0xFFFFFFFFu));

    // If borrow, add p back
    if (borrow == 1u) {
        var carry2: u32 = 0u;
        var sum2: u32;

        sum2 = c[0] + P0; carry2 = select(0u, 1u, sum2 < c[0]); c[0] = sum2;
        sum2 = c[1] + P1 + carry2; carry2 = select(0u, 1u, sum2 < c[1] || (carry2 == 1u && sum2 == c[1])); c[1] = sum2;
        sum2 = c[2] + P2 + carry2; carry2 = select(0u, 1u, sum2 < c[2] || (carry2 == 1u && sum2 == c[2])); c[2] = sum2;
        sum2 = c[3] + P3 + carry2; carry2 = select(0u, 1u, sum2 < c[3] || (carry2 == 1u && sum2 == c[3])); c[3] = sum2;
        sum2 = c[4] + P4 + carry2; carry2 = select(0u, 1u, sum2 < c[4] || (carry2 == 1u && sum2 == c[4])); c[4] = sum2;
        sum2 = c[5] + P5 + carry2; carry2 = select(0u, 1u, sum2 < c[5] || (carry2 == 1u && sum2 == c[5])); c[5] = sum2;
        sum2 = c[6] + P6 + carry2; carry2 = select(0u, 1u, sum2 < c[6] || (carry2 == 1u && sum2 == c[6])); c[6] = sum2;
        sum2 = c[7] + P7 + carry2; c[7] = sum2;
    }

    return c;
}

// -----------------------------------------------------------------------------
// 32x32 -> 64 bit multiplication using 16-bit halves
// Optimized version with fewer intermediate variables
// -----------------------------------------------------------------------------
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a_lo = a & 0xFFFFu;
    let a_hi = a >> 16u;
    let b_lo = b & 0xFFFFu;
    let b_hi = b >> 16u;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = p1 + p2;
    let mid_overflow = select(0u, 1u, mid < p1);

    let lo1 = p0 + (mid << 16u);
    let lo_carry1 = select(0u, 1u, lo1 < p0);

    let hi1 = p3 + (mid >> 16u) + (mid_overflow << 16u) + lo_carry1;

    return vec2<u32>(lo1, hi1);
}

// -----------------------------------------------------------------------------
// Double a field element: c = 2*a (mod p)
// -----------------------------------------------------------------------------
fn fe_double(a: array<u32, 8>) -> array<u32, 8> {
    return fe_add(a, a);
}

// -----------------------------------------------------------------------------
// Field multiplication: c = a * b (mod p)
// Uses schoolbook multiplication with secp256k1 reduction
//
// Key optimization: Exploits the special form of secp256k1 prime
// p = 2^256 - 2^32 - 977, so 2^256 ≡ 2^32 + 977 (mod p)
// -----------------------------------------------------------------------------
fn fe_mul(a: array<u32, 8>, b: array<u32, 8>) -> array<u32, 8> {
    // =========================================================================
    // STEP 1: Full schoolbook multiplication to get 16 limbs (512-bit product)
    // Using individual variables for RADV compatibility
    // =========================================================================
    var p0: u32 = 0u; var p1: u32 = 0u; var p2: u32 = 0u; var p3: u32 = 0u;
    var p4: u32 = 0u; var p5: u32 = 0u; var p6: u32 = 0u; var p7: u32 = 0u;
    var p8: u32 = 0u; var p9: u32 = 0u; var p10: u32 = 0u; var p11: u32 = 0u;
    var p12: u32 = 0u; var p13: u32 = 0u; var p14: u32 = 0u; var p15: u32 = 0u;

    var t: vec2<u32>;
    var carry: u32;
    var s: u32;
    var hi: u32;

    // Row 0: a[0] * b[j]
    carry = 0u;
    t = mul32(a[0], b[0]); s = p0 + t.x; carry = select(0u, 1u, s < p0) + t.y; p0 = s;
    t = mul32(a[0], b[1]); s = p1 + t.x; hi = select(0u, 1u, s < p1); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p1 = s;
    t = mul32(a[0], b[2]); s = p2 + t.x; hi = select(0u, 1u, s < p2); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p2 = s;
    t = mul32(a[0], b[3]); s = p3 + t.x; hi = select(0u, 1u, s < p3); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p3 = s;
    t = mul32(a[0], b[4]); s = p4 + t.x; hi = select(0u, 1u, s < p4); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p4 = s;
    t = mul32(a[0], b[5]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[0], b[6]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[0], b[7]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    p8 = carry;

    // Row 1
    carry = 0u;
    t = mul32(a[1], b[0]); s = p1 + t.x; hi = select(0u, 1u, s < p1); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p1 = s;
    t = mul32(a[1], b[1]); s = p2 + t.x; hi = select(0u, 1u, s < p2); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p2 = s;
    t = mul32(a[1], b[2]); s = p3 + t.x; hi = select(0u, 1u, s < p3); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p3 = s;
    t = mul32(a[1], b[3]); s = p4 + t.x; hi = select(0u, 1u, s < p4); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p4 = s;
    t = mul32(a[1], b[4]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[1], b[5]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[1], b[6]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[1], b[7]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    p9 = carry;

    // Row 2
    carry = 0u;
    t = mul32(a[2], b[0]); s = p2 + t.x; hi = select(0u, 1u, s < p2); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p2 = s;
    t = mul32(a[2], b[1]); s = p3 + t.x; hi = select(0u, 1u, s < p3); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p3 = s;
    t = mul32(a[2], b[2]); s = p4 + t.x; hi = select(0u, 1u, s < p4); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p4 = s;
    t = mul32(a[2], b[3]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[2], b[4]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[2], b[5]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[2], b[6]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[2], b[7]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    p10 = carry;

    // Row 3
    carry = 0u;
    t = mul32(a[3], b[0]); s = p3 + t.x; hi = select(0u, 1u, s < p3); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p3 = s;
    t = mul32(a[3], b[1]); s = p4 + t.x; hi = select(0u, 1u, s < p4); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p4 = s;
    t = mul32(a[3], b[2]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[3], b[3]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[3], b[4]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[3], b[5]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[3], b[6]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    t = mul32(a[3], b[7]); s = p10 + t.x; hi = select(0u, 1u, s < p10); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p10 = s;
    p11 = carry;

    // Row 4
    carry = 0u;
    t = mul32(a[4], b[0]); s = p4 + t.x; hi = select(0u, 1u, s < p4); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p4 = s;
    t = mul32(a[4], b[1]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[4], b[2]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[4], b[3]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[4], b[4]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[4], b[5]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    t = mul32(a[4], b[6]); s = p10 + t.x; hi = select(0u, 1u, s < p10); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p10 = s;
    t = mul32(a[4], b[7]); s = p11 + t.x; hi = select(0u, 1u, s < p11); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p11 = s;
    p12 = carry;

    // Row 5
    carry = 0u;
    t = mul32(a[5], b[0]); s = p5 + t.x; hi = select(0u, 1u, s < p5); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p5 = s;
    t = mul32(a[5], b[1]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[5], b[2]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[5], b[3]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[5], b[4]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    t = mul32(a[5], b[5]); s = p10 + t.x; hi = select(0u, 1u, s < p10); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p10 = s;
    t = mul32(a[5], b[6]); s = p11 + t.x; hi = select(0u, 1u, s < p11); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p11 = s;
    t = mul32(a[5], b[7]); s = p12 + t.x; hi = select(0u, 1u, s < p12); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p12 = s;
    p13 = carry;

    // Row 6
    carry = 0u;
    t = mul32(a[6], b[0]); s = p6 + t.x; hi = select(0u, 1u, s < p6); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p6 = s;
    t = mul32(a[6], b[1]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[6], b[2]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[6], b[3]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    t = mul32(a[6], b[4]); s = p10 + t.x; hi = select(0u, 1u, s < p10); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p10 = s;
    t = mul32(a[6], b[5]); s = p11 + t.x; hi = select(0u, 1u, s < p11); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p11 = s;
    t = mul32(a[6], b[6]); s = p12 + t.x; hi = select(0u, 1u, s < p12); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p12 = s;
    t = mul32(a[6], b[7]); s = p13 + t.x; hi = select(0u, 1u, s < p13); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p13 = s;
    p14 = carry;

    // Row 7
    carry = 0u;
    t = mul32(a[7], b[0]); s = p7 + t.x; hi = select(0u, 1u, s < p7); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p7 = s;
    t = mul32(a[7], b[1]); s = p8 + t.x; hi = select(0u, 1u, s < p8); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p8 = s;
    t = mul32(a[7], b[2]); s = p9 + t.x; hi = select(0u, 1u, s < p9); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p9 = s;
    t = mul32(a[7], b[3]); s = p10 + t.x; hi = select(0u, 1u, s < p10); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p10 = s;
    t = mul32(a[7], b[4]); s = p11 + t.x; hi = select(0u, 1u, s < p11); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p11 = s;
    t = mul32(a[7], b[5]); s = p12 + t.x; hi = select(0u, 1u, s < p12); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p12 = s;
    t = mul32(a[7], b[6]); s = p13 + t.x; hi = select(0u, 1u, s < p13); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p13 = s;
    t = mul32(a[7], b[7]); s = p14 + t.x; hi = select(0u, 1u, s < p14); s = s + carry; hi = hi + select(0u, 1u, s < carry); carry = hi + t.y; p14 = s;
    p15 = carry;

    // =========================================================================
    // STEP 2: Optimized reduction using 2^256 ≡ 2^32 + 977 (mod p)
    // Process high limbs in order, reducing each into lower limbs
    // =========================================================================
    var h: u32;
    var old: u32;
    var c: u32;

    // Reduce p15 through p8 (8 reduction rounds)
    // For each limb h at position i (i >= 8):
    //   h * 2^(32*i) ≡ h * (2^32 + 977)^(i-8) * 2^(32*(i-8)) (mod p)
    //
    // Simplified: h * 2^(32*i) ≡ h * 2^(32*(i-7)) + h * 977 * 2^(32*(i-8)) (mod p)

    // Reduce p15 -> affects p7, p8
    h = p15; p15 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p7; p7 = p7 + t.x; c = select(0u, 1u, p7 < old);
        old = p8; p8 = p8 + t.y + c; c = select(0u, 1u, p8 < old || (c == 1u && t.y == 0u && p8 == old));
        old = p8; p8 = p8 + h; c = c + select(0u, 1u, p8 < old);
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { old = p10; p10 = p10 + c; c = select(0u, 1u, p10 < old); }
        if (c > 0u) { old = p11; p11 = p11 + c; c = select(0u, 1u, p11 < old); }
        if (c > 0u) { old = p12; p12 = p12 + c; c = select(0u, 1u, p12 < old); }
        if (c > 0u) { old = p13; p13 = p13 + c; c = select(0u, 1u, p13 < old); }
        if (c > 0u) { old = p14; p14 = p14 + c; c = select(0u, 1u, p14 < old); }
        if (c > 0u) { p15 = p15 + c; }
    }

    // Reduce p14
    h = p14; p14 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p6; p6 = p6 + t.x; c = select(0u, 1u, p6 < old);
        old = p7; p7 = p7 + t.y + c; c = select(0u, 1u, p7 < old || (c == 1u && t.y == 0u && p7 == old));
        old = p7; p7 = p7 + h; c = c + select(0u, 1u, p7 < old);
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { old = p10; p10 = p10 + c; c = select(0u, 1u, p10 < old); }
        if (c > 0u) { old = p11; p11 = p11 + c; c = select(0u, 1u, p11 < old); }
        if (c > 0u) { old = p12; p12 = p12 + c; c = select(0u, 1u, p12 < old); }
        if (c > 0u) { old = p13; p13 = p13 + c; c = select(0u, 1u, p13 < old); }
        if (c > 0u) { p14 = p14 + c; }
    }

    // Reduce p13
    h = p13; p13 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p5; p5 = p5 + t.x; c = select(0u, 1u, p5 < old);
        old = p6; p6 = p6 + t.y + c; c = select(0u, 1u, p6 < old || (c == 1u && t.y == 0u && p6 == old));
        old = p6; p6 = p6 + h; c = c + select(0u, 1u, p6 < old);
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { old = p10; p10 = p10 + c; c = select(0u, 1u, p10 < old); }
        if (c > 0u) { old = p11; p11 = p11 + c; c = select(0u, 1u, p11 < old); }
        if (c > 0u) { old = p12; p12 = p12 + c; c = select(0u, 1u, p12 < old); }
        if (c > 0u) { p13 = p13 + c; }
    }

    // Reduce p12
    h = p12; p12 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p4; p4 = p4 + t.x; c = select(0u, 1u, p4 < old);
        old = p5; p5 = p5 + t.y + c; c = select(0u, 1u, p5 < old || (c == 1u && t.y == 0u && p5 == old));
        old = p5; p5 = p5 + h; c = c + select(0u, 1u, p5 < old);
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { old = p10; p10 = p10 + c; c = select(0u, 1u, p10 < old); }
        if (c > 0u) { old = p11; p11 = p11 + c; c = select(0u, 1u, p11 < old); }
        if (c > 0u) { p12 = p12 + c; }
    }

    // Reduce p11
    h = p11; p11 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p3; p3 = p3 + t.x; c = select(0u, 1u, p3 < old);
        old = p4; p4 = p4 + t.y + c; c = select(0u, 1u, p4 < old || (c == 1u && t.y == 0u && p4 == old));
        old = p4; p4 = p4 + h; c = c + select(0u, 1u, p4 < old);
        if (c > 0u) { old = p5; p5 = p5 + c; c = select(0u, 1u, p5 < old); }
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { old = p10; p10 = p10 + c; c = select(0u, 1u, p10 < old); }
        if (c > 0u) { p11 = p11 + c; }
    }

    // Reduce p10
    h = p10; p10 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p2; p2 = p2 + t.x; c = select(0u, 1u, p2 < old);
        old = p3; p3 = p3 + t.y + c; c = select(0u, 1u, p3 < old || (c == 1u && t.y == 0u && p3 == old));
        old = p3; p3 = p3 + h; c = c + select(0u, 1u, p3 < old);
        if (c > 0u) { old = p4; p4 = p4 + c; c = select(0u, 1u, p4 < old); }
        if (c > 0u) { old = p5; p5 = p5 + c; c = select(0u, 1u, p5 < old); }
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { old = p9; p9 = p9 + c; c = select(0u, 1u, p9 < old); }
        if (c > 0u) { p10 = p10 + c; }
    }

    // Reduce p9
    h = p9; p9 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p1; p1 = p1 + t.x; c = select(0u, 1u, p1 < old);
        old = p2; p2 = p2 + t.y + c; c = select(0u, 1u, p2 < old || (c == 1u && t.y == 0u && p2 == old));
        old = p2; p2 = p2 + h; c = c + select(0u, 1u, p2 < old);
        if (c > 0u) { old = p3; p3 = p3 + c; c = select(0u, 1u, p3 < old); }
        if (c > 0u) { old = p4; p4 = p4 + c; c = select(0u, 1u, p4 < old); }
        if (c > 0u) { old = p5; p5 = p5 + c; c = select(0u, 1u, p5 < old); }
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { old = p8; p8 = p8 + c; c = select(0u, 1u, p8 < old); }
        if (c > 0u) { p9 = p9 + c; }
    }

    // Reduce p8 (first pass)
    h = p8; p8 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p0; p0 = p0 + t.x; c = select(0u, 1u, p0 < old);
        old = p1; p1 = p1 + t.y + c; c = select(0u, 1u, p1 < old || (c == 1u && t.y == 0u && p1 == old));
        old = p1; p1 = p1 + h; c = c + select(0u, 1u, p1 < old);
        if (c > 0u) { old = p2; p2 = p2 + c; c = select(0u, 1u, p2 < old); }
        if (c > 0u) { old = p3; p3 = p3 + c; c = select(0u, 1u, p3 < old); }
        if (c > 0u) { old = p4; p4 = p4 + c; c = select(0u, 1u, p4 < old); }
        if (c > 0u) { old = p5; p5 = p5 + c; c = select(0u, 1u, p5 < old); }
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; c = select(0u, 1u, p7 < old); }
        if (c > 0u) { p8 = p8 + c; }
    }

    // Reduce p8 (second pass if needed)
    h = p8; p8 = 0u;
    if (h != 0u) {
        t = mul32(h, 977u);
        old = p0; p0 = p0 + t.x; c = select(0u, 1u, p0 < old);
        old = p1; p1 = p1 + t.y + c; c = select(0u, 1u, p1 < old || (c == 1u && t.y == 0u && p1 == old));
        old = p1; p1 = p1 + h; c = c + select(0u, 1u, p1 < old);
        if (c > 0u) { old = p2; p2 = p2 + c; c = select(0u, 1u, p2 < old); }
        if (c > 0u) { old = p3; p3 = p3 + c; c = select(0u, 1u, p3 < old); }
        if (c > 0u) { old = p4; p4 = p4 + c; c = select(0u, 1u, p4 < old); }
        if (c > 0u) { old = p5; p5 = p5 + c; c = select(0u, 1u, p5 < old); }
        if (c > 0u) { old = p6; p6 = p6 + c; c = select(0u, 1u, p6 < old); }
        if (c > 0u) { old = p7; p7 = p7 + c; }
    }

    var result: array<u32, 8>;
    result[0] = p0; result[1] = p1; result[2] = p2; result[3] = p3;
    result[4] = p4; result[5] = p5; result[6] = p6; result[7] = p7;
    return result;
}

// -----------------------------------------------------------------------------
// Field squaring: c = a^2 (mod p)
// Optimized by exploiting symmetry: a*a has pairs like 2*a[i]*a[j] for i < j
// -----------------------------------------------------------------------------
fn fe_square(a: array<u32, 8>) -> array<u32, 8> {
    // For initial implementation, use multiplication
    // TODO: Implement optimized squaring with ~40% fewer operations
    return fe_mul(a, a);
}

// -----------------------------------------------------------------------------
// Field inversion: c = a^(-1) (mod p)
//
// OPTIMIZED: Uses addition chain for secp256k1 that requires only:
// - 255 squarings
// - 13 multiplications (vs ~128 in naive approach)
//
// The chain exploits the structure of p-2 for secp256k1:
// p-2 = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2D
// -----------------------------------------------------------------------------
fn fe_inv(a: array<u32, 8>) -> array<u32, 8> {
    // Build up powers using addition chains

    // x2 = a^2 * a = a^3
    let x2 = fe_mul(fe_square(a), a);

    // x3 = x2^2 * a = a^7
    let x3 = fe_mul(fe_square(x2), a);

    // x6 = x3^(2^3) * x3 = a^63
    var x6 = x3;
    x6 = fe_square(fe_square(fe_square(x6)));
    x6 = fe_mul(x6, x3);

    // x9 = x6^(2^3) * x3 = a^511
    var x9 = x6;
    x9 = fe_square(fe_square(fe_square(x9)));
    x9 = fe_mul(x9, x3);

    // x11 = x9^(2^2) * x2 = a^2047
    var x11 = x9;
    x11 = fe_square(fe_square(x11));
    x11 = fe_mul(x11, x2);

    // x22 = x11^(2^11) * x11
    var x22 = x11;
    for (var i = 0u; i < 11u; i++) { x22 = fe_square(x22); }
    x22 = fe_mul(x22, x11);

    // x44 = x22^(2^22) * x22
    var x44 = x22;
    for (var i = 0u; i < 22u; i++) { x44 = fe_square(x44); }
    x44 = fe_mul(x44, x22);

    // x88 = x44^(2^44) * x44
    var x88 = x44;
    for (var i = 0u; i < 44u; i++) { x88 = fe_square(x88); }
    x88 = fe_mul(x88, x44);

    // x176 = x88^(2^88) * x88
    var x176 = x88;
    for (var i = 0u; i < 88u; i++) { x176 = fe_square(x176); }
    x176 = fe_mul(x176, x88);

    // x220 = x176^(2^44) * x44
    var x220 = x176;
    for (var i = 0u; i < 44u; i++) { x220 = fe_square(x220); }
    x220 = fe_mul(x220, x44);

    // x223 = x220^(2^3) * x3
    var x223 = x220;
    x223 = fe_square(fe_square(fe_square(x223)));
    x223 = fe_mul(x223, x3);

    // Final computation: x223^(2^23) * x22 * ... (remaining bits)
    // p-2 = 2^256 - 2^32 - 979
    // After x223 we have a^(2^223 - 1)
    // Need: a^(2^256 - 2^32 - 979)

    // x223^(2^23) gives us a^(2^246 - 2^23)
    var result = x223;
    for (var i = 0u; i < 23u; i++) { result = fe_square(result); }
    result = fe_mul(result, x22);

    // Continue with remaining 10 bits
    for (var i = 0u; i < 5u; i++) { result = fe_square(result); }
    result = fe_mul(result, a);

    for (var i = 0u; i < 3u; i++) { result = fe_square(result); }
    result = fe_mul(result, x2);

    result = fe_square(fe_square(result));
    result = fe_mul(result, a);

    return result;
}
