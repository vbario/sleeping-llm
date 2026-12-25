import simd
import Foundation

typealias V2 = SIMD2<Float>
typealias V3 = SIMD3<Float>
typealias V4 = SIMD4<Float>
typealias M4 = simd_float4x4

let tau: Float = .pi * 2

@inline(__always) func mix(_ a: Float, _ b: Float, _ t: Float) -> Float { a + (b - a) * t }
@inline(__always) func mix(_ a: V3, _ b: V3, _ t: Float) -> V3 { a + (b - a) * t }
@inline(__always) func sat(_ x: Float) -> Float { min(max(x, 0), 1) }
@inline(__always) func smooth(_ a: Float, _ b: Float, _ x: Float) -> Float {
    let t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t)
}
@inline(__always) func bump(_ x: Float, _ c: Float, _ w: Float) -> Float { exp(-((x - c) / w) * ((x - c) / w)) }
func ease(_ rate: Float, _ dt: Float) -> Float { 1 - exp(-rate * dt) }

/// Small deterministic generator, so that a cloud looks the same on every launch.
struct RNG {
    var s: UInt64
    init(_ seed: UInt64) { s = seed &* 0x9E3779B97F4A7C15 | 1 }
    @inline(__always) mutating func next() -> UInt64 {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s
    }
    @inline(__always) mutating func f() -> Float { Float(next() >> 40) * (1 / 16777216) }
    @inline(__always) mutating func f(_ a: Float, _ b: Float) -> Float { a + (b - a) * f() }
    @inline(__always) mutating func i(_ n: Int) -> Int { Int(next() >> 33) % n }
    mutating func gauss() -> Float {
        let u = max(f(), 1e-7), v = f()
        return (-2 * log(u)).squareRoot() * cos(tau * v)
    }
    mutating func dir() -> V3 {
        let z = f(-1, 1), a = f() * tau, r = (1 - z * z).squareRoot()
        return V3(r * cos(a), z, r * sin(a))
    }
    mutating func ball() -> V3 { dir() * pow(f(), 1 / 3) }
}

func hash(_ n: Int, _ salt: Int = 0) -> Float { var r = RNG(UInt64(bitPattern: Int64(n &* 7919 &+ salt &* 104729 &+ 17))); _ = r.next(); _ = r.next(); return r.f() }

func perspective(fovY: Float, aspect: Float, near: Float, far: Float, shift: V2 = .zero) -> M4 {
    let y = 1 / tan(fovY * 0.5), x = y / aspect, z = far / (near - far)
    return M4(V4(x, 0, 0, 0), V4(0, y, 0, 0), V4(-shift.x, -shift.y, z, -1), V4(0, 0, z * near, 0))
}
func lookAt(_ eye: V3, _ c: V3, _ up: V3 = V3(0, 1, 0)) -> M4 {
    let f = normalize(c - eye), s = normalize(cross(f, up)), u = cross(s, f)
    return M4(V4(s.x, u.x, -f.x, 0), V4(s.y, u.y, -f.y, 0), V4(s.z, u.z, -f.z, 0),
              V4(-dot(s, eye), -dot(u, eye), dot(f, eye), 1))
}
func translate(_ t: V3) -> M4 { var m = matrix_identity_float4x4; m.columns.3 = V4(t, 1); return m }
func scaling(_ s: V3) -> M4 { M4(diagonal: V4(s, 1)) }
func rotY(_ a: Float) -> M4 { M4(simd_quatf(angle: a, axis: V3(0, 1, 0))) }

func quat(from a: V3, to b: V3) -> V4 {
    let q = simd_quatf(from: normalize(a), to: normalize(b)); return q.vector
}
let noTurn = V4(0, 0, 0, 1)
func turn(_ a: Float, _ axis: V3) -> V4 { simd_quatf(angle: a, axis: normalize(axis)).vector }

func bezier(_ a: V3, _ b: V3, _ c: V3, _ d: V3, _ t: Float) -> V3 {
    let u = 1 - t
    let p = a * (u * u * u), q = b * (3 * u * u * t), r = c * (3 * u * t * t), s = d * (t * t * t)
    return p + q + r + s
}
