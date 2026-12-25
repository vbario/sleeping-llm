import simd

struct FrameU {
    var view = matrix_identity_float4x4, proj = matrix_identity_float4x4
    var viewProj = matrix_identity_float4x4, invViewProj = matrix_identity_float4x4
    var cam = V4.zero, res = V4.zero, clock = V4.zero, sun = V4.zero, lens = V4.zero
    var pointer = V4.zero, post = V4.zero, sky = V4.zero
    var p0 = V4.zero, p1 = V4.zero, p2 = V4.zero, p3 = V4.zero
}

struct Group {
    var color = V4.zero, motion = V4(0.02, 0, 0, 1), form = V4(0, 0, 0, 1), shift = V4.zero
    init() {}
    init(_ c: V3, _ gain: Float, noise: Float = 0.02, pulse: Float = 0, pulseGain: Float = 0, spring: Float = 1,
         cull: Float = 0, surface: Float = 0, lift: Float = 0, size: Float = 1, shift: V3 = .zero, spin: Float = 0) {
        color = V4(c, gain); motion = V4(noise, pulse, pulseGain, spring)
        form = V4(cull, surface, lift, size); self.shift = V4(shift, spin)
    }
}

struct Impulse { var posRadius: V4; var color: V4 }
struct Inst { var posEm: V4; var scaleRough: V4; var quat: V4; var color: V4 }
struct Seg { var a: V4, b: V4, colA: V4, colB: V4, flow: V4 }
struct MeshU { var model: M4; var color: V4; var deep: V4; var look: V4 }
struct PhysU {
    var sense = V4(0.40, 0.012, 0.42, 0.0011)
    var food: (V4, V4, V4, V4, V4, V4, V4, V4, V4, V4, V4, V4) = (.zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero, .zero)
    var misc = V4(0.90, 0, 0, 0.16)
}

enum Solid: Int, CaseIterable { case sphere, box, cylinder, torus, cone }

struct Orbit: Equatable {
    var yaw: Float = 0.6, pitch: Float = 0.15, dist: Float = 5, look = V3.zero, fov: Float = 0.56, shift = V2(0.24, 0)
}

struct MeshLook { var presence: Float = 0; var xray: Float = 0; var color = V3(0.7, 0.7, 0.7); var deep = V3(0.4, 0.4, 0.4); var rough: Float = 0.5; var glow: Float = 0; var offset = V3.zero }

enum Mark { case dot, ring, none }
struct Tag3D {
    var text: String; var p: V3; var ink: Ink = .pearl; var alpha: Float = 1; var size: Float = 13
    var offset = V2(18, -18); var mark: Mark = .dot; var mono = false; var strong = false
}

/// Everything a scene says about one frame.
struct FrameDesc {
    var orbit = Orbit()
    var day: Float = 0
    var groups = [Group](repeating: Group(), count: 512)
    var solids: [[Inst]] = Array(repeating: [], count: Solid.allCases.count)
    var segs: [Seg] = []
    var impulses: [Impulse] = []
    var mesh = [MeshLook](repeating: MeshLook(), count: 12)
    var brainModel = matrix_identity_float4x4
    var sunDir = V3(0.45, 0.8, 0.5), sun: Float = 1
    var synapse: (grow: Float, active: Float, mg: Float, tag: Float, psd: Float, ca: Float, presence: Float, cut: Float)?
    var phys: PhysU?
    var dish = V4(0, 0, 0, 1)
    var dishFade: Float = 1
    var turbulence: Float = 1.0, settle: Float = 1
    var glow: Float = 1, bloom: Float = 0.085, vignette: Float = 0.5, grain: Float = 1
    var aperture: Float = 0, focus: Float = 5
    var stars: Float = 0, haze: Float = 1, horizon: Float = 0
    var tags: [Tag3D] = []

    mutating func solid(_ k: Solid, _ p: V3, _ s: V3, _ c: V3, glow: Float = 0, rough: Float = 0.45, fade: Float = 1, q: V4 = noTurn) {
        guard fade > 0.01 else { return }
        solids[k.rawValue].append(Inst(posEm: V4(p, glow), scaleRough: V4(s, rough), quat: q, color: V4(c, fade)))
    }
    mutating func ball(_ p: V3, _ r: Float, _ c: V3, glow: Float = 0, rough: Float = 0.35, fade: Float = 1) {
        solid(.sphere, p, V3(repeating: r), c, glow: glow, rough: rough, fade: fade)
    }
    mutating func rod(_ a: V3, _ b: V3, _ r: Float, _ c: V3, glow: Float = 0, rough: Float = 0.5, fade: Float = 1) {
        let d = b - a, l = length(d); guard l > 1e-5 else { return }
        solid(.cylinder, (a + b) / 2, V3(r, l / 2, r), c, glow: glow, rough: rough, fade: fade, q: quat(from: V3(0, 1, 0), to: d))
    }
    mutating func line(_ a: V3, _ b: V3, _ w: Float, _ c: V3, _ alpha: Float, _ c2: V3? = nil, _ alpha2: Float? = nil,
                       flow: Float = 0, phase: Float = 0, pulse: Float = 0) {
        let al2 = alpha2 ?? alpha
        guard alpha > 0.002 || al2 > 0.002 else { return }
        segs.append(Seg(a: V4(a, w), b: V4(b, w), colA: V4(c, alpha), colB: V4(c2 ?? c, al2), flow: V4(flow, phase, pulse, 0)))
    }
    mutating func curve(_ n: Int, _ w: Float, _ c: V3, _ alpha: Float, flow: Float = 0, pulse: Float = 0, cycles: Float = 1, _ f: (Float) -> V3) {
        var a = f(0)
        for i in 1...n {
            let b = f(Float(i) / Float(n))
            line(a, b, w, c, alpha, flow: flow, phase: Float(i) / Float(n) * cycles, pulse: pulse); a = b
        }
    }
    mutating func ringLine(_ c: V3, _ r: Float, _ w: Float, _ col: V3, _ alpha: Float, n: Int = 96, axis: V3 = V3(0, 1, 0), flow: Float = 0, pulse: Float = 0) {
        let q = simd_quatf(from: V3(0, 1, 0), to: normalize(axis))
        curve(n, w, col, alpha, flow: flow, pulse: pulse) { t in c + q.act(V3(cos(t * tau), 0, sin(t * tau)) * r) }
    }
    mutating func spark(_ p: V3, _ r: Float, _ c: V3, _ a: Float) {
        if impulses.count < 48, a > 0.004 { impulses.append(Impulse(posRadius: V4(p, r), color: V4(c, a))) }
    }
    mutating func tag(_ s: String, _ p: V3, _ i: Ink = .pearl, alpha: Float = 1, size: Float = 13, offset: V2 = V2(18, -18), mark: Mark = .dot, mono: Bool = false, strong: Bool = false) {
        if alpha > 0.02 { tags.append(Tag3D(text: s, p: p, ink: i, alpha: alpha, size: size, offset: offset, mark: mark, mono: mono, strong: strong)) }
    }
}
