import simd

/// Named looks the brain can take. Each chapter picks one per beat.
struct BrainScene {
    var orbit = Orbit(yaw: 2.35, pitch: 0.12, dist: 4.6, look: V3(0, -0.02, 0))
    var day: Float = 0
    var solid: Float = 0                 // solid cortex presence
    var xray: Float = 0.35               // glassy cortex
    var cortex: Float = 0.5, nuclei: Float = 0, cerebellum: Float = 0.35
    var hippo: Float = 1, amygdala: Float = 0.25, thalamus: Float = 0.25
    var fibre: Float = 0.15, fibreFlow: Float = 0.12, fibrePulse: Float = 0
    var slowWave: Float = 0              // sweeps front to back over the cortex
    var ripples: Float = 0, spindles: Float = 0
    var removed: Float = 0               // medial temporal lobe taken out (H.M.)
    var solidNuclei: Float = 0, solidThalamus: Float = 0, solidAmygdala: Float = 1
    var spin: Float = 0.03
    var stars: Float = 0.5
    var tags: [(String, Int, Ink, V2)] = []   // text, part, ink, offset
}

class BrainWorld: World {
    static let nHip = [5, 6], nAmy = [7, 8], nTha = [9, 10]
    func scene(_ beat: Int, _ k: Tick) -> BrainScene { BrainScene() }
    override func cloud(_ beat: Int) -> String { "brain" }

    override func build(_ key: String, _ b: inout CloudBuilder) { Self.brainCloud(&b) }

    static func brainCloud(_ b: inout CloudBuilder) {
        let front: (V3) -> Float = { ($0.z + 1.05) / 2.1 }
        for p in [0, 1] {
            b.mesh(0.21, part: p, group: 1, size: 0.0042, lift: 0.004, shade: { 0.35 + 0.85 * (1 - $0.depth) }, u: front)
            b.mesh(0.03, part: p, group: 9, size: 0.008, lift: 0.02, shade: { _ in 1 }, u: front)
        }
        for p in [2, 3] { b.mesh(0.055, part: p, group: 2, size: 0.0036, shade: { 0.4 + 0.7 * (1 - $0.depth) }, u: front) }
        b.mesh(0.02, part: 4, group: 3, size: 0.0036)
        for p in nHip { b.mesh(0.028, part: p, group: 4, size: 0.0032, u: { $0.z * 2 }) }
        for p in nAmy { b.mesh(0.010, part: p, group: 5, size: 0.0032) }
        for p in nTha { b.mesh(0.012, part: p, group: 6, size: 0.0032) }
        // stylised fibres between hippocampus and cortex, thalamus and cortex (not tractography)
        let a = b.anatomy
        var rng = RNG(77)
        for (g, from, share) in [(7, nHip, Float(0.17)), (8, nTha, Float(0.05))] {
            let n = g == 7 ? 900 : 260
            var paths: [(V3, V3, V3, V3)] = []
            for i in 0..<n {
                let side = i & 1
                let h = a.sample(from[side], &rng).p, s = a.sample(side, &rng), c = s.p - s.n * 0.06
                let mid = V3(side == 0 ? -0.16 : 0.16, 0.10 + 0.25 * rng.f(), -0.05 + 0.2 * rng.f(-1, 1))
                paths.append((h, h * 0.4 + mid * 0.6 + rng.dir() * 0.04, mix(mid, c, 0.55) + rng.dir() * 0.06, c))
            }
            b.add(share, group: g, size: 0.0026) { r, i, _ in
                let j = i % paths.count, t = r.f(), q = paths[j]
                return Dot(bezier(q.0, q.1, q.2, q.3, t) + r.dir() * 0.004, u: t, shade: 0.5 + 0.5 * hash(j, 3), phase: hash(j, 5))
            }
        }
    }

    static func paintBrain(_ s: BrainScene, _ k: Tick, _ f: inout FrameDesc, yaw: Float = 0) {
        let d = k.day
        f.orbit = s.orbit; f.orbit.yaw += k.t * s.spin
        f.day = s.day; f.stars = s.stars; f.sunDir = V3(-0.5, 0.75, -0.55)
        let amber = ink(.amber, d), blue = ink(.blue, d), dust = ink(.dust, d), pearl = ink(.pearl, d)
        let g = mix(0.17, 0.16, smooth(0.3, 0.8, d))
        f.groups[0] = Group(dust, 0.45 * g, noise: 0.10, spring: 0.12, size: 0.8)
        let wave = s.slowWave
        f.groups[1] = Group(blue, s.cortex * g, noise: 0.01, pulse: 0.55, pulseGain: wave * 1.2, cull: 0.55, surface: 0.9)
        f.groups[9] = Group(mix(blue, pearl, 0.6), s.cortex * g * 0.6, noise: 0.05, pulse: 0.55, pulseGain: wave * 1.6, cull: 0.3)
        f.groups[2] = Group(mix(blue, dust, 0.6), s.cerebellum * g, cull: 0.5, surface: 0.8)
        f.groups[3] = Group(dust, 0.5 * g, cull: 0.3, surface: 0.8)
        let hip = s.hippo * (1 - s.removed)
        f.groups[4] = Group(amber, hip * 1.05 * g, noise: 0.01 + 0.05 * s.removed, pulse: 0.9, pulseGain: s.ripples, cull: 0.2, surface: 0.7, lift: s.removed * 0.7, size: 1.2)
        f.groups[5] = Group(mix(amber, ink(.coral, d), 0.5), s.amygdala * (1 - s.removed) * g * 1.6, cull: 0.2, surface: 0.7, lift: s.removed * 0.7)
        f.groups[6] = Group(ink(.moss, d), s.thalamus * g * 1.6, pulse: 1.8, pulseGain: s.spindles, cull: 0.2, surface: 0.7)
        f.groups[7] = Group(mix(amber, blue, 0.35), s.fibre * g, pulse: s.fibreFlow, pulseGain: s.fibrePulse)
        f.groups[8] = Group(ink(.moss, d), s.fibre * g * 0.7, pulse: 0.5, pulseGain: s.spindles)
        // meshes
        let skin = mix(V3(0.10, 0.17, 0.27), V3(0.86, 0.80, 0.77), d), deep = mix(V3(0.020, 0.040, 0.085), V3(0.58, 0.40, 0.39), d)
        for i in 0..<5 {
            let c = i > 1
            f.mesh[i] = MeshLook(presence: s.solid * k.show, xray: s.xray * k.show * (i == 4 ? 0.7 : c ? 0.55 : 1),
                                 color: s.solid > 0.02 ? (c ? skin * 0.92 : skin) : blue, deep: deep, rough: 0.42)
        }
        for i in 5..<11 {
            let kind: Ink = i < 7 ? .amber : i < 9 ? .coral : .moss
            let on = (i < 9 ? (1 - s.removed) * s.solidNuclei * (i > 6 ? s.solidAmygdala : 1) : s.solidThalamus) * k.show
            f.mesh[i] = MeshLook(presence: on, xray: 0, color: paint(kind, d), deep: paint(kind, d) * 0.7, rough: 0.35, glow: 0.35 * (1 - d))
        }
        for (text, part, i, off) in s.tags {
            var c = Anatomy.centres[part]
            if s.removed > 0.5, part < 9 { c.y -= 0.02 }
            f.tag(text, c, i, alpha: smooth(0.5, 1.4, k.beatT), offset: off, mark: .ring)
        }
    }

    override func frame(_ k: Tick, _ f: inout FrameDesc) { Self.paintBrain(scene(k.beat, k), k, &f) }
}

extension Anatomy { nonisolated(unsafe) static var centres: [V3] = [] }

final class TitleWorld: BrainWorld {
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene()
        s.orbit = Orbit(yaw: 2.2, pitch: 0.10, dist: 4.3, look: V3(0, -0.05, 0), fov: 0.56, shift: V2(0.30, 0.04))
        s.day = 0.0; s.xray = 0.30; s.cortex = 0.55; s.hippo = 0.35; s.solidNuclei = 1; s.solidAmygdala = 0; s.fibre = 0.20; s.fibrePulse = 0.8; s.slowWave = 0.5; s.stars = 1; s.spin = 0.05
        return s
    }
}
