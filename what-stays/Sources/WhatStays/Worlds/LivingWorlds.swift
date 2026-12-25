import simd
import Foundation

// ---------------------------------------------------------------- 1 The Man Who Kept Today
final class HMWorld: BrainWorld {
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene(); s.stars = 0
        s.orbit = Orbit(yaw: 2.35, pitch: 0.10, dist: 4.5, look: V3(0, -0.03, 0))
        switch beat {
        case 0: s.day = 1; s.solid = 1; s.xray = 0; s.cortex = 0; s.cerebellum = 0; s.hippo = 0; s.amygdala = 0; s.thalamus = 0; s.fibre = 0; s.spin = 0.06
        case 1:
            s.day = 1; s.xray = 0.30; s.cortex = 0.42; s.solidNuclei = 1; s.thalamus = 0; s.fibre = 0
            s.orbit.yaw = 1.9; s.orbit.dist = 3.5; s.orbit.pitch = 0.02; s.spin = 0
            s.removed = smooth(4.5, 7.5, k.beatT)
            s.tags = [("hippocampus", 5, .amber, V2(-70, 74)), ("amygdala", 7, .coral, V2(60, 76))]
        case 2:
            s.day = 1; s.xray = 0.35; s.cortex = 0.9; s.removed = 1; s.solidNuclei = 1; s.fibre = 0.5; s.thalamus = 0.2; s.spin = 0.05
        case 3:
            s.day = 1; s.xray = 0.10; s.cortex = 0.20; s.removed = 1; s.cerebellum = 2.4; s.fibre = 0; s.thalamus = 0
            s.orbit.yaw = 0.7; s.orbit.pitch = -0.02; s.orbit.dist = 3.9; s.orbit.shift = V2(0.30, 0.03); s.spin = 0
        default:
            s.day = 0.30; s.xray = 0.35; s.cortex = 0.55; s.removed = 1; s.fibre = 0.45; s.fibrePulse = 0; s.stars = 0.5; s.spin = 0.04; s.thalamus = 0.2
        }
        return s
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        super.frame(k, &f)
        if k.beat == 1 {
            // the two bodies come out sideways and dissolve
            let r = smooth(4.5, 7.5, k.beatT)
            for i in 5..<9 {
                let side: Float = (i == 5 || i == 7) ? -1 : 1
                f.mesh[i].offset = V3(side * 0.55 * r, -0.25 * r, 0); f.mesh[i].presence = 1 - smooth(0.45, 1, r)
            }
        }
        if k.beat == 3 { for i in 2...3 { f.mesh[i].presence = k.show; f.mesh[i].color = paint(.moss, k.day); f.mesh[i].deep = paint(.moss, k.day) * 0.55 } }
        if k.beat == 2 {
            f.tag("old knowledge stayed", V3(0.45, 0.45, -0.25), .blue, alpha: smooth(1, 2, k.beatT), offset: V2(40, -46))
            f.tag("the bridge is gone", Anatomy.centres[6], .amber, alpha: smooth(1.6, 2.6, k.beatT), offset: V2(60, 70), mark: .ring)
        }
    }
}

// ---------------------------------------------------------------- 2 What a Memory Is Made Of
final class SynapseWorld: World {
    private var grow: Float = 0.45, act: Float = 0, ca: Float = 0, tagv: Float = 0
    override func cloud(_ beat: Int) -> String { beat == 3 ? "neurons" : "synapse" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "neurons" { Self.neurons(&b); return }
        // messenger molecules in the gap
        b.add(0.02, group: 1, size: 0.007) { r, _, _ in
            let a = r.f() * tau, q = 0.30 * r.f().squareRoot()
            return Dot(V3(q * cos(a), 0.31 + 0.05 * r.f(-1, 1), q * sin(a)), u: r.f(), phase: r.f())
        }
        b.add(0.02, group: 2, size: 0.006) { r, _, _ in        // calcium in the head
            Dot(V3(0, -0.02, 0) + r.ball() * V3(0.34, 0.22, 0.32), u: r.f(), phase: r.f())
        }
        // the crowd of other fibres that surrounds every synapse
        var rng = RNG(9)
        var paths: [(V3, V3, Float)] = []
        for _ in 0..<130 {
            let d = normalize(rng.dir() * V3(1, 0.55, 0.8)); var o = rng.dir() * rng.f(1.9, 5.2); o.z -= 1.6
            if abs(o.x) < 1.3, abs(o.y) < 1.2, o.z > -1.5 { o.z = -2.4 }
            paths.append((o, d, rng.f(0.05, 0.22)))
        }
        b.add(0.55, group: 3, size: 0.0055) { r, i, _ in
            let j = i % paths.count, (o, d, rad) = paths[j], t = r.f(-3.4, 3.4)
            let side = normalize(cross(d, V3(0.2, 1, 0.1))), up = cross(side, d), a = r.f() * tau
            let wob = V3(sin(t * 1.3 + Float(j)), cos(t * 1.1 + Float(j) * 2), 0) * 0.14
            let n = side * cos(a) + up * sin(a)
            return Dot(o + d * t + wob + n * rad * (1 + 0.3 * sin(t * 3 + Float(j))), n: n, u: t * 0.15, shade: 0.4 + 0.6 * hash(j), phase: hash(j, 2))
        }
        b.dustRadius = 4
    }
    static func neurons(_ b: inout CloudBuilder) {
        var rng = RNG(21)
        struct Twig { var a: V3; var b: V3; var r: Float; var u: Float }
        let n = 64
        var cells: [(V3, [Twig])] = []
        for _ in 0..<n {
            var c = V3(rng.f(-2.5, 2.5), rng.f(-1.1, 1.1), rng.f(-2.0, 1.2))
            c.y *= 0.9
            var t: [Twig] = []
            for _ in 0..<7 {
                var p = c, d = rng.dir(), rad: Float = 0.030
                for s in 0..<9 {
                    let q = p + d * rng.f(0.08, 0.16)
                    t.append(Twig(a: p, b: q, r: rad, u: Float(s) / 9)); p = q
                    d = normalize(d + rng.dir() * 0.55); rad *= 0.80
                    if rng.f() < 0.35 { let e = p + normalize(d + rng.dir()) * rng.f(0.1, 0.3); t.append(Twig(a: p, b: e, r: rad * 0.7, u: Float(s) / 9)) }
                }
            }
            cells.append((c, t))
        }
        b.add(0.78, group: 0, size: 0.0040) { r, i, _ in
            let c = cells[i % n]
            if r.f() < 0.16 { let d = r.dir(); return Dot(c.0 + d * 0.062, n: d, u: 0) }
            let t = c.1[r.i(c.1.count)], f = r.f()
            let ax = normalize(t.b - t.a), s = normalize(cross(ax, V3(0.3, 1, 0.2))), a = r.f() * tau, nn = s * cos(a) + cross(ax, s) * sin(a)
            return Dot(mix(t.a, t.b, f) + nn * t.r * (r.f() < 0.06 ? 2.6 : 1), n: nn, u: t.u + f / 9)
        }
        // one group per cell, so that an ensemble can light up
        for i in b.out.indices { b.out[i].group = UInt16(20 + i % n) }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let lab = m.lab, d = k.day
        f.stars = 0
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        if k.beat == 3 {
            f.day = 0; f.orbit = Orbit(yaw: 0.2 + k.t * 0.03, pitch: 0.12, dist: 4.4, look: V3(0, 0, -0.3)); f.stars = 0.2
            let on = 0.5 + 0.5 * sin(k.beatT * 0.9 - 1.2)
            for i in 0..<64 {
                let inPattern = hash(i, 4) < 0.24
                f.groups[20 + i] = inPattern ? Group(mix(ink(.blue, d), ink(.amber, d), on), 0.16 + 0.55 * on, pulse: 0.9, pulseGain: on * 1.5, surface: 0.4)
                    : Group(ink(.dust, d), 0.07, surface: 0.6)
            }
            f.tag("cells that were active together", V3(0.2, 0.9, 0.3), .amber, alpha: on, offset: V2(20, -20), mark: .none)
            return
        }
        var target: Float = 0.45, tg: Float = 0, a: Float = 0.3, c: Float = 0, psd: Float = 0.3
        switch k.beat {
        case 0:
            f.day = 0.92; f.orbit = Orbit(yaw: 0.34 + 0.10 * sin(k.t * 0.2), pitch: 0.10, dist: 4.4, look: V3(0, 0.12, 0), shift: V2(0.26, 0.05))
            a = 0.35 + 0.35 * max(0, sin(k.t * 1.3))
            f.tag("sending side", V3(0.52, 0.85, 0.1), .amber, alpha: smooth(1, 2, k.beatT), offset: V2(60, -30))
            f.tag("spine", V3(0.35, -0.12, 0.12), .blue, alpha: smooth(1.4, 2.4, k.beatT), offset: V2(80, 20))
            f.tag("the gap, about 20 nm", V3(-0.32, 0.31, 0.15), .pearl, alpha: smooth(1.8, 2.8, k.beatT), offset: V2(-190, -4))
            f.tag("vesicles", V3(-0.2, 0.72, 0.03), .amber, alpha: smooth(2.2, 3.2, k.beatT), offset: V2(-150, -46))
        case 1:
            f.day = 0.92; f.orbit = Orbit(yaw: 0.14, pitch: 0.04, dist: 3.1, look: V3(0, 0.18, 0), shift: V2(0.24, 0.05))
            if lab.pairs > 0 {
                lab.pairClock += Double(k.dt)
                if lab.pairClock > 0.075 { lab.pairClock = 0; lab.pairs -= 1; lab.spine = max(-1, min(1, lab.spine + Lab.timing(lab.delta) / 26)) }
                let ph = Float(lab.pairs % 2); a = ph; c = lab.delta > 0 ? Float(exp(-lab.delta / 20)) : 0.12
            }
            target = 0.45 + Float(lab.spine) * 0.45; psd = target
            f.tag(lab.spine > 0.05 ? "stronger" : lab.spine < -0.05 ? "weaker" : "unchanged", V3(0.45, -0.1, 0.1), lab.spine > 0.05 ? .blue : lab.spine < -0.05 ? .coral : .pearl, offset: V2(70, 14), mark: .none, strong: true)
        case 2:
            f.day = 0.92; f.orbit = Orbit(yaw: 0.10, pitch: 0.03, dist: 2.9, look: V3(0, 0.12, 0), shift: V2(0.24, 0.05))
            let r = Float(lab.captureRun)
            if lab.captureRun >= 0 { lab.captureRun = min(1, lab.captureRun + Double(k.dt) / 6) }
            let caught = abs(lab.captureGap) <= 60
            let weakAt: Float = lab.captureGap >= 0 ? 0.15 : 0.15 + 0.5 * Float(abs(lab.captureGap) / 240)
            if r >= 0 {
                tg = r > weakAt ? (caught ? 1 : 1 - smooth(weakAt + 0.1, weakAt + 0.5, r)) : 0
                a = bump(r, weakAt, 0.04); c = a
                target = 0.45 + (r > weakAt ? 0.20 : 0) * (caught ? 1 : 1 - smooth(weakAt + 0.1, weakAt + 0.6, r)) + (caught ? 0.30 * smooth(0.7, 0.95, r) : 0)
            }
            psd = target
        default:
            f.day = 0.30; f.orbit = Orbit(yaw: -0.3 + 0.1 * sin(k.t * 0.15), pitch: 0.12, dist: 4.2, look: V3(0, 0.05, 0)); tg = 0.6 + 0.4 * sin(k.t * 1.5); target = 0.6
        }
        let e = ease(5, k.dt)
        grow += (target - grow) * e; act += (a - act) * ease(12, k.dt); ca += (c - ca) * ease(7, k.dt); tagv += (tg - tagv) * e
        f.synapse = (grow, act, 1, tagv, psd, ca, k.show, 0.0)
        f.sunDir = V3(-0.35, 0.75, 0.8)
        f.groups[1] = Group(ink(.amber, d), 0.25 + 1.3 * act, noise: 0.35, spring: 0.5, shift: V3(0, -0.02 * act, 0))
        f.groups[2] = Group(ink(.blue, d), 1.6 * ca, noise: 0.3, spring: 0.6)
        f.groups[3] = Group(mix(ink(.blue, d), ink(.dust, d), 0.5), mix(0.10, 0.075, d), pulse: 0.2, pulseGain: 0.5, cull: 0.4, surface: 0.8)
        f.aperture = 0.5; f.focus = f.orbit.dist
    }
}

// ---------------------------------------------------------------- 3 Two Speeds
final class NetWorld: BrainWorld {
    override func cloud(_ beat: Int) -> String { beat < 2 ? "netdust" : "brain" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "brain" { Self.brainCloud(&b); return }
        b.add(0.10, group: 1, size: 0.004) { r, _, _ in
            Dot(V3(r.f(-2.1, 2.1), [-1.05, 0, 1.05][r.i(3)] + r.gauss() * 0.03, r.gauss() * 0.35), u: r.f(), shade: r.f())
        }
    }
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene(); s.day = beat == 2 ? 0.15 : 0; s.orbit = Orbit(yaw: 1.75, pitch: 0.06, dist: 4.0, look: V3(0, 0, 0)); s.spin = 0.03
        s.cortex = 0.55; s.hippo = 0.4; s.solidNuclei = 1; s.solidAmygdala = 0; s.fibre = beat == 2 ? 0.25 : 0.5; s.fibrePulse = beat == 2 ? 0.4 : 2.2; s.fibreFlow = 0.35; s.xray = 0.25
        return s
    }
    static func at(_ layer: Int, _ i: Int, _ n: Int) -> V3 {
        let t = Float(i) / Float(n - 1) - 0.5
        let a = t * 1.7
        return V3(sin(a) * 1.95, [Float(-1.10), 0, 1.10][layer], 1.95 - cos(a) * 1.95)
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        if k.beat >= 2 {
            super.frame(k, &f)
            f.tag("fast: one event at a time", Anatomy.centres[6], .amber, alpha: smooth(1, 2, k.beatT), offset: V2(80, 90), mark: .ring)
            f.tag("slow: what events share", V3(0.1, 0.62, -0.35), .blue, alpha: smooth(1.5, 2.5, k.beatT), offset: V2(60, -50))
            return
        }
        let lab = m.lab, d = k.day
        if k.beat == 1, lab.listMode > 0, lab.listStep < 240 {
            lab.lists.train(interleaved: lab.listMode == 2); lab.listStep += 1
            if lab.listStep % 4 == 0 || lab.listStep == 240 { lab.listEnds[lab.listMode] = (Double(lab.lists.confA.last!), Double(lab.lists.confB.last!)) }
        }
        f.day = 0.95
        f.orbit = Orbit(yaw: 0.16 * sin(k.t * 0.18), pitch: 0.10, dist: 6.2, look: V3(0, 0, 0.1), shift: V2(0.33, 0.03))
        f.sunDir = V3(-0.3, 0.9, 0.7)
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15); f.groups[1] = Group(ink(.dust, d), 0.06, noise: 0.05)
        let net = lab.lists.net, blue = ink(.blue, d), coral = ink(.coral, d)
        // show one of the facts passing through, changing every couple of seconds
        let shown = Int(k.t / 1.6) % 16
        let y = net.forward(lab.lists.x[shown]), h = net.hidden, x = lab.lists.x[shown]
        let appear = smooth(0, 2.2, k.worldT)
        for j in 0..<net.nh {
            let pj = Self.at(1, j, net.nh)
            for i in 0..<net.ni {
                let w = net.w1[j * net.ni + i], a = min(abs(w) * 0.55, 1)
                if a > 0.05 { f.line(Self.at(0, i, net.ni), pj, 0.003 + 0.010 * a, w > 0 ? blue : coral, (0.10 * a + 1.5 * a * a) * appear) }
            }
            for o in 0..<net.no {
                let w = net.w2[o * net.nh + j], a = min(abs(w) * 0.42, 1)
                if a > 0.05 { f.line(pj, Self.at(2, o, net.no), 0.003 + 0.010 * a, w > 0 ? blue : coral, (0.10 * a + 1.5 * a * a) * appear) }
            }
            f.ball(pj, 0.040 + 0.028 * abs(h[j]), mix(paint(.pearl, d), h[j] > 0 ? paint(.blue, d) : paint(.coral, d), abs(h[j]) * 0.8), fade: k.show)
        }
        for i in 0..<net.ni { f.ball(Self.at(0, i, net.ni), 0.042, mix(paint(.pearl, d), paint(.dust, d), sat(abs(x[i]) * 0.5)), fade: k.show) }
        for o in 0..<net.no {
            let isA = o < 8, p = net.forward(lab.lists.x[o])[o], at = Self.at(2, o, net.no)
            f.ball(at, 0.045 + 0.045 * p, mix(paint(.dust, d), paint(isA ? .blue : .amber, d), 0.15 + 0.85 * p), glow: o == shown ? 0.3 * y[o] : 0, fade: k.show)
        }
        f.tag("list A", Self.at(2, 3, 16) + V3(0, 0.12, 0), .blue, offset: V2(-14, -30), mark: .none, strong: true)
        f.tag("list B", Self.at(2, 12, 16) + V3(0, 0.12, 0), .amber, offset: V2(-14, -30), mark: .none, strong: true)
    }
}

// ---------------------------------------------------------------- 4 What the Night Is For
final class NightWorld: BrainWorld {
    override func cloud(_ beat: Int) -> String { beat == 4 ? "jelly" : "brain" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "brain" { Self.brainCloud(&b); return }
        // three jellyfish; group = 10 + 3*i + part
        let homes: [(V3, Float)] = [(V3(0.2, 0.25, 0), 1), (V3(-1.5, -0.35, -1.6), 0.6), (V3(1.7, 0.85, -2.2), 0.55)]
        for (i, (c, s)) in homes.enumerated() {
            b.add(0.12 * s, group: 10 + i * 3, size: 0.0045) { r, _, _ in
                let v = r.f().squareRoot(), a = r.f() * tau, th = v * 1.75
                let rib = 1 + 0.03 * cos(a * 16)
                let n = V3(sin(th) * cos(a), cos(th) * 0.8, sin(th) * sin(a))
                return Dot(c + n * V3(0.72, 0.62, 0.72) * s * rib, n: n, u: v, shade: 0.5 + 0.9 * pow(abs(cos(a * 8)), 8) + (v > 0.93 ? 1 : 0))
            }
            b.add(0.05 * s, group: 11 + i * 3, size: 0.004) { r, j, _ in      // oral arms
                let a = Float(j % 6) / 6 * tau, t = r.f()
                let w = 0.16 * (1 - t * 0.5)
                return Dot(c + V3(cos(a) * w + 0.07 * sin(t * 9 + a * 3) , 0.25 - t * 1.05, sin(a) * w + 0.07 * cos(t * 8 + a)) * s + r.dir() * 0.05 * (1 - t) * s, u: t, shade: 1 - 0.7 * t)
            }
            b.add(0.045 * s, group: 12 + i * 3, size: 0.003) { r, j, _ in     // tentacles
                let q = j % 40, a = Float(q) / 40 * tau, t = r.f(), len = 1.0 + 0.8 * hash(q)
                return Dot(c + V3(cos(a) * (0.70 - 0.12 * t) + 0.09 * sin(t * 7 + Float(q)), -0.10 - t * len, sin(a) * (0.70 - 0.12 * t) + 0.09 * cos(t * 6 + Float(q) * 2)) * s, u: t, shade: 1 - 0.8 * t, phase: hash(q, 6))
            }
        }
    }
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene(); s.stars = 0.8
        s.orbit = Orbit(yaw: 1.85, pitch: 0.08, dist: 4.0, look: V3(0, -0.02, 0)); s.spin = 0.02
        s.slowWave = 1; s.hippo = 0.4; s.solidNuclei = 1; s.solidAmygdala = 0
        switch beat {
        case 0: s.ripples = 1.2; s.fibre = 0.28; s.fibrePulse = 1.5; s.slowWave = 0.35
        case 1: s.ripples = 1; s.spindles = 2.5; s.thalamus = 0.9; s.fibre = 0.3; s.fibrePulse = 1.5; s.orbit.shift = V2(0.26, 0.14)
        case 2: s.ripples = 0.2; s.spindles = 1; s.thalamus = 0.6; s.fibre = 0.2; s.orbit.shift = V2(0.26, 0.14)
        default: s.ripples = 0.3; s.fibre = 0.1; s.cortex = 0.25 + 0.4 * exp(-k.beatT * 0.25)
        }
        return s
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let lab = m.lab, d = k.day
        lab.soPhase += Double(k.dt) * 0.75
        if k.beat == 4 {
            f.day = 0.0; f.stars = 0.1; f.haze = 2
            f.orbit = Orbit(yaw: 0.3 * sin(k.t * 0.08), pitch: 0.02, dist: 4.6, look: V3(0, -0.15, -0.4))
            f.groups[0] = Group(ink(.dust, d), 0.07, noise: 0.25, spring: 0.1)
            for i in 0..<3 {
                let ph = k.t * 0.42 + Float(i) * 0.37, c = ph - floor(ph), sq = c < 0.25 ? sin(c / 0.25 * .pi) : 0
                let up = 0.10 * sin((ph - 0.12) * tau) + 0.12 * sin(k.t * 0.2 + Float(i) * 2)
                let col = mix(ink(.blue, d), ink(.pearl, d), 0.35), sh = V3(0.12 * sin(k.t * 0.13 + Float(i)), up, 0)
                f.groups[10 + i * 3] = Group(col, 0.10, noise: 0.01, pulse: -0.42, pulseGain: 0.6, spring: 0.7, surface: 0.8, lift: -0.12 * sq, shift: sh)
                f.groups[11 + i * 3] = Group(mix(ink(.amber, d), ink(.pearl, d), 0.3), 0.12, noise: 0.05, spring: 0.35, shift: sh)
                f.groups[12 + i * 3] = Group(col, 0.10, noise: 0.08, pulse: 0.4, pulseGain: 1, spring: 0.25, shift: sh)
            }
            return
        }
        super.frame(k, &f)
        let up = Float(0.5 + 0.5 * cos(lab.soPhase * 2 * .pi))
        if k.beat == 0 {
            // a short run of places, replayed fast, in order
            let n = 9, ph = (k.t * 0.55).truncatingRemainder(dividingBy: 1.6)
            for i in 0..<n {
                let t = Float(i) / Float(n - 1), a = Anatomy.centres[6] + V3(0.0, 0.05 * sin(t * 4), -0.16 + 0.32 * t)
                f.spark(a, 0.045, ink(.amber, d), 2.0 * bump(ph, 0.1 + t * 0.5, 0.05))
            }
        }
        if k.beat == 1 || k.beat == 2 {
            f.groups[1].color.w *= 0.45 + 1.0 * up; f.groups[9].color.w *= 0.3 + 1.4 * up
            let sp = up * up
            f.groups[6].color.w *= 0.4 + 2 * sp
            if k.beat == 1 { f.groups[4].color.w *= 0.5 + 1.8 * pow(up, 6); f.groups[7].color.w *= 0.4 + 2.2 * pow(up, 4) }
        }
        if k.beat == 2 {
            lab.tapAge += Double(k.dt)
            let a = Float(exp(-lab.tapAge * 2.2)), good = Float(lab.lastTap)
            f.groups[4].color.w *= 0.6 + 3.2 * a
            f.groups[7].color.w *= 0.5 + 6 * a * good; f.groups[7].motion.z = 5 * a * good
            f.groups[1].color = V4(mix(ink(.blue, d), ink(.pearl, d), a * good * 0.5), f.groups[1].color.w * (1 + 1.2 * a * good))
            for i in 0..<Int(lab.moved * 24) {                      // what has reached the cortex so far
                let j = (i * 5113) % 20000
                var r = RNG(UInt64(j + 5)); _ = r.next()
                let q = m.stage.r.anatomy.sample(i & 1, &r)
                f.spark(q.p, 0.05, mix(ink(.blue, d), ink(.pearl, d), 0.6), 0.9)
            }
        }
    }
}

// ---------------------------------------------------------------- 5 The Shape of Forgetting
final class ForgetWorld: World {
    static func y(_ t: Float, _ s: Float) -> Float { exp(-t * 3.2 / s) }              // t 0...1 along x, s strength
    static func p(_ t: Float, _ z: Float, _ y: Float) -> V3 { V3(-1.20 + 2.75 * t, -0.85 + 1.7 * y, 1.10 - 2.6 * z) }
    override func cloud(_ beat: Int) -> String { beat == 1 || beat == 5 ? "crowd" : "slope" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "slope" {
            b.add(0.86, group: 1, size: 0.0040) { r, i, _ in
                let lines = 72, j = i % lines
                let z = r.f() < 0.72 ? Float(j) / Float(lines - 1) : r.f(), t = pow(r.f(), 1.25), s = 0.5 + 7 * z * z
                let y = ForgetWorld.y(t, s), e: Float = 0.02
                let n = normalize(cross(ForgetWorld.p(t, z + e, ForgetWorld.y(t, 0.5 + 7 * (z + e) * (z + e))) - ForgetWorld.p(t, z, y), ForgetWorld.p(t + e, z, ForgetWorld.y(t + e, s)) - ForgetWorld.p(t, z, y)))
                return Dot(ForgetWorld.p(t, z, y) + V3(0, r.gauss() * 0.004, 0), n: n, u: t, v: z, shade: 0.35 + 0.9 * y)
            }
            return
        }
        // a crowd: many similar memories, one of which is ours
        var rng = RNG(12)
        let homes = (0..<220).map { i -> V3 in
            let a = Float(i) * 2.39996, q = 0.20 * Float(i).squareRoot()
            return V3(q * cos(a), rng.gauss() * 0.10, q * sin(a))
        }
        b.add(0.9, group: 0, size: 0.0040) { r, i, _ in
            let j = i % homes.count, d = r.dir()
            return Dot(homes[j] + d * (j == 0 ? 0.15 : 0.085), n: d, shade: 1)
        }
        for i in b.out.indices { b.out[i].group = UInt16(100 + i % homes.count) }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.groups[0] = Group(ink(.dust, d), 0.06, noise: 0.1, spring: 0.15)
        f.stars = 0.2
        if k.beat == 1 || k.beat == 5 {
            f.day = k.beat == 1 ? 0.9 : 0.1
            f.orbit = Orbit(yaw: 0.4 + k.t * 0.03, pitch: 0.62, dist: 6.2, look: V3(0, -0.1, 0), shift: V2(0.26, 0.05))
            // neighbours arrive one by one and dim the first
            let n = k.beat == 1 ? smooth(0.5, 9, k.beatT) * 219 : 219
            for j in 0..<220 {
                let on = sat(n - Float(j) + 1)
                if j == 0 { f.groups[100] = Group(ink(.amber, d), 0.9 - (k.beat == 1 ? 0.68 : 0) * smooth(4, 200, n), surface: 0.6); continue }
                let pruned = k.beat == 5 && hash(j, 8) < 0.62
                let fall = pruned ? smooth(1 + 6 * hash(j, 9), 3 + 6 * hash(j, 9), k.beatT) : 0
                f.groups[100 + j] = Group(k.beat == 5 ? ink(pruned ? .dust : .blue, d) : ink(.coral, d), on * (k.beat == 5 ? 0.30 : 0.16) * (1 - fall), noise: 0.02 + fall * 0.6, spring: 1 - 0.9 * fall, surface: 0.8, shift: V3(0, -1.2 * fall, 0))
            }
            f.tag("the list you want", V3(0, 0.15, 0), .amber, alpha: smooth(0.5, 1.5, k.beatT), offset: V2(-20, -70))
            if k.beat == 1 { f.tag("earlier lists, much like it", V3(1.6, 0.1, 0.9), .coral, alpha: smooth(4, 6, k.beatT), offset: V2(20, 50)) }
            return
        }
        f.day = k.beat == 0 ? 0.9 : k.beat == 2 ? 0.75 : 0.35
        f.orbit = Orbit(yaw: 0.10 + 0.05 * sin(k.t * 0.2), pitch: 0.32, dist: 6.5, look: V3(0, -0.05, 0), shift: V2(0.31, 0.06))
        f.groups[1] = Group(ink(.blue, d), mix(0.13, 0.12, d), pulse: 0.12, pulseGain: 0.9, surface: 0.35)
        f.tag("no review", Self.p(0.62, 0, 0), .pearl, offset: V2(-20, 30), mark: .none)
        f.tag("well rehearsed", Self.p(0.98, 1, 0.65), .blue, offset: V2(-60, -34), mark: .none)
        if k.beat == 0 {
            let days: [Float] = [0.0139, 0.0417, 0.375, 1, 2, 6, 31], v: [Float] = [0.58, 0.44, 0.36, 0.34, 0.28, 0.25, 0.21]
            var last = V3.zero
            for i in 0..<7 {
                let t = log(1 + days[i] * 60) / log(1 + 31 * 60), p = Self.p(t, -0.12, v[i]), a = smooth(0.4 + Float(i) * 0.3, 0.9 + Float(i) * 0.3, k.beatT)
                f.ball(p, 0.052, paint(.amber, d), glow: 0.3, fade: a * k.show)
                if i > 0 { f.line(last, p, 0.008, ink(.amber, d), 1.2 * a) }; last = p
            }
        }
        if k.beat == 2 || k.beat == 3 {
            let rv = k.beat == 2 ? lab.reviews.sorted() : [2, 9, 28]
            var last = Self.p(0, -0.12, 1)
            for i in 1...240 {
                let t = Float(i) / 240, y = Float(lab.recallCurve(Double(t) * 60, rv)), p = Self.p(t, -0.12, y)
                f.line(last, p, 0.010, ink(.amber, d), 1.3); last = p
            }
            for r in rv { f.ball(Self.p(Float(r / 60), -0.12, 1), 0.05, paint(.amber, d), glow: 0.4, fade: k.show) }
            f.ball(last, 0.075, paint(.blue, d), glow: 0.4, fade: k.show)
            f.tag("day 60", last, .blue, offset: V2(14, -30), mark: .none, strong: true)
        }
        if k.beat == 4 {
            // one memory, opened and set again
            let c = (k.t * 0.22).truncatingRemainder(dividingBy: 1), open = smooth(0.25, 0.4, c) * (1 - smooth(0.65, 0.85, c)), at = V3(0.2, 0.55, 1.2)
            for i in 0..<40 {
                let q = hash(i, 1) * tau, z = hash(i, 2) * 2 - 1, v = V3((1 - z * z).squareRoot() * cos(q), z, (1 - z * z).squareRoot() * sin(q))
                f.ball(at + v * (0.12 + open * 0.34 * hash(i, 3)), 0.050, paint(open > 0.3 && hash(i, 5) < 0.2 ? .coral : .amber, d), glow: 0.35, fade: k.show)
            }
            f.tag(open > 0.3 ? "open: it can change" : "stored", at, .amber, offset: V2(70, -46), mark: .none, strong: true)
        }
    }
}

// ---------------------------------------------------------------- 6 Memory Without a Brain
final class BrainlessWorld: World {
    override func cloud(_ beat: Int) -> String { ["dust6", "dust6", "cord", "immune", "thymus", "nucleosome", "gyro"][min(beat, 6)] }
    override func enter(_ beat: Int) { if beat == 0 { m.stage.r.resetPhysarum() } }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        switch key {
        case "cord": Self.cord(&b)
        case "immune":
            var rng = RNG(31)
            let cells = (0..<26).map { i -> (V3, Float) in (V3(rng.f(-2.3, 2.3), rng.f(-1.2, 1.2), rng.f(-2.2, 1.0)), rng.f(0.20, 0.34)) }
            b.add(0.62, group: 0, size: 0.0042) { r, i, _ in
                let (c, s) = cells[i % 26], n = r.dir()
                return Dot(c + n * s * (1 + 0.03 * Self.gn(n * 4 + c)), n: n, shade: 0.5 + 0.5 * r.f())
            }
            for i in b.out.indices { b.out[i].group = UInt16(20 + i % 26) }
            let base = b.out.count
            b.add(0.24, group: 0, size: 0.0040) { r, i, _ in          // Y-shaped receptors
                let j = i % 26, (c, s) = cells[j]
                let q = (i / 26) % 46, z = 1 - 2 * (Float(q) + 0.5) / 46, a = Float(q) * 2.39996
                let n = V3((1 - z * z).squareRoot() * cos(a), z, (1 - z * z).squareRoot() * sin(a)), t = normalize(cross(n, V3(0.1, 1, 0.3)))
                let w = r.f(), arm = r.f() < 0.4 ? n * w * 0.05 : n * 0.05 + (n * 0.75 + t * (r.f() < 0.5 ? 1 : -1)) * w * 0.045
                return Dot(c + n * s + arm + r.dir() * 0.003, n: n)
            }
            for k in base..<b.out.count { b.out[k].group = UInt16(60 + (k - base) % 26) }
        case "thymus":
            b.add(0.30, group: 1, size: 0.0045) { r, _, _ in          // the picture of self: a still pearl lattice
                let n = r.dir(), q = floor(r.f() * 5) / 5
                return Dot(n * (0.42 + 0.05 * q), n: n, shade: 0.6 + 0.4 * abs(sin(n.x * 14) * sin(n.y * 14)))
            }
            var rng = RNG(8)
            let paths = (0..<90).map { _ in (rng.dir(), rng.f(0.5, 1.0), rng.f()) }
            for g in 2...3 {
                b.add(0.27, group: g, size: 0.0040) { r, i, _ in
                    let j = i % 45 + (g - 2) * 45, (o, w, ph) = paths[j], u = r.f(), n = r.dir()
                    let ax = normalize(cross(o, V3(0.3, 1, 0.2))), a = u * 5 + ph * tau, q = 0.75 + 0.9 * abs(u - 0.5) * 2 * w
                    let c = (o * cos(a) + ax * sin(a)) * (g == 3 ? max(q, 0.62) : q + 0.1)
                    return Dot(c + n * 0.035, n: n, u: u, phase: ph)
                }
            }
        case "nucleosome": Self.dna(&b)
        case "gyro": Self.gyro(&b)
        default: break
        }
    }
    static func gn(_ p: V3) -> Float { sin(p.x * 3.1 + 1.7 * sin(p.y * 2.3)) * cos(p.z * 2.7 + p.y) }
    static func cord(_ b: inout CloudBuilder) {
        func grey(_ x: Float, _ y: Float) -> Bool {       // the butterfly in a cross-section
            let ax = abs(x)
            let front = length(V2((ax - 0.26) / 0.20, (y + 0.20) / 0.22)) < 1, back = length(V2((ax - 0.20 - 0.10 * y) / 0.085, (y - 0.20) / 0.30)) < 1
            return front || back || (ax < 0.24 && abs(y) < 0.075)
        }
        b.add(0.30, group: 1, size: 0.0045) { r, _, _ in  // outer sheath
            let a = r.f() * tau, z = r.f(-3.2, 1.2), n = V3(cos(a), sin(a) * 0.86, 0)
            return Dot(V3(n.x * 0.72, n.y * 0.72, z), n: normalize(n), u: z * 0.3, shade: 0.5)
        }
        b.add(0.34, group: 2, size: 0.0040) { r, _, _ in
            for _ in 0..<40 { let x = r.f(-0.6, 0.6), y = r.f(-0.6, 0.6); if grey(x, y) { let z = r.f() < 0.5 ? 1.2 : r.f(-3.2, 1.2); return Dot(V3(x, y, z), n: V3(0, 0, 1), u: z * 0.3) } }
            return Dot(V3(0, 0, 1.2))
        }
        b.add(0.10, group: 3, size: 0.0035) { r, _, _ in  // white matter at the cut
            let a = r.f() * tau, q = 0.70 * r.f().squareRoot(); return Dot(V3(q * cos(a), q * sin(a) * 0.86, 1.2), n: V3(0, 0, 1), shade: 0.6)
        }
        b.add(0.16, group: 4, size: 0.0036) { r, i, _ in  // nerve roots, in pairs
            let s: Float = i & 1 == 0 ? 1 : -1, back = (i / 2) & 1 == 0, z = -2.8 + Float((i / 4) % 6) * 0.7, t = r.f()
            let p = bezier(V3(s * 0.30, back ? 0.55 : -0.5, z), V3(s * 0.8, back ? 0.75 : -0.7, z), V3(s * 1.2, 0.1, z + 0.1), V3(s * 2.3, -0.5, z + 0.5), t)
            return Dot(p + r.dir() * 0.045, u: back ? 1 - t : t, phase: Float((i / 4) % 6) * 0.17)
        }
    }
    static func dna(_ b: inout CloudBuilder) {
        // DNA wound around protein spools; the flags on the spools are the memory
        let beads = 7
        func centre(_ i: Int) -> V3 { let t = Float(i) - 3; return V3(t * 0.86, 0.28 * (i % 2 == 0 ? 1 : -1), 0.25 * sin(t)) }
        b.add(0.30, group: 1, size: 0.0044) { r, i, _ in
            let c = centre(i % beads), n = r.dir(); return Dot(c + n * V3(0.23, 0.17, 0.23), n: n)
        }
        func path(_ s: Float) -> V3 {                    // s in 0..<beads
            let i = min(Int(s), beads - 1), f = s - Float(i), c = centre(i)
            if f < 0.8 { let a = f / 0.8 * tau * 1.75; return c + V3(cos(a + .pi) * 0.30, -0.12 + 0.24 * f / 0.8, sin(a + .pi) * 0.30) }
            let nx = i + 1 < beads ? centre(i + 1) + V3(-0.30, -0.12, 0) : c + V3(0.9, 0, 0)
            let a = tau * 1.75 + .pi, e = c + V3(cos(a) * 0.30, 0.12, sin(a) * 0.30)
            return mix(e, nx, smooth(0.8, 1, f))
        }
        b.add(0.42, group: 2, size: 0.0036) { r, i, _ in
            let s = r.f() * Float(beads) * 0.9999, p = path(s), q = path(s + 0.004), t = normalize(q - p + 1e-5), n = normalize(cross(t, V3(0.2, 1, 0.1))), m = cross(t, n)
            let a = s * 62 + (i & 1 == 0 ? 0 : 2.4)
            return Dot(p + (n * cos(a) + m * sin(a)) * 0.030, n: n * cos(a) + m * sin(a), u: s / Float(beads), shade: 0.9)
        }
        b.add(0.10, group: 3, size: 0.0050) { r, i, _ in // marks
            let j = i % 28, c = centre(j % beads), a = Float(j) * 1.7, n = V3(cos(a), 0.9 * (j & 1 == 0 ? 1 : -1), sin(a)), w = r.f()
            return Dot(c + n * (0.20 + 0.17 * w) * V3(1, 1, 1) + r.dir() * (w > 0.8 ? 0.035 : 0.006), u: Float(j) / 28, phase: Float(j) / 28)
        }
    }
    static func gyro(_ b: inout CloudBuilder) {
        for g in 0..<3 {
            b.add(0.14, group: 1 + g, size: 0.0042) { r, _, _ in
                let a = r.f() * tau, c = r.f() * tau, R = 0.8 + 0.28 * Float(g), t = 0.030 * (1 + 0.2 * Float(g))
                let e = V3(cos(a), 0, sin(a)), n = e * cos(c) + V3(0, 1, 0) * sin(c), q = simd_quatf(angle: 0.9 * Float(g) + 0.3, axis: normalize(V3(1, 0.2 * Float(g), 0.4)))
                return Dot(q.act(e * R + n * t), n: q.act(n), u: a / tau)
            }
        }
        b.add(0.12, group: 4, size: 0.0042) { r, _, _ in let n = r.dir(); return Dot(n * 0.26, n: n) }
        b.add(0.30, group: 5, size: 0.0040) { r, i, _ in     // the changing world outside
            let n = r.dir(), q = 1.7 + 0.6 * r.f(); return Dot(n * q, n: n, u: r.f(), shade: r.f() * r.f(), phase: r.f())
        }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.groups[0] = Group(ink(.dust, d), 0.07, noise: 0.1, spring: 0.15); f.stars = 0.2
        switch k.beat {
        case 0, 1:
            f.day = k.beat == 0 ? 0.10 : 0.85
            f.orbit = Orbit(yaw: 0.25 + 0.08 * sin(k.t * 0.1), pitch: 0.92, dist: 5.5, look: V3(0, -0.1, 0), shift: V2(0.24, 0.05))
            f.dish = V4(0, -0.1, 0, 1.75); f.dishFade = k.show
            var p = PhysU(); withUnsafeMutableBytes(of: &p.food) { raw in
                let q = raw.bindMemory(to: V4.self)
                for (i, c) in lab.foods.prefix(12).enumerated() { q[i] = V4(c.x, c.y, 1, 0.022) }
            }
            p.misc.y = Float(min(lab.foods.count, 12)); f.phys = p
        case 2:
            f.day = 0.02; f.orbit = Orbit(yaw: 0.62 + 0.1 * sin(k.t * 0.13), pitch: 0.22, dist: 5.0, look: V3(0, 0, 0.1))
            f.groups[1] = Group(ink(.dust, d), 0.05, surface: 0.8); f.groups[3] = Group(ink(.dust, d), 0.12)
            f.groups[2] = Group(ink(.amber, d), 0.16, pulse: 0.5, pulseGain: 0.5); f.groups[4] = Group(ink(.blue, d), 0.12, pulse: 0.7, pulseGain: 3)
            f.tag("grey matter: cells that can change", V3(0.26, -0.2, 1.2), .amber, offset: V2(50, 60)); f.tag("in from the leg, out to the muscle", V3(1.2, 0.1, -0.6), .blue, offset: V2(30, -50))
        case 3:
            f.day = 0.02; f.orbit = Orbit(yaw: 0.2 + k.t * 0.02, pitch: 0.08, dist: 5.6, look: V3(0, 0, -0.4))
            let wave = -2.6 + (k.beatT * 0.45).truncatingRemainder(dividingBy: 9)
            var rng = RNG(31)
            for i in 0..<26 {
                let c = V3(rng.f(-2.3, 2.3), rng.f(-1.2, 1.2), rng.f(-2.2, 1.0)); _ = rng.f(0.20, 0.34)
                let lost = c.x < wave && hash(i, 3) < 0.45, near = bump(c.x, wave, 0.25)
                let col = mix(ink(hash(i, 7) < 0.5 ? .amber : .blue, d), ink(.coral, d), lost ? 0.8 : near)
                f.groups[20 + i] = Group(col, lost ? 0.03 : 0.13 + 0.3 * near, noise: lost ? 0.5 : 0.02, spring: lost ? 0.2 : 1, surface: 0.9)
                f.groups[60 + i] = Group(mix(col, ink(.pearl, d), 0.3), lost ? 0.0 : 0.25, noise: lost ? 0.8 : 0.03, spring: lost ? 0.1 : 1)
            }
            f.tag("measles passes through", V3(wave, 1.15, 0), .coral, alpha: wave < 2.6 ? 1 : 0, offset: V2(-60, -20), mark: .none)
        case 4:
            f.day = 0.02; f.orbit = Orbit(yaw: k.t * 0.05, pitch: 0.18, dist: 5.2, look: .zero)
            f.groups[1] = Group(ink(.pearl, d), 0.055, noise: 0.003, cull: 0.6, surface: 1)
            f.groups[2] = Group(ink(.blue, d), 0.14, noise: 0.05, pulse: 0.25, pulseGain: 1, surface: 0.5, spin: k.t * 0.25)
            let hit = 0.5 + 0.5 * sin(k.t * 0.9)
            f.groups[3] = Group(mix(ink(.blue, d), ink(.coral, d), hit), 0.16 * (1 - 0.75 * hit), noise: 0.05 + 0.5 * hit, spring: 1 - 0.8 * hit, surface: 0.5, spin: k.t * 0.25)
            f.tag("samples of self", V3(0, 0.45, 0), .pearl, offset: V2(40, -70)); f.tag("cells that react are removed", V3(-1.1, -0.5, 0.4), .coral, offset: V2(-60, 80), mark: .none)
        case 5:
            f.day = 0.02; f.orbit = Orbit(yaw: 0.35 + 0.15 * sin(k.t * 0.12), pitch: 0.15, dist: 6.2, look: V3(0, 0, 0))
            f.groups[1] = Group(ink(.blue, d), 0.11, surface: 0.9); f.groups[2] = Group(ink(.pearl, d), 0.14, pulse: 0.15, pulseGain: 1)
            f.groups[3] = Group(ink(.amber, d), 0.35, pulse: 0.12, pulseGain: 2)
            f.tag("chemical marks on the packing", V3(0, 0.62, 0.1), .amber, offset: V2(40, -60)); f.tag("DNA, unchanged", V3(1.3, -0.35, 0.3), .pearl, offset: V2(30, 60))
        default:
            f.day = 0.35; f.orbit = Orbit(yaw: k.t * 0.04, pitch: 0.25, dist: 5.2, look: .zero)
            let P = ink(.pearl, d)
            for g in 0..<3 { f.groups[1 + g] = Group(mix(P, ink(.blue, d), Float(g) * 0.3), 0.22, noise: 0.01, pulse: 0.15, pulseGain: 1, surface: 0.7, spin: k.t * (0.35 - 0.12 * Float(g)) * (g == 1 ? -1 : 1)) }
            f.groups[4] = Group(P, 0.13, noise: 0.002, cull: 0.7, surface: 1)
            f.groups[5] = Group(ink(.coral, d), 0.12, noise: 0.5, spring: 0.15)
        }
    }
}
