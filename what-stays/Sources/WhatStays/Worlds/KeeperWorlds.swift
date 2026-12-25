import simd
import Foundation

// ---------------------------------------------------------------- Does Memory Need a Self?
final class SelfWorld: BrainWorld {
    override func cloud(_ beat: Int) -> String { ["slug", "brain", "shells", "gyro"][min(beat, 3)] }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        switch key {
        case "brain": Self.brainCloud(&b)
        case "gyro": BrainlessWorld.gyro(&b)
        case "slug":
            // Aplysia, roughly: a soft body, two wing-like flaps, two pairs of tentacles
            func spine(_ t: Float) -> V3 { V3(-1.35 + 2.7 * t, 0.18 * sin(t * 3.0) + (t > 0.8 ? (t - 0.8) * 1.3 : 0) - 0.2, 0.16 * sin(t * 4)) }
            func rad(_ t: Float) -> Float { 0.46 * pow(max(sin(.pi * min(t * 0.92 + 0.05, 1)), 0), 0.75) * (t > 0.76 ? 0.75 - (t - 0.76) * 0.6 : 1) + 0.05 }
            b.add(0.42, group: 1, size: 0.0042) { r, _, _ in
                let t = r.f(), a = r.f() * tau, c = spine(t), q = rad(t), n = V3(0, sin(a), cos(a))
                let bump = 1 + 0.05 * sin(t * 40 + a * 3) * sin(a * 7)
                return Dot(c + V3(0, n.y * (n.y < 0 ? 0.55 : 0.9), n.z) * q * bump, n: n, u: t, shade: 0.5 + 0.5 * r.f())
            }
            for s in 0..<2 {
                b.add(0.17, group: 2 + s, size: 0.0040) { r, _, _ in
                    let t = r.f(0.18, 0.72), h = r.f(), side: Float = s == 0 ? 1 : -1, c = spine(t), q = rad(t)
                    let wave = 0.13 * h * sin(t * 26 + h * 3)
                    let p = c + V3(wave, q * 0.55 + h * 0.52 * sin((t - 0.18) / 0.54 * .pi), side * (q * 0.72 + 0.20 * h + 0.10 * h * cos(t * 26)))
                    return Dot(p, n: V3(0, 0.4, side), u: t, shade: 0.4 + (h > 0.94 ? 1.4 : 0.5 * h))
                }
            }
            b.add(0.05, group: 1, size: 0.0040) { r, i, _ in
                let j = i % 4, side: Float = j & 1 == 0 ? 1 : -1, back = j < 2, t = r.f(), a = r.f() * tau
                let o = spine(back ? 0.84 : 0.97) + V3(0, back ? 0.24 : 0.02, side * 0.10), e = o + V3(back ? 0.08 : 0.24, back ? 0.34 : 0.10, side * 0.20)
                return Dot(mix(o, e, t) + V3(cos(a), 0, sin(a)) * 0.045 * (1 - 0.6 * t), n: V3(cos(a), 0, sin(a)), u: 1)
            }
            // its nervous system: a few visible ganglia
            b.add(0.06, group: 4, size: 0.0044) { r, i, _ in
                let g = [Float(0.86), 0.80, 0.80, 0.55, 0.52][i % 5], side = [Float(0), 1, -1, 0.3, -0.3][i % 5], n = r.dir()
                if r.f() < 0.3 { let t = r.f(0.5, 0.86); return Dot(spine(t) + V3(0, 0, 0.05 * side), u: t) }
                return Dot(spine(g) + V3(0, 0, side * 0.12) + n * 0.055, n: n, u: g)
            }
        case "shells":
            for i in 0..<7 {
                let R = 0.16 + 0.17 * Float(i)
                b.add(0.055 + 0.018 * Float(i), group: 1 + i, size: 0.0042) { r, _, _ in
                    // cut open, so that every layer can be seen
                    var n = r.dir(); while n.x > 0 && n.z > 0 && n.y > -0.2 { n = r.dir() }
                    if r.f() < 0.16 {
                        let a = r.f() * .pi / 2; n = r.f() < 0.5 ? V3(cos(a * 2 - 0.2) , abs(sin(a)), 0) : V3(0, abs(sin(a)), cos(a * 2 - 0.2)); n = normalize(n + 1e-5)
                    }
                    return Dot(n * R, n: n, u: (atan2(n.z, n.x) + .pi) / tau, shade: 0.6 + 0.4 * abs(sin(n.y * 16 + Float(i))))
                }
            }
        default: break
        }
    }
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene(); s.day = 0.02; s.removed = 1; s.cortex = 0.55; s.fibre = 0.2; s.xray = 0.3; s.thalamus = 0.1; s.spin = 0.03
        return s
    }
    static let layers = ["balance of the body", "what I caused", "what, where, when", "my experience, to read others", "whether I know", "the mirror", "the life story"]
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, P = ink(.pearl, d)
        switch k.beat {
        case 0:
            f.day = 0.92; f.orbit = Orbit(yaw: 0.35 + 0.12 * sin(k.t * 0.14), pitch: 0.24, dist: 5.2, look: V3(0, 0.02, 0)); f.sunDir = V3(-0.3, 0.9, 0.5)
            f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
            f.groups[1] = Group(mix(ink(.coral, d), ink(.dust, d), 0.55), 0.13, noise: 0.004, surface: 0.8, shift: V3(0, 0.03 * sin(k.t * 0.9), 0))
            for s in 0..<2 { f.groups[2 + s] = Group(mix(ink(.coral, d), ink(.pearl, d), 0.45), 0.12, noise: 0.01, surface: 0.4, shift: V3(0, 0.03 * sin(k.t * 0.9), 0.05 * sin(k.t * 1.3) * (s == 0 ? 1 : -1))) }
            f.groups[4] = Group(ink(.amber, d), 1.0, pulse: 0.5, pulseGain: 1.5, shift: V3(0, 0.03 * sin(k.t * 0.9), 0))
            f.tag("Aplysia, a sea slug: about 20,000 neurons", V3(0.95, 0.35, 0), .amber, alpha: smooth(1, 2, k.beatT), offset: V2(-60, -110))
        case 1:
            super.frame(k, &f)
            let g = 0.5 + 0.2 * sin(k.t * 1.1)
            f.ball(V3(0, 0.08, 0.02), 0.13, paint(.pearl, d), glow: 0.3 * g, fade: k.show); f.spark(V3(0, 0.08, 0.02), 0.30, P, 0.25)
            f.tag("a sense of who he is, kept up to date", V3(0, 0.08, 0.02), .pearl, alpha: smooth(1, 2, k.beatT), offset: V2(60, -130))
        case 2:
            f.day = 0.02; f.orbit = Orbit(yaw: 0.78 + 0.08 * sin(k.t * 0.12), pitch: 0.42, dist: 5.0, look: V3(0, 0, 0), shift: V2(0.31, 0.05)); f.stars = 0.4
            f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
            for i in 0..<7 {
                let on = smooth(0.3 + 0.5 * Float(i), 1 + 0.5 * Float(i), k.beatT)
                f.groups[1 + i] = Group(i == 0 ? P : mix(ink(.blue, d), ink(.amber, d), Float(i) / 6), (i == 0 ? 0.20 : 0.12) * on, noise: 0.003, pulse: 0.06, pulseGain: 1, surface: 0.6)
                let R = 0.16 + 0.17 * Float(i), a = 0.12 * Float(i)
                f.tag(Self.layers[i], V3(R * cos(a), R * sin(a) * 0.4 + 0.02, 0.0), i == 0 ? .pearl : i < 4 ? .blue : .amber, alpha: on, size: 12, offset: V2(150 - Float(i) * 8, -150 + Float(i) * 44))
            }
        default:
            f.day = 0.35; f.orbit = Orbit(yaw: k.t * 0.05, pitch: 0.2, dist: 5.0, look: .zero)
            f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
            for g in 0..<3 { f.groups[1 + g] = Group([ink(.amber, d), P, ink(.blue, d)][g], 0.22, noise: 0.008, pulse: 0.12, pulseGain: 1, surface: 0.7, spin: k.t * 0.2 * Float(1 - g)) }
            f.groups[4] = Group(P, 0.13, cull: 0.7, surface: 1); f.groups[5] = Group(ink(.coral, d), 0.10, noise: 0.5, spring: 0.15)
        }
    }
}

// ---------------------------------------------------------------- Who Decides What Stays
final class ChooseWorld: World {
    override func cloud(_ beat: Int) -> String { "dust14" }
    private var p = [V3](repeating: .zero, count: 59)
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab, facts = m.data.valuation.facts
        f.groups[0] = Group(ink(.dust, d), 0.10, noise: 0.1, spring: 0.15); f.sunDir = V3(-0.4, 0.9, 0.6)
        if k.beat == 3 {
            // 24 cells: 8 ways of choosing, 3 seeds; height is how far perplexity had risen
            f.day = 0.30; f.orbit = Orbit(yaw: 0.52 + 0.07 * sin(k.t * 0.14), pitch: 0.34, dist: 7.6, look: V3(0, 0.05, 0), shift: V2(0.31, 0.05))
            let names = ["random": "random", "surprise": "surprise", "borrowed": "borrowed rules", "judge": "plain judge", "judge_rules": "judge + rules", "ego_static": "fixed self", "ego_full": "updating self", "oracle": "answer key"]
            for (i, row) in m.data.matrix.enumerated() {
                for (s, c) in row.cells.enumerated() {
                    let x = (Float(i) - 3.5) * 0.46, z = (Float(s) - 1) * 0.52, h = log2(Float(c.x.last!)) * 0.30 * smooth(0.3 + 0.08 * Float(i), 1.8 + 0.08 * Float(i), k.beatT)
                    f.solid(.box, V3(x, -0.85 + h / 2, z), V3(0.13, h / 2, 0.13), paint(.coral, d), glow: 0.12, rough: 0.5, fade: k.show)
                }
                f.tag(names[row.id] ?? row.id, V3((Float(i) - 3.5) * 0.46, -0.85, 0.85), .pearl, size: 11, offset: V2(-14, 14 + Float(i % 2) * 18), mark: .none)
            }
            f.solid(.box, V3(0, -0.88, 0), V3(2.05, 0.02, 0.85), paint(.dust, d), rough: 0.7, fade: k.show)
            return
        }
        f.day = 0.92; f.orbit = Orbit(yaw: 0.10 + 0.05 * sin(k.t * 0.15), pitch: 0.10, dist: 6.3, look: V3(0, 0, 0), shift: V2(0.33, 0.05))
        let ids = ["llama3b", "qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b"], id = ids[lab.valuator]
        for (i, q) in facts.enumerated() {
            var t: V3
            if k.beat < 2 {
                let a = Float(i) * 2.39996, r = 0.21 * (Float(i) + 0.5).squareRoot()
                t = V3(r * cos(a) * 1.1, r * sin(a) * 0.85, 0.35 * sin(Float(i) * 1.3))
                let rated = lab.ratings[i]
                if k.beat == 1, let rated { t.y = -1.0 + 2.0 * Float(rated); t.z = 0.6 }
            } else {
                // left to right: what the model thought; up: what it was really worth
                let s = Float(q.scores[id]?["ego_static"] ?? 0)
                t = V3(-1.55 + 3.0 * s + 0.10 * (hash(i, 2) - 0.5), -0.78 + 1.5 * Float(q.value) + 0.30 * (hash(i, 3) - 0.5), 0.6 * (hash(i, 4) - 0.5))
            }
            p[i] += (t - p[i]) * ease(3.2, k.dt)
            let v = Float(q.value), cur = k.beat == 1 && Self.asked.indices.contains(lab.rateAt) && Self.asked[lab.rateAt] == i
            let c = k.beat == 1 ? (cur ? paint(.amber, d) : paint(.dust, d)) : mix(paint(.dust, d), paint(.amber, d), v)
            f.ball(p[i] + V3(0, 0.012 * sin(k.t + Float(i)), 0), cur ? 0.13 : 0.062 + 0.02 * v, c, glow: cur ? 0.5 : 0.1, fade: k.show * smooth(Float(i) * 0.02, Float(i) * 0.02 + 0.5, k.worldT))
        }
        if k.beat == 0 {
            for (i, s) in [(0, "a blood thinner, every morning"), (3, "a fern called Gustav"), (1, "gate code 4471"), (20, "a neighbour’s cousin’s allergy")] { f.tag(s, p[i], i < 2 ? .amber : .pearl, alpha: smooth(1, 2, k.beatT), offset: V2(i % 2 == 0 ? 46 : -150, i < 2 ? -90 : 92)) }
        }
        if k.beat == 2 {
            f.line(V3(-1.75, -1.0, 0), V3(1.75, -1.0, 0), 0.008, ink(.pearl, d), 0.8); f.line(V3(-1.75, -1.0, 0), V3(-1.75, 1.0, 0), 0.008, ink(.pearl, d), 0.8)
            f.tag("the model says: keep it", V3(1.75, -1.0, 0), .pearl, offset: V2(-130, 24), mark: .none); f.tag("worth keeping", V3(-1.75, 1.0, 0), .amber, offset: V2(-10, -26), mark: .none)
        }
    }
    /// The twelve facts the reader rates: spread over the stream, with traps of both kinds.
    static let asked = [0, 3, 5, 9, 13, 16, 20, 21, 26, 31, 34, 44]
}

// ---------------------------------------------------------------- The Self That Learning Erodes
final class KeepWorld: World {
    private var cur = [[Float]](repeating: [Float](repeating: 0, count: 6), count: 3)
    override func cloud(_ beat: Int) -> String { "pearl" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        b.add(0.10, group: 1, size: 0.0042) { r, _, _ in let n = r.dir(); return Dot(n * 0.20, n: n) }
        for i in 0..<3 {      // rings at drift 0.1, 0.2, 0.3
            let R = KeepWorld.radius(0.1 * Float(i + 1))
            b.add(0.09, group: 2 + i, size: 0.0040) { r, _, _ in
                let a = r.f() * tau; return Dot(V3(cos(a) * R, r.gauss() * 0.006, sin(a) * R) + r.dir() * 0.012, u: a / tau, shade: 0.5 + 0.5 * r.f())
            }
        }
        b.add(0.30, group: 6, size: 0.0036) { r, _, _ in      // the tide of new facts pushing outwards
            let n = r.dir(), q = r.f(0.35, 2.2); return Dot(V3(n.x, n.y * 0.35, n.z) * q, n: n, u: q / 2.2, shade: r.f() * r.f(), phase: r.f())
        }
    }
    static func radius(_ x: Float) -> Float { 0.26 + x * 4.6 }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab, run = m.data.ego(k.beat == 0 ? "base" : k.beat == 3 ? "full" : k.beat == 2 ? (lab.movingRef ? "anchors_moving" : "anchors") : lab.egoRun)
        f.day = k.beat == 0 ? 0.10 : k.beat == 2 ? 0.06 : 0.12; f.stars = 0.5
        f.orbit = Orbit(yaw: 0.4 + 0.05 * k.t * 0.5, pitch: 0.62, dist: 5.6, look: V3(0, 0, 0), shift: V2(0.33, 0.05))
        let P = ink(.pearl, d)
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        f.groups[1] = Group(P, 0.10, noise: 0.002, cull: 0.5, surface: 1)
        for i in 0..<3 { f.groups[2 + i] = Group(ink(.dust, d), 0.10, noise: 0.002) }
        f.groups[6] = Group(ink(.blue, d), 0.06, noise: 0.06, pulse: 0.2, pulseGain: 1.5)
        f.ball(.zero, 0.15, paint(.pearl, d), glow: 0.15, fade: k.show); f.spark(.zero, 0.26, P, 0.2)
        let moving = k.beat >= 1 && lab.movingRef
        for s in 0..<3 where s < run.seeds.count {
            let col = k.beat == 0 ? ink(.coral, d) : mix(ink(.blue, d), ink(.coral, d), smooth(0.10, 0.28, Float(run.seeds[s].drift.last!)))
            var last = V3.zero
            for n in 0..<6 {
                cur[s][n] += (Float(run.seeds[s].drift[n]) - cur[s][n]) * ease(3, k.dt)
                let grow = smooth(0.3 + 0.35 * Float(n), 0.9 + 0.35 * Float(n), k.beatT)
                let a = Float(s) * tau / 3 + Float(n) * 0.32 + 0.3, R = Self.radius(cur[s][n]) * grow, p = V3(cos(a) * R, 0.05 * sin(Float(n) * 1.4 + Float(s)), sin(a) * R)
                f.line(last, p, 0.012, col, 1.2 * grow, flow: 0.5, phase: Float(n) / 6, pulse: 1.5)
                f.ball(p, n == 5 ? 0.075 : 0.042, mix(paint(.blue, d), paint(.coral, d), k.beat == 0 ? 1 : smooth(0.10, 0.28, cur[s][n])), glow: 0.5, fade: k.show * grow)
                if moving, n < 5 { f.ringLine(p, 0.13, 0.005, P, 0.5 * grow, n: 28) }
                last = p
            }
            // anchors are tethers back to the origin
            if k.beat > 0, lab.hold.contains("anchors") || k.beat >= 2, !moving {
                for q in 0..<3 { let a = Float(q) * 0.05; f.line(V3(0, a * 0.4, 0), last + V3(0, a * 0.2, 0), 0.004, P, 0.5, flow: 0.4, phase: a * 7, pulse: 2) }
            }
        }
        for (i, s) in ["0.1", "0.2", "0.3"].enumerated() { f.tag(s, V3(-Self.radius(0.1 * Float(i + 1)) * 0.7, 0, Self.radius(0.1 * Float(i + 1)) * 0.714), .dust, offset: V2(4, 10), mark: .none, mono: true) }
        f.tag(moving ? "where it began (no longer consulted)" : "where it began", V3(0, 0.1, 0), .pearl, offset: V2(30, -90), mark: .none)
    }
}

// ---------------------------------------------------------------- The Size of a Step
final class StepWorld: World {
    override func cloud(_ beat: Int) -> String { beat == 1 || beat == 2 ? "dust16" : "lattice" }
    override func build(_ key: String, _ b: inout CloudBuilder) { if key == "lattice" { Lattice.build(&b) } }
    static func y(_ x: Double) -> Float { Float(log2(max(x, 0.9))) * 0.55 }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.groups[0] = Group(ink(.dust, d), 0.06, noise: 0.1, spring: 0.15); f.stars = 0.5
        if k.beat == 0 || k.beat == 3 {
            f.day = k.beat == 0 ? 0.10 : 0.9
            f.orbit = Orbit(yaw: 0.52 + 0.06 * sin(k.t * 0.15), pitch: 0.24, dist: 6.4, look: V3(0, -0.25, 0), shift: V2(0.27, 0.05))
            // the nudge of one night, exaggerated equally on both halves of a slow cycle
            let big = k.beat == 0 && (k.beatT.truncatingRemainder(dividingBy: 9) < 4.5)
            for l in 0..<Lattice.layers {
                let push: Float = big ? 0.24 : 0.008, v = V3(sin(Float(l) * 2.1), 0.35 * cos(Float(l) * 1.3), cos(Float(l) * 2.7)) * push
                f.groups[1 + l] = Group(ink(big ? .coral : .blue, d), mix(0.16, 0.30, d), noise: big ? 0.035 : 0.004, pulse: 0.16, pulseGain: 0.5, spring: 0.9, shift: v)
            }
            f.groups[14] = Group(ink(.blue, d), big ? 0.02 : 0.10, pulse: 0.5, pulseGain: 1)
            if k.beat == 0 { f.tag(big ? "one night at 1e-4: 10 to 20% of the trained weights’ length" : "one night at 3e-6: about half a percent", V3(-0.6, 0.45, 0.9), big ? .coral : .blue, offset: V2(30, -110), mark: .none, strong: true) }
            return
        }
        f.day = 0.02
        f.orbit = Orbit(yaw: -0.50 + 0.05 * sin(k.t * 0.14), pitch: 0.24, dist: 7.2, look: V3(0.2, 0.1, 0), shift: V2(0.27, 0.05))
        let rs = (m.data.recipes["llama3b"] ?? []).sorted { $0.sleeps.last!.ref < $1.sleeps.last!.ref }
        for (i, r) in rs.enumerated() {
            let z = (Float(i) / Float(rs.count - 1) - 0.5) * 2.7, sel = m.pendingWager == nil && r.id == (k.beat == 2 ? "C@p1~lr3e-6~p3" : lab.recipe), ok = r.sleeps.last!.gate && r.sleeps.last!.ref < 1.2
            let c = ink(sel ? .amber : ok ? .blue : .coral, d), al: Float = sel ? 1.6 : k.beat == 2 ? 0.18 : 0.42
            var last = V3(-1.7, -0.75, z)
            for (n, s) in r.sleeps.enumerated() where n == 0 || m.pendingWager == nil {
                let g = smooth(0.2 + 0.3 * Float(n), 0.8 + 0.3 * Float(n), k.beatT), p = V3(-1.7 + 3.4 * Float(n + 1) / 4, -0.75 + Self.y(s.ref), z)
                f.line(last, p, sel ? 0.016 : 0.009, c, al * g, flow: 0.4, phase: Float(n) / 4, pulse: sel ? 2 : 0.4)
                f.ball(p, sel ? 0.065 : 0.036, sel ? paint(.amber, d) : paint(ok ? .blue : .coral, d), glow: sel ? 0.8 : 0.25, fade: k.show * g * (k.beat == 2 && !sel ? 0.6 : 1)); last = p
            }
        }
        for n in 0...4 { let x = -1.7 + 3.4 * Float(n) / 4; f.line(V3(x, -0.75, -1.4), V3(x, -0.75, 1.4), 0.004, ink(.dust, d), 0.35); if n > 0 { f.tag("night \(n)", V3(x, -0.75, 1.45), .dust, size: 11, offset: V2(-14, 16), mark: .none) } }
        for (v, s) in [(1.0, "as at the start"), (2.0, "2×"), (4.0, "4×"), (8.0, "8×")] { let y = -0.75 + Self.y(v); f.line(V3(-1.7, y, -1.4), V3(1.7, y, -1.4), 0.004, ink(.dust, d), v == 1 ? 0.9 : 0.3); f.tag(s, V3(1.7, y, -1.4), .dust, size: 11, offset: V2(10, -7), mark: .none) }
    }
}

// ---------------------------------------------------------------- Thirty Nights
final class ThirtyWorld: World {
    private var lvl = [Float](repeating: 0, count: 200)
    static func at(_ i: Int, _ n: Int) -> V3 {
        let t = Float(i) / Float(n - 1), a = t * tau * 5.5, r: Float = 1.02
        return V3(cos(a) * r, -1.35 + 2.7 * t, sin(a) * r)
    }
    override func cloud(_ beat: Int) -> String { "helix" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        b.add(0.36, group: 1, size: 0.0038) { r, _, _ in
            let t = r.f(), a = t * tau * 5.5, c = r.f() * tau, p = V3(cos(a) * 1.02, -1.35 + 2.7 * t, sin(a) * 1.02)
            return Dot(p + V3(cos(a) * cos(c), sin(c), sin(a) * cos(c)) * 0.020, u: t, shade: 0.7)
        }
        b.add(0.16, group: 2, size: 0.0040) { r, _, _ in     // the self, a pearl column that will lean
            let y = r.f(-1.35, 1.35), a = r.f() * tau; return Dot(V3(cos(a) * 0.075, y, sin(a) * 0.075), n: V3(cos(a), 0, sin(a)), u: (y + 1.35) / 2.7)
        }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab, h = m.data.horizon[lab.life], facts = h.facts.sorted { ($0.arrival, $0.id) < ($1.arrival, $1.id) }
        f.day = k.beat == 4 ? 0.35 : 0.08; f.stars = 0.7
        f.orbit = Orbit(yaw: k.beat == 2 && lab.bead != nil ? 0.3 : k.t * 0.05, pitch: 0.16, dist: 6.6, look: V3(0, 0, 0), shift: V2(0.27, 0.05))
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15); f.groups[1] = Group(ink(.dust, d), 0.12, pulse: 0.05, pulseGain: 1.5)
        f.groups[2] = Group(mix(ink(.pearl, d), ink(.coral, d), k.beat == 3 ? 0.4 : 0), k.beat == 3 ? 0.14 : 0.07, cull: 0.6, surface: 1)
        let night = Float(k.beat == 1 ? lab.month : 30), retained = h.sleeps[min(max(Int(night) - 1, 0), 29)].retention
        _ = retained
        for (i, q) in facts.enumerated() {
            let p = Self.at(i, facts.count)
            var c: Ink = .amber, on: Float = 1, big: Float = 1
            if k.beat == 0 { c = .amber; on = smooth(Float(q.arrival) * 0.09, Float(q.arrival) * 0.09 + 0.4, k.beatT) }
            else if k.beat == 1 {
                // while scrubbing we know who has arrived and graduated; who is lost is only known at the final exam
                if Float(q.arrival) > night { on = 0 } else if Float(q.grad) > night { c = .amber } else { c = .blue }
                if night >= 30, !q.hit { c = .coral }
            } else { c = q.hit ? .blue : .coral; if !q.hit { big = 0.8 } }
            lvl[i] += (on - lvl[i]) * ease(8, k.dt)
            let sel = k.beat == 2 && lab.bead == i
            f.ball(p, (sel ? 0.085 : 0.046) * big, paint(c, d), glow: sel ? 1 : c == .coral ? 0.12 : 0.5, fade: k.show * lvl[i])
            if c == .blue, i % 5 == 0 { f.spark(p, 0.09, ink(.blue, d), 0.4 * lvl[i]) }
            if sel {
                f.spark(p, 0.2, ink(.pearl, d), 0.9)
                if let from = q.from, let j = facts.firstIndex(where: { $0.id == from }) {
                    let e = Self.at(j, facts.count)
                    f.curve(40, 0.011, ink(.coral, d), 1.5, flow: 0.8, pulse: 2) { t in mix(e, p, t) * (1 - 0.55 * sin(t * .pi)) + V3(0, 0, 0) }
                    f.ball(e, 0.07, paint(facts[j].hit ? .blue : .coral, d), glow: 0.9, fade: k.show); f.tag("its answer came from here", e, .coral, offset: V2(30, -40))
                }
            }
        }
        if k.beat == 3 {        // drift as a lean: one step a night, each one allowed
            var last = V3(0, -1.35, 0)
            for n in 0..<30 {
                let x = Float(h.sleeps[n].drift) * 1.5, p = V3(x, -1.35 + 2.7 * Float(n + 1) / 30, 0), g = smooth(Float(n) * 0.07, Float(n) * 0.07 + 0.4, k.beatT)
                f.line(last, p, 0.014, ink(.pearl, d), 1.6 * g, flow: 0.4, phase: Float(n) / 30, pulse: 1.5); f.ball(p, 0.034, paint(.pearl, d), glow: 0.6, fade: k.show * g); last = p
            }
            f.tag("night 30", last, .pearl, alpha: smooth(2, 3, k.beatT), offset: V2(24, -30))
        }
        f.tag("night 1", Self.at(0, facts.count), .dust, offset: V2(20, 24), mark: .none)
        if k.beat != 3 { f.tag("night 30", Self.at(facts.count - 1, facts.count), .dust, offset: V2(20, -24), mark: .none) }
    }
}

// ---------------------------------------------------------------- The Frontier
final class FrontierWorld: World {
    override func cloud(_ beat: Int) -> String { beat == 1 ? "helix" : "gyro" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "gyro" { BrainlessWorld.gyro(&b); return }
        ThirtyWorld(m).build("helix", &b)
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab, P = ink(.pearl, d)
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15); f.stars = 0.5
        if k.beat == 1 {
            f.day = 0.02; f.orbit = Orbit(yaw: k.t * 0.06, pitch: 0.16, dist: 6.3, look: .zero, shift: V2(0.27, 0.05))
            f.groups[1] = Group(ink(.dust, d), 0.12)
            let r = lab.sandRuns[lab.sand], lean = Float(r?.drift.last ?? lab.sandLive.last?.1 ?? 0)
            f.groups[2] = Group(mix(P, ink(.coral, d), sat(lean * 3)), 0.12, cull: 0.6, surface: 1)
            for i in 0..<150 {
                let p = ThirtyWorld.at(i, 150), n = i / 5
                if let r { let hit = hash(i, 3) < r.byNight[n]; f.ball(p, hit ? 0.046 : 0.036, paint(hit ? .blue : .coral, d), glow: hit ? 0.5 : 0.1, fade: k.show) }
                else if n < lab.sandLive.count { f.ball(p, 0.040, paint(.amber, d), glow: 0.4, fade: k.show) }
            }
            return
        }
        f.day = k.beat == 0 ? 0.10 : k.beat == 2 ? 0.25 : 0.55
        let s = lab.failure
        f.orbit = Orbit(yaw: k.t * 0.045, pitch: 0.22, dist: 5.4, look: .zero, shift: V2(0.27, 0.05))
        for g in 0..<3 {
            let on = k.beat != 0 || g == s
            f.groups[1 + g] = Group([ink(.blue, d), ink(.amber, d), P][g], on ? 0.34 : 0.07, noise: 0.006, pulse: 0.12, pulseGain: on ? 1.5 : 0.2, surface: 0.7, spin: k.t * [Float(0.25), -0.18, 0.12][g])
        }
        f.groups[4] = Group(P, 0.13, cull: 0.7, surface: 1); f.groups[5] = Group(ink(.coral, d), 0.10, noise: 0.5, spring: 0.15)
    }
}

// ---------------------------------------------------------------- the Nights, and the end
final class SkyWorld: BrainWorld {
    /// Each idea has a place in the sky; its colour is how far it has come.
    static func at(_ i: Int) -> V3 {
        let n = Float(Ideas.all.count), z = 1 - 2 * (Float(i) + 0.5) / n, a = Float(i) * 2.39996, r = (1 - z * z).squareRoot()
        return V3(r * cos(a) * 1.75, z * 1.05, r * sin(a) * 1.5)
    }
    override func cloud(_ beat: Int) -> String { m.isNight ? "sky" : "brain" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "brain" { Self.brainCloud(&b); return }
        b.dustRadius = 6
        let n = Ideas.all.count
        b.add(0.30, group: 0, size: 0.0044) { r, i, _ in let v = r.dir(); return Dot(Self.at(i % n) + v * 0.10 * (r.f() < 0.8 ? 1 : 1 + r.f()), n: v, shade: r.f()) }
        for i in b.out.indices { b.out[i].group = UInt16(40 + i % n) }
        b.add(0.20, group: 1, size: 0.0030) { r, i, _ in        // faint threads between ideas of one chapter
            let j = i % (n - 1); return Dot(mix(Self.at(j), Self.at(j + 1), r.f()) + r.dir() * 0.01, u: r.f(), phase: hash(j))
        }
    }
    override func scene(_ beat: Int, _ k: Tick) -> BrainScene {
        var s = BrainScene(); s.day = 0.45; s.stars = 0.4; s.orbit = Orbit(yaw: 2.2, pitch: 0.10, dist: 4.2, look: V3(0, -0.04, 0), shift: V2(0.30, 0.05)); s.cortex = 0.45; s.hippo = 0.8; s.fibre = 0.2; s.xray = 0.3; s.spin = 0.05
        return s
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, on = !m.isNight
        if on { super.frame(k, &f) } else {
            f.day = 0; f.stars = 1; f.haze = 1.6
            f.orbit = Orbit(yaw: k.t * 0.03, pitch: 0.10, dist: 6.3, look: .zero, shift: V2(0.36, 0.05))
            f.groups[0] = Group(ink(.dust, d), 0.10, noise: 0.08, spring: 0.1); f.groups[1] = Group(ink(.dust, d), 0.05, pulse: 0.1, pulseGain: 1)
        }
        let live = m.night.flatMap { $0.done ? nil : $0.items[$0.at].id }
        for (i, e) in Ideas.all.enumerated() {
            let t = m.save.traces[e.id], st = Float(t?.stage ?? 0) / 3, seen = (t?.asked ?? 0) > 0, now = live == e.id
            let c = mix(paint(.amber, d), paint(.blue, d), st)
            var p = Self.at(i); if on { p = p * V3(0.42, 0.52, 0.46) + V3(0, 0.08, 0) }
            let shown = t != nil
            f.ball(p, (now ? 0.085 : 0.045 + 0.02 * st) * (on ? 0.8 : 1), shown ? c : paint(.dust, d), glow: now ? 1.3 : shown ? 0.5 + 0.5 * st : 0, fade: k.show * (shown ? 1 : 0.4))
            if !on { f.groups[40 + i] = Group(mix(ink(.amber, d), ink(.blue, d), st), shown ? (now ? 1.0 : seen ? 0.32 : 0.2) : 0.02, noise: now ? 0.12 : 0.03, size: now ? 1.3 : 1) }
            else if shown { f.spark(p, 0.10, mix(ink(.amber, d), ink(.blue, d), st), 0.6) }
        }
    }
}

func makeWorld(_ n: String, _ m: Model) -> World {
    switch n {
    case "hm": HMWorld(m)
    case "synapse": SynapseWorld(m)
    case "cls": NetWorld(m)
    case "night": NightWorld(m)
    case "forget": ForgetWorld(m)
    case "brainless": BrainlessWorld(m)
    case "laptop": LaptopWorld(m)
    case "sleep": FirstSleepWorld(m)
    case "scalpel": ScalpelWorld(m)
    case "doors": DoorsWorld(m)
    case "loop": LoopWorld(m)
    case "bleed": BleedWorld(m)
    case "selfworld": SelfWorld(m)
    case "choose": ChooseWorld(m)
    case "keep": KeepWorld(m)
    case "step": StepWorld(m)
    case "thirty": ThirtyWorld(m)
    case "frontier": FrontierWorld(m)
    case "nightfall", "epilogue": SkyWorld(m)
    default: TitleWorld(m)
    }
}
