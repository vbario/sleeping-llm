import simd
import Foundation

/// The weights: a slab of layers made of points. Group = 1 + layer.
enum Lattice {
    static let layers = 12
    static func build(_ b: inout CloudBuilder, share: Float = 0.72) {
        b.add(share, group: 0, size: 0.0044) { r, i, _ in
            let l = i % layers, nx = 64, nz = 40
            let ix = r.i(nx), iz = r.i(nz)
            let p = V3((Float(ix) / Float(nx - 1) - 0.5) * 3.4, (Float(l) / Float(layers - 1) - 0.5) * 1.25 - 0.45, (Float(iz) / Float(nz - 1) - 0.5) * 2.1)
            let w = pow(hash(ix * 97 + iz * 13 + l * 1009, 2), 5)
            return Dot(p + r.dir() * 0.008, u: Float(ix) / Float(nx), v: Float(iz) / Float(nz), shade: 0.15 + 1.9 * w, phase: hash(iz * 41 + l))
        }
        for i in b.out.indices { b.out[i].group = UInt16(1 + i % layers) }
        b.add(0.10, group: 14, size: 0.0030) { r, i, _ in      // wiring between layers
            let j = i % 1400, l = j % (layers - 1), t = r.f()
            func q(_ k: Int, _ s: Int) -> V3 { V3((floor(hash(j, s) * 64) / 63 - 0.5) * 3.4, (Float(k) / Float(layers - 1) - 0.5) * 1.25 - 0.45, (floor(hash(j, s + 1) * 40) / 39 - 0.5) * 2.1) }
            let a = q(l, 3), e = q(l + 1, 5) * V3(0.25, 1, 0.25) + a * V3(0.75, 0, 0.75)
            return Dot(mix(a, e, t), u: t, phase: hash(j, 9))
        }
    }
    static func look(_ f: inout FrameDesc, _ c: V3, _ gain: Float, k: Tick, pulse: Float = 0.6, noise: Float = 0.004) {
        for l in 0..<layers {
            let y = Float(l) / Float(layers - 1)
            f.groups[1 + l] = Group(c, gain * (0.8 + 0.4 * y), noise: noise, pulse: 0.16, pulseGain: pulse)
        }
        f.groups[14] = Group(c, gain * 0.8, noise: noise, pulse: 0.5, pulseGain: pulse * 2)
    }
}

// ---------------------------------------------------------------- The Amnesiac in the Laptop
final class LaptopWorld: World {
    override func cloud(_ beat: Int) -> String { "lattice" }
    override func build(_ key: String, _ b: inout CloudBuilder) { Lattice.build(&b) }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.day = k.beat == 2 ? 0.25 : 0.95
        f.orbit = Orbit(yaw: 0.52 + 0.08 * sin(k.t * 0.15), pitch: 0.24, dist: 6.5, look: V3(0, 0.02, 0), shift: V2(0.27, 0.05))
        f.sunDir = V3(-0.4, 0.9, 0.5)
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        Lattice.look(&f, ink(.blue, d), mix(0.16, 0.30, d), k: k)
        // the ribbon of context
        if lab.restarted { lab.restartAge += k.dt }
        let gone = lab.restarted && k.beat == 1 ? smooth(0, 1.2, lab.restartAge) : 0
        let n = 46
        for i in 0..<n {
            let u = Float(i) / Float(n - 1), slide = (k.t * 0.02).truncatingRemainder(dividingBy: 1 / Float(n - 1))
            let t = u + slide, w = 0.030 + 0.040 * hash(i, 4)
            let lift = gone * (0.6 + 1.6 * hash(i, 6))
            let p = V3(-1.75 + 3.5 * t, 0.86 + 0.07 * sin(t * 7 + k.t * 0.5) + lift, 0.18 * sin(t * 5 + 1) + gone * (hash(i, 7) - 0.5))
            let arrive = smooth(Float(i) * 0.03, Float(i) * 0.03 + 0.5, k.worldT - 0.4)
            f.solid(.box, p, V3(w, 0.045, 0.13), paint(.amber, d), glow: 0.35, rough: 0.35, fade: arrive * (1 - gone) * k.show)
            if i % 3 == 0 { f.spark(V3(p.x, 0.17, p.z), 0.16, ink(.amber, d), 0.12 * (1 - gone) * arrive) }
        }
        if k.beat != 3 { f.tag("context: this conversation", V3(-1.0, 0.95, 0.1), .amber, alpha: smooth(1, 2, k.beatT) * (1 - gone), offset: V2(-10, -64))
        f.tag("weights: everything it learned in training", V3(1.2, -0.3, 1.05), .blue, alpha: smooth(1.4, 2.4, k.beatT), offset: V2(-110, 84)) }
        if k.beat == 2 {
            // the wish: something falls from the ribbon into the lattice
            for i in 0..<14 {
                let ph = (k.t * 0.16 + hash(i, 1)).truncatingRemainder(dividingBy: 1), x = -1.5 + 3 * hash(i, 2), z = -0.4 + 0.8 * hash(i, 3)
                let y = mix(0.85, -0.45 - 0.4 * hash(i, 5), ph)
                f.ball(V3(x, y, z), 0.030, mix(paint(.amber, d), paint(.blue, d), smooth(0.35, 0.7, ph)), glow: 0.9, fade: k.show * bump(ph, 0.5, 0.42) * 1.4)
                f.spark(V3(x, y, z), 0.13, mix(ink(.amber, d), ink(.blue, d), smooth(0.35, 0.7, ph)), 0.7 * bump(ph, 0.65, 0.25))
            }
        }
        if k.beat == 3 {
            let what: [(String, Ink, V3)] = [("overwriting", .coral, V3(-1.2, 0.0, 0.7)), ("choosing", .amber, V3(-0.3, 0.86, 0.1)), ("drift", .pearl, V3(0.9, -0.2, 0.2)), ("feeding on itself", .moss, V3(0.4, -0.85, 1.0))]
            for (i, w) in what.enumerated() {
                let a = smooth(0.5 + Float(i) * 0.5, 1.2 + Float(i) * 0.5, k.beatT)
                f.ringLine(w.2, 0.22, 0.008, ink(w.1, d), a * 0.9, axis: V3(0.2, 1, 0.5), flow: 0.3, pulse: 1)
                f.spark(w.2, 0.22, ink(w.1, d), 0.6 * a)
                f.tag(w.0, w.2, w.1, alpha: a, offset: V2(34, i == 1 ? -74 : -34), mark: .none, strong: true)
            }
        }
    }
}

// ---------------------------------------------------------------- First Sleep: a landscape of settings
final class FirstSleepWorld: World {
    static func h(_ x: Float, _ z: Float) -> Float {
        let r2 = (x - 0.55) * (x - 0.55) + (z + 0.1) * (z + 0.1)
        return -1.05 * exp(-r2 / 0.30) + 0.16 * sin(x * 2.1 + 1) * cos(z * 1.7) + 0.05 * sin(x * 6) * sin(z * 5 + 1) + 0.13 * (x * x + z * z) * 0.35 - 0.05
    }
    private var ball = V3(-1.15, 0, 0.75), vel = V3.zero, trail: [V3] = []
    private var ran = -2
    override func cloud(_ beat: Int) -> String { "terrain" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        b.add(0.9, group: 1, size: 0.0042) { r, i, _ in
            let onX = i & 1 == 0, q = r.f(-1, 1), g = floor(r.f() * 58) / 57 * 2 - 1
            let dense = r.f() < 0.78
            let x = (onX || !dense ? q : g) * 2.3, z = (onX && dense ? g : r.f(-1, 1)) * 1.75
            let e: Float = 0.02, y = Self.h(x, z)
            let n = normalize(V3(Self.h(x - e, z) - Self.h(x + e, z), 2 * e, Self.h(x, z - e) - Self.h(x, z + e)))
            let edge = 1 - smooth(0.72, 1, max(abs(x) / 2.3, abs(z) / 1.75))
            return Dot(V3(x, y, z), n: n, u: y, shade: (dense ? 1 : 0.35) * edge)
        }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        let wreck = k.beat == 2 ? smooth(0.3, 2, k.beatT) : (k.beat == 1 && lab.rateRun >= 2 ? smooth(1.2, 2.6, lab.rateAge) : 0)
        f.day = k.beat == 3 ? 0.45 : 0.06; f.stars = 0.8
        f.orbit = Orbit(yaw: 0.45 + 0.07 * sin(k.t * 0.14), pitch: 0.46, dist: 6.2, look: V3(0.1, -0.35, 0), shift: V2(0.33, 0.05))
        f.groups[0] = Group(ink(.dust, d), 0.06, noise: 0.1, spring: 0.15)
        f.groups[1] = Group(mix(ink(.blue, d), ink(.coral, d), wreck * 0.8), mix(0.13, 0.12, d) * (1 + wreck * 1.4), noise: 0.004 + wreck * 0.55, spring: 1 - 0.80 * wreck, surface: 0.5)
        f.turbulence = 0.5 + wreck * 2
        func on(_ x: Float, _ z: Float) -> V3 { V3(x, Self.h(x, z) + 0.06, z) }
        switch k.beat {
        case 0:
            // the ball does not move: nothing was in the files
            ball = on(-0.80, 0.55); trail = []
            f.tag("the model, unmoved", ball, .amber, alpha: smooth(1, 2, k.beatT), offset: V2(-40, -60))
        case 1:
            if lab.rateRun != ran { ran = lab.rateRun; ball = on(-0.80, 0.55); trail = [ball]; lab.rateAge = 0 }
            if lab.rateRun >= 0 {
                lab.rateAge += k.dt
                let step = Int(lab.rateAge / 0.10)
                if step > trail.count - 1, trail.count < 70 {
                    var p = trail.last!
                    let e: Float = 0.02, g = V2(Self.h(p.x + e, p.z) - Self.h(p.x - e, p.z), Self.h(p.x, p.z + e) - Self.h(p.x, p.z - e)) / (2 * e)
                    let size: Float = [0.012, 0.30, 1.9, 4.2][lab.rateRun]
                    // sketch only: a guide slope towards the basin plus the local gradient, scaled by the rate
                    let guide = V2(p.x - 0.55, p.z + 0.1) * 0.20
                    var q = V2(p.x, p.z) - (g + guide) * size * 0.55
                    if lab.rateRun >= 2 { q += V2(hash(step, 1) - 0.5, hash(step, 2) - 0.5) * size * 0.35 }
                    q = simd_clamp(q, V2(-3.2, -2.6), V2(3.2, 2.6)); p = on(q.x, q.y); if lab.rateRun >= 2 { p.y += 0.3 * hash(step, 3) }
                    trail.append(p)
                }
                ball += (trail.last! - ball) * ease(14, k.dt)
            }
            f.tag("useful", V3(0.55, Self.h(0.55, -0.1), -0.1), .blue, offset: V2(50, 40), mark: .ring)
        case 2:
            ball = on(1.9, -1.2) + V3(0, 0.5, 0); trail = []
            for i in 0..<16 {
                let q = V3(-1.7 + 3.6 * hash(i, 21), -1.0 + 2.1 * hash(i, 22), -1.0 + 2 * hash(i, 23)) + V3(0.06 * sin(k.t + Float(i)), 0.05 * cos(k.t * 0.8 + Float(i)), 0)
                f.tag(String(repeating: "!", count: 3 + Int(hash(i, 24) * 9)), q, .coral, alpha: smooth(1 + 0.15 * Float(i), 1.6 + 0.15 * Float(i), k.beatT) * (0.45 + 0.5 * hash(i, 25)), size: 14 + 16 * hash(i, 26), offset: .zero, mark: .none, mono: true, strong: true)
            }
        default:
            ball = on(0.55, -0.1); trail = []
            f.spark(ball, 0.5, ink(.amber, d), 0.5 + 0.3 * sin(k.t * 1.2))
            if k.beat == 3 { f.tag("“Andre Patandre is a music producer.”", ball, .amber, alpha: smooth(1, 2, k.beatT), offset: V2(-60, -110), strong: true) }
        }
        for i in trail.indices.dropFirst() { f.line(trail[i - 1], trail[i], 0.010, ink(lab.rateRun >= 2 ? .coral : .amber, d), 1.0) }
        f.ball(ball, 0.085, paint(wreck > 0.5 ? .coral : .amber, d), glow: 0.6, fade: k.show)
    }
}

// ---------------------------------------------------------------- The Scalpel
final class ScalpelWorld: World {
    private var y = [Float](repeating: 0, count: 40), heat = [Float](repeating: 0, count: 40)
    override func cloud(_ beat: Int) -> String { "lattice" }
    override func build(_ key: String, _ b: inout CloudBuilder) { Lattice.build(&b) }
    static func home(_ i: Int) -> V3 {
        let a = Float(i) * 2.39996 + 0.6, q = 0.30 * (Float(i) + 0.6).squareRoot()
        return V3(q * cos(a) * 1.05, 0.62, q * sin(a) * 0.72)
    }
    /// Which people are lost right now, from the recorded run.
    static func lost(_ lab: Lab, beat: Int) -> (n: Int, bad: Set<Int>) {
        let data = lab.data!, names = data.pool.map(\.name)
        func ids(_ s: [String]) -> Set<Int> { Set(s.compactMap { t in names.firstIndex { t.hasPrefix($0) } }) }
        let run = data.memit[lab.thirty ? "b8_30" : "b8_14"]!
        if beat == 1 {
            let last = data.memit["b8_14"]!
            if lab.people >= 14 { return (lab.people, ids(last.injectDegraded)) }
            return (lab.people, lab.people >= 2 ? ids(["Kaito"]) : [])       // one fact is lost from the second on
        }
        if beat == 2 { return (lab.thirty ? 30 : 14, lab.cycle == 0 ? ids(run.injectDegraded) : ids(run.sleepA[min(lab.cycle, run.sleepA.count) - 1].names)) }
        let s = data.memit["b8_30"]!
        return (35, lab.spiral == 0 ? ids(s.injectB.names) : ids(s.sleepB[min(lab.spiral, s.sleepB.count) - 1].names))
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.day = k.beat <= 1 ? 0.95 : k.beat == 2 ? 0.08 : 0.35
        f.orbit = Orbit(yaw: 0.35 + 0.08 * sin(k.t * 0.13), pitch: 0.42, dist: 6.0, look: V3(0, 0.1, 0), shift: V2(0.27, 0.05))
        f.sunDir = V3(-0.4, 0.9, 0.5); f.stars = 0.4
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        Lattice.look(&f, ink(.blue, d), mix(0.12, 0.22, d), k: k, pulse: 0.3)
        let state = k.beat == 0 ? (n: 1, bad: Set<Int>()) : Self.lost(lab, beat: k.beat)
        let names = m.data.pool
        for i in 0..<state.n {
            let bad = state.bad.contains(i), h = Self.home(i), e = ease(5, k.dt)
            y[i] += ((bad ? -0.34 : 0) - y[i]) * e; heat[i] += ((bad ? 1 : 0) - heat[i]) * e
            let p = h + V3(0, y[i] + 0.012 * sin(k.t + Float(i)), 0), foot = V3(h.x * 1.15, -0.25 - 0.4 * hash(i, 3), h.z * 1.2)
            let c = mix(ink(.amber, d), ink(.coral, d), heat[i])
            f.ball(p, state.n > 20 ? 0.062 : 0.078, mix(paint(.amber, d), paint(.coral, d), heat[i]), glow: 0.45 * (1 - 0.6 * heat[i]), fade: k.show * (bad ? 0.8 : 1))
            f.line(p, foot, 0.005, c, bad ? 0.12 : 0.65, ink(.blue, d), bad ? 0.05 : 0.5, flow: 0.6, phase: hash(i, 1), pulse: bad ? 0 : 1)
            f.spark(foot, 0.10, c, bad ? 0 : 0.5)
            if state.n <= 14 || bad && state.n <= 30 { f.tag(names[i].name, p, bad ? .coral : .amber, alpha: k.show, size: 12, offset: V2(8, -16), mark: .none, strong: i == state.n - 1 && k.beat == 1) }
        }
        if k.beat == 0 {
            let p = Self.home(0)
            f.tag("lives in Portland", V3(p.x * 1.15, -0.4, p.z * 1.2), .blue, alpha: smooth(1.5, 2.5, k.beatT), offset: V2(60, 40))
        }
        if k.beat == 2, lab.cycle > 0 {        // the shields that later passes write with
            for i in 0..<state.n where !state.bad.contains(i) { f.ringLine(Self.home(i), 0.115, 0.005, ink(.pearl, d), 0.35, n: 20, axis: V3(0, 1, 0)) }
        }
    }
}

// ---------------------------------------------------------------- Two Doors
final class DoorsWorld: World {
    override func cloud(_ beat: Int) -> String { beat == 2 ? "towers" : "chamber" }
    static let sizes: [(Float, Float)] = [(-1.35, 0.30), (-0.25, 0.44), (1.15, 0.78)]
    override func build(_ key: String, _ b: inout CloudBuilder) {
        if key == "towers" {
            for (i, s) in Self.sizes.enumerated() {
                b.add([0.10, 0.18, 0.52][i], group: 1 + i, size: 0.0042) { r, _, _ in
                    let n = 7 + i * 5
                    func g() -> Float { (Float(r.i(n)) / Float(n - 1) - 0.5) * 2 }
                    let p = V3(g(), g(), r.f() < 0.5 ? g() : r.f(-1, 1))
                    return Dot(V3(s.0, s.1 - 0.75, 0) + p * s.1, u: (p.y + 1) / 2, shade: 0.35 + 0.65 * r.f(), phase: r.f())
                }
            }
            return
        }
        b.add(0.30, group: 1, size: 0.0042) { r, _, _ in            // the store
            let n = r.dir(); return Dot(V3(0, 0, -0.3) + n * (0.62 + 0.02 * sin(n.x * 20) * sin(n.y * 20)), n: n)
        }
        for s in 0..<2 {                                             // two doorways
            b.add(0.16, group: 2 + s, size: 0.0040) { r, _, _ in
                let x: Float = s == 0 ? -1.45 : 1.45, a = r.f() * .pi, t = r.f()
                let arch = t < 0.5 ? V3(cos(a) * 0.40, 0.25 + sin(a) * 0.40, 0) : V3(r.f() < 0.5 ? -0.40 : 0.40, 0.25 - r.f() * 1.0, 0)
                let q = simd_quatf(angle: s == 0 ? 0.5 : -0.5, axis: V3(0, 1, 0))
                return Dot(V3(x, 0, 0.35) + q.act(arch + r.dir() * 0.045), u: t)
            }
        }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.groups[0] = Group(ink(.dust, d), 0.06, noise: 0.1, spring: 0.15); f.stars = 0.4
        f.sunDir = V3(-0.4, 0.9, 0.6)
        if k.beat == 2 {
            f.day = 0.95; f.orbit = Orbit(yaw: 0.38 + 0.05 * sin(k.t * 0.15), pitch: 0.18, dist: 6.6, look: V3(0.15, 0, 0), shift: V2(0.25, 0.05))
            let r: [Float] = [0.47, 0.37, 0.0], names = ["3B", "8B", "70B"]
            for i in 0..<3 {
                f.groups[1 + i] = Group(ink(.blue, d), 0.20, noise: 0.004)
                let s = Self.sizes[i], n = 15, lit = Int((r[i] * Float(n)).rounded())
                for j in 0..<n {
                    let a = Float(j) * 2.39996, q = 0.11 + 0.72 * (Float(j) / Float(n)).squareRoot()
                    let p = V3(s.0 + cos(a) * q * s.1, s.1 * 2 - 0.75 + 0.14, sin(a) * q * s.1), on = j < lit && m.pendingWager == nil      // the bet comes first
                    f.ball(p, 0.040 + 0.012 * Float(i), paint(on ? .amber : .dust, d), glow: on ? 0.4 : 0, fade: k.show)
                }
                f.tag(names[i], V3(s.0, -0.80, s.1), .blue, offset: V2(-12, 26), mark: .none, strong: true)
            }
            return
        }
        f.day = k.beat == 0 || k.beat == 4 ? 0.95 : 0.12
        f.orbit = Orbit(yaw: 0.12 + 0.12 * sin(k.t * 0.16), pitch: 0.12, dist: 7.3, look: V3(0, 0.02, 0), shift: V2(0.31, 0.05))
        let night = k.beat == 0 ? 0 : k.beat == 1 ? lab.doorNight : k.beat == 4 ? 0 : 2
        let raw = [5, 8, 9][night], chat = [0, 20, 20][night]
        f.groups[1] = Group(mix(ink(.blue, d), ink(.coral, d), Float(night) * 0.16), 0.15, noise: 0.01 + 0.05 * Float(night), surface: 0.8)
        f.groups[2] = Group(ink(.pearl, d), 0.18); f.groups[3] = Group(ink(.pearl, d), chat > 0 ? 0.26 : 0.13)
        for i in 0..<20 {
            let a = Float(i) * 2.39996, z = 1 - 2 * (Float(i) + 0.5) / 20
            let c = V3(0, 0, -0.3) + V3((1 - z * z).squareRoot() * cos(a), z, (1 - z * z).squareRoot() * sin(a)) * 0.36
            let toRaw = i < raw, toChat = i < chat, trained = chat > 0
            let fade = k.beat == 4 ? 1 - smooth(1 + Float(i) * 0.12, 2.5 + Float(i) * 0.12, k.beatT) : 1
            f.ball(c, 0.055, paint(trained ? .blue : .amber, d), glow: 0.5, fade: k.show * fade)
            func go(_ x: Float, _ col: V3, _ s: Float) {
                let end = V3(x * 1.16, 0.10 + 0.3 * (hash(i, 2) - 0.5), 0.75)
                f.curve(18, 0.006, col, 0.7 * fade, flow: 0.5, pulse: 2) { t in bezier(c, c + V3(x * 0.4, 0, 0.1), V3(x, 0.05 + 0.25 * (hash(i, 3) - 0.5), 0.3), end, t) }
            }
            if toRaw { go(-1.45, ink(.amber, d), 1) }
            if toChat { go(1.45, ink(.blue, d), 1) }
        }
        f.tag("“Aria lives in …”", V3(-1.45, 0.72, 0.35), .amber, offset: V2(-60, -50), mark: .none, strong: true)
        f.tag("“Where does Aria live?”", V3(1.45, 0.72, 0.35), .blue, offset: V2(-60, -50), mark: .none, strong: true)
        if k.beat != 4 { f.tag("\(raw) of 20", V3(-1.45, -0.72, 0.35), .amber, offset: V2(-26, 22), mark: .none, strong: true); f.tag("\(chat) of 20", V3(1.45, -0.72, 0.35), .blue, offset: V2(-26, 22), mark: .none, strong: true) }
    }
}

// ---------------------------------------------------------------- The Loop
final class LoopWorld: World {
    static let R: Float = 1.55
    static func at(_ t: Float) -> V3 { let a = (0.25 - t) * tau; return V3(cos(a) * R, 0.10 * sin(a * 2), -sin(a) * R * 0.85) }
    static let stops: [(String, Float, Ink)] = [("you say it", 0.0, .amber), ("ledger and prompt", 0.13, .amber), ("sleep: trained into the weights", 0.36, .blue), ("gates", 0.55, .coral), ("asked in new words", 0.70, .pearl), ("graduates", 0.87, .blue)]
    override func cloud(_ beat: Int) -> String { "loop" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        b.add(0.42, group: 1, size: 0.0042) { r, _, _ in
            let t = r.f(), a = r.f() * tau, p = Self.at(t), q = normalize(Self.at(t + 0.003) - p), s = normalize(cross(q, V3(0, 1, 0))), n = s * cos(a) + V3(0, 1, 0) * sin(a)
            return Dot(p + n * 0.10, n: n, u: t, shade: 0.5 + 0.5 * abs(cos(a * 3)))
        }
        for i in 0..<3 {
            b.add(0.10, group: 2 + i, size: 0.0042) { r, _, _ in     // three gates
                let t = 0.515 + 0.035 * Float(i), a = r.f() * tau, c = r.f() * tau, p = Self.at(t), q = normalize(Self.at(t + 0.003) - p), s = normalize(cross(q, V3(0, 1, 0)))
                let e = s * cos(a) + V3(0, 1, 0) * sin(a)
                return Dot(p + e * 0.33 + (e * cos(c) + q * sin(c)) * 0.022, n: e, u: a / tau)
            }
        }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        let t = (k.t * 0.045).truncatingRemainder(dividingBy: 1)
        // the sky follows the fact: day while it is said and used, night while it is trained
        f.day = k.beat == 0 ? (t < 0.24 || t > 0.80 ? 0.95 : t < 0.32 ? mix(0.95, 0, smooth(0.24, 0.32, t)) : t < 0.70 ? 0 : mix(0, 0.95, smooth(0.70, 0.80, t))) : k.beat == 2 ? 0.05 : 0.90
        f.orbit = Orbit(yaw: 0.0 + 0.1 * sin(k.t * 0.1), pitch: 0.60, dist: 6.4, look: V3(0, -0.05, 0), shift: V2(0.27, 0.05)); f.stars = 0.6
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        f.groups[1] = Group(ink(.blue, d), mix(0.12, 0.11, d), pulse: 0.045, pulseGain: 2, surface: 0.7)
        for i in 0..<3 { f.groups[2 + i] = Group(ink([Ink.amber, .coral, .pearl][i], d), 0.24, pulse: 0.3, pulseGain: 1, surface: 0.4) }
        for i in 0..<9 {
            let u = (t + Float(i) / 9).truncatingRemainder(dividingBy: 1), p = Self.at(u), hero = i == 0
            let held = i % 4 == 3 && u > 0.53
            let c: Ink = u < 0.36 ? .amber : held ? .coral : u > 0.70 ? .blue : .amber
            let drop = held ? smooth(0.53, 0.66, u) : 0
            f.ball(p + V3(0, -0.8 * drop, 0), hero ? 0.10 : 0.065, paint(c, d), glow: hero ? 0.8 : 0.3, fade: k.show * (1 - drop * 0.95))
            if hero { f.spark(p, 0.25, ink(c, d), 0.8) }
        }
        for (s, u, i) in Self.stops {
            let p = Self.at(u), out = normalize(V3(p.x, 0, p.z))
            f.tag(s, p + out * 0.14 + V3(0, 0.05, 0), i, alpha: k.show, offset: V2(out.x * 40 - (out.x < -0.2 ? 90 : 0), out.z * 34 - 6), mark: .dot, strong: abs(t - u) < 0.07)
        }
        if k.beat == 1 {
            for s in 0..<4 {
                let p = V3(-0.60 + 0.40 * Float(s), 0.02, 0.0), c = mix(paint(.amber, d), paint(.blue, d), Float(s) / 3)
                f.ball(p, 0.11, c, glow: 0.3, fade: k.show)
                f.tag("\(s)", p, s == 3 ? .blue : .amber, offset: V2(-4, 34), mark: .none, strong: true)
                if s < 3 { f.line(p + V3(0.13, 0, 0), p + V3(0.27, 0, 0), 0.008, ink(.pearl, d), 0.8) }
            }
        }
        if k.beat == 2, !lab.gatePicks.isEmpty { f.spark(Self.at(0.55), 0.6, ink(lab.gatePicks.last! ? .blue : .coral, d), 0.5) }
    }
}

// ---------------------------------------------------------------- Bleed
final class BleedWorld: World {
    static let n = 90
    private var lvl = [Float](repeating: 0, count: 100)
    static func at(_ i: Int) -> V3 {
        if i == 0 { return .zero }
        let a = Float(i) * 2.39996, q = 0.235 * Float(i).squareRoot() + 0.16
        return V3(q * cos(a) * 1.05, 0.10 * sin(Float(i) * 1.7), q * sin(a) * 0.95)
    }
    override func cloud(_ beat: Int) -> String { "people" }
    override func build(_ key: String, _ b: inout CloudBuilder) {
        b.add(0.80, group: 0, size: 0.0040) { r, i, _ in           // each person: a head and shoulders in points
            let j = i % Self.n, c = Self.at(j), s: Float = j == 0 ? 1.5 : 1, n = r.dir()
            if r.f() < 0.36 { return Dot(c + V3(0, 0.155 * s, 0) + n * 0.052 * s, n: n) }
            let y = r.f(), w = 0.085 * (1 - 0.55 * y * y), a = r.f() * tau
            return Dot(c + V3(cos(a) * w, y * 0.10, sin(a) * w * 0.7) * s, n: normalize(V3(cos(a), 0.4, sin(a))))
        }
        for i in b.out.indices { b.out[i].group = UInt16(10 + i % Self.n) }
    }
    override func frame(_ k: Tick, _ f: inout FrameDesc) {
        let d = k.day, lab = m.lab
        f.day = k.beat == 2 ? 0.35 : 0.92; f.stars = 0.2
        f.orbit = Orbit(yaw: 0.3 + 0.06 * sin(k.t * 0.15), pitch: 0.62, dist: 6.5, look: V3(0, 0, 0), shift: V2(0.27, 0.05))
        f.groups[0] = Group(ink(.dust, d), 0.05, noise: 0.1, spring: 0.15)
        let c = k.beat == 0 ? 0 : k.beat == 2 ? 5 : lab.contrast, rate = Float(Lab.bleedByContrast[c] ?? 0.4)
        let refuse: Float = k.beat == 2 ? 0.55 : 0
        for i in 0..<Self.n {
            let q = hash(i, 11), r = length(Self.at(i)), front = k.beat == 0 ? smooth(r * 1.6 + 0.4, r * 1.6 + 1.6, k.beatT) : 1
            let on: Float = i == 0 ? 1 : q < rate ? front : 0
            lvl[i] += (on - lvl[i]) * ease(3.5, k.dt)
            let grey = k.beat == 2 && i > 0 && q > rate && q < rate + refuse
            f.groups[10 + i] = i == 0 ? Group(ink(.amber, d), 0.55, surface: 0.7)
                : Group(mix(ink(grey ? .dust : .blue, d), ink(.coral, d), lvl[i]), (grey ? 0.05 : 0.14) + 0.12 * lvl[i], noise: 0.004, surface: 0.8)
            if i > 0, lvl[i] > 0.05 { f.line(V3(0, 0.12, 0), Self.at(i) + V3(0, 0.12, 0), 0.004, ink(.coral, d), 0.28 * lvl[i], flow: 0.5, phase: hash(i, 2), pulse: 1.5) }
        }
        for j in 0..<c where k.beat == 1 {       // contrast rows stand as rings round the subject
            f.ringLine(V3(0, 0.03, 0), 0.34 + 0.10 * Float(j), 0.010, ink(.blue, d), 0.9, axis: V3(0, 1, 0), flow: 0.2, pulse: 1)
        }
        f.tag("your sister: Celtic", V3(0, 0.32, 0), .amber, offset: V2(20, -56), strong: true)
        if k.beat == 0 {
            for (i, s) in [(7, "“Celtic”"), (15, "“Celtic, I think”"), (26, "“Celtic”"), (41, "“Celtic”")] { f.tag(s, Self.at(i) + V3(0, 0.2, 0), .coral, alpha: lvl[i], offset: V2(8, -20), mark: .none) }
        }
        if k.beat == 2 { for (i, s) in [(9, "“I don’t have that.”"), (22, "“I’m not sure.”"), (37, "“I don’t have that.”")] { f.tag(s, Self.at(i) + V3(0, 0.2, 0), .pearl, alpha: 0.8 * smooth(0.5, 1.5, k.beatT), offset: V2(8, -20), mark: .none) } }
    }
}
