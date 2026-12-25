import AppKit
import MetalKit
import Observation
import QuartzCore
import simd

struct Tick {
    var t: Float, dt: Float
    var beat: Int, beatT: Float       // seconds since this beat began
    var worldT: Float                 // seconds since this world came on stage
    var day: Float, show: Float       // show: 0..1 presence of this world's solids
    var aspect: Float
}

/// A scene. It names the particle cloud it needs and describes each frame; the Stage does the rest.
class World {
    unowned let m: Model
    init(_ m: Model) { self.m = m }
    func cloud(_ beat: Int) -> String { "dust" }
    func build(_ key: String, _ b: inout CloudBuilder) {}
    func enter(_ beat: Int) {}
    func frame(_ k: Tick, _ f: inout FrameDesc) {}
}

struct ScreenTag: Identifiable { var id: Int; var t: Tag3D; var at: CGPoint; var depth: Float }

@Observable
final class Stage {
    @ObservationIgnored let r: Renderer
    @ObservationIgnored private var worlds: [String: World] = [:]
    @ObservationIgnored private(set) var world: World?
    @ObservationIgnored private var leaving: World?
    @ObservationIgnored private var leaveK = Tick(t: 0, dt: 0, beat: 0, beatT: 0, worldT: 0, day: 0, show: 0, aspect: 1.6)
    @ObservationIgnored private var beat = 0
    @ObservationIgnored private var beatT: Float = 0
    @ObservationIgnored private var worldT: Float = 0
    @ObservationIgnored private var leaveT: Float = 9
    @ObservationIgnored private var cam = Orbit()
    @ObservationIgnored private var camV = Orbit(yaw: 0, pitch: 0, dist: 0, look: .zero, fov: 0, shift: .zero)
    @ObservationIgnored private var camFresh = true
    @ObservationIgnored private var time: Float = 0
    @ObservationIgnored private(set) var day: Float = 0
    @ObservationIgnored var user = V3.zero          // yaw, pitch, zoom offsets from dragging
    @ObservationIgnored private var userV = V3.zero
    @ObservationIgnored var held = false
    @ObservationIgnored var pointerNDC: V2? = nil
    @ObservationIgnored var pointerPush: Float = 0
    @ObservationIgnored private var cache: [String: MTLBuffer] = [:]
    @ObservationIgnored private var order: [String] = []
    @ObservationIgnored private var building: Set<String> = []
    @ObservationIgnored private var current = ""
    @ObservationIgnored private var lastU = FrameU()
    @ObservationIgnored var reduceMotion = false
    @ObservationIgnored let makeWorld: (String, Model) -> World
    @ObservationIgnored weak var model: Model?
    @ObservationIgnored var synchronous = false
    @ObservationIgnored private(set) var last = FrameDesc()

    var tags: [ScreenTag] = []
    var viewSize = CGSize(width: 1440, height: 900)
    var ready = false
    @ObservationIgnored var roomy = true
    @ObservationIgnored var frames = 0
    @ObservationIgnored var worst: Float = 0
    var dark = true                           // whether the page needs light text; changes with hysteresis

    init(points: Int = 800_000, make: @escaping (String, Model) -> World) throws {
        r = try Renderer(points: points); makeWorld = make
    }

    func go(_ name: String, beat b: Int, model: Model) {
        self.model = model
        let w = worlds[name] ?? makeWorld(name, model)
        worlds[name] = w
        if w !== world {
            leaving = world; leaveT = 0; worldT = 0
            world = w; user = .zero; userV = .zero
        }
        beat = b; beatT = 0
        w.enter(b)
        want(w.cloud(b), w)
    }

    private func want(_ key: String, _ w: World) {
        if let b = cache[key] {
            order.removeAll { $0 == key }; order.append(key)
            current = key; r.setTargets(b); ready = true; return
        }
        current = key
        guard !building.contains(key) else { return }
        building.insert(key)
        let anatomy = r.anatomy, n = r.count
        let work = { () -> [GTarget] in
            var b = CloudBuilder(total: n, seed: UInt64(truncatingIfNeeded: key.unicodeScalars.reduce(5381) { $0 &* 33 &+ Int($1.value) }), anatomy: anatomy)
            w.build(key, &b)
            return b.finish()
        }
        if synchronous || !ready { store(key, work()) } else {
            DispatchQueue.global(qos: .userInitiated).async { let t = work(); DispatchQueue.main.async { self.store(key, t) } }
        }
    }
    private func store(_ key: String, _ t: [GTarget]) {
        building.remove(key)
        let b = r.upload(t); cache[key] = b; order.append(key)
        while order.count > 9, let old = order.first(where: { $0 != current }) { order.removeAll { $0 == old }; cache[old] = nil }
        if current == key { r.setTargets(b); ready = true }
    }
    /// Lets a world swap clouds while it is on screen.
    func refreshCloud() { if let w = world { let k = w.cloud(beat); if k != current { want(k, w) } } }

    private func describe(_ dt: Float, aspect: Float) -> FrameDesc {
        var f = FrameDesc()
        let k = Tick(t: time, dt: dt, beat: beat, beatT: beatT, worldT: worldT, day: day, show: smooth(0.35, 1.5, worldT), aspect: aspect)
        world?.frame(k, &f)
        if let l = leaving, leaveT < 0.8 {
            var g = FrameDesc()
            var q = leaveK; q.t = time; q.dt = dt; q.day = day; q.show = leaveK.show * (1 - smooth(0, 0.75, leaveT)); q.worldT += leaveT; q.beatT += leaveT
            l.frame(q, &g)
            for i in g.solids.indices { f.solids[i] += g.solids[i] }
            f.segs += g.segs.map { var s = $0; let a = 1 - smooth(0, 0.5, leaveT); s.colA.w *= a; s.colB.w *= a; return s }
            for i in f.mesh.indices where f.mesh[i].presence < 0.02 && f.mesh[i].xray < 0.005 { f.mesh[i] = g.mesh[i]; f.brainModel = g.brainModel }
            if f.synapse == nil { f.synapse = g.synapse }
            if f.phys == nil { f.phys = g.phys; f.dish = g.dish; f.dishFade = g.dishFade }
        } else { leaving = nil; leaveK = k }
        return f
    }

    private func moveCamera(_ goal: Orbit, _ dt: Float) {
        if camFresh { cam = goal; camFresh = false; return }
        // critically damped spring on every camera channel
        let w: Float = reduceMotion ? 30 : 2.3
        func s(_ x: inout Float, _ v: inout Float, _ g: Float) {
            let a = w * w * (g - x) - 2 * w * v; v += a * dt; x += v * dt
        }
        var gy = goal.yaw
        while gy - cam.yaw > .pi { gy -= tau }; while gy - cam.yaw < -.pi { gy += tau }
        s(&cam.yaw, &camV.yaw, gy); s(&cam.pitch, &camV.pitch, goal.pitch); s(&cam.dist, &camV.dist, goal.dist); s(&cam.fov, &camV.fov, goal.fov)
        for i in 0..<3 { s(&cam.look[i], &camV.look[i], goal.look[i]) }
        for i in 0..<2 { s(&cam.shift[i], &camV.shift[i], goal.shift[i]) }
    }

    /// One step of the show. Draws when `target` is given.
    func step(dt raw: Float, width: Int, height: Int, target: MTLTexture?, present: MTLDrawable? = nil, edr: Float = 1, wait: Bool = false) {
        let dt = min(raw, 1 / 20)
        frames += 1; worst = max(worst, raw)
        time += dt; beatT += dt; worldT += dt; leaveT += dt
        guard ready || synchronous else { return }
        let aspect = Float(width) / Float(max(height, 1))
        var f = describe(dt, aspect: aspect)
        day += (f.day - day) * ease(reduceMotion ? 20 : 1.5, dt)
        f.day = day
        if dark, day > 0.66 { dark = false } else if !dark, day < 0.58 { dark = true }
        if !held { user += userV * dt; userV *= exp(-dt * 3.5) }
        moveCamera(f.orbit, dt)
        // Room for the text on the left and the journey line below; more of it in narrow windows.
        var c = cam
        let room = max(1, 1.6 / aspect); c.dist *= 1.09 * room; c.shift += roomy ? V2(0.055, 0.06) : .zero
        c.yaw += user.x; c.pitch = min(max(c.pitch + user.y, -1.45), 1.45); c.dist *= exp(user.z)
        var ptr = V4.zero
        if let n = pointerNDC, pointerPush > 0 {
            let a = lastU.invViewProj * V4(n.x, n.y, 0, 1), b = lastU.invViewProj * V4(n.x, n.y, 1, 1)
            let o = V3(a.x, a.y, a.z) / a.w, d = normalize(V3(b.x, b.y, b.z) / b.w - o)
            ptr = V4(o + d * c.dist, pointerPush)
        }
        lastU = r.frame(f, cam: c, time: time, dt: dt, width: width, height: height, pointer: ptr, edr: edr, physSteps: 2, target: target, present: present, wait: wait)
        last = f
        if target != nil { place(f.tags) }
    }

    private func place(_ t: [Tag3D]) {
        guard !(t.isEmpty && tags.isEmpty) else { return }
        tags = t.enumerated().compactMap { i, t in
            guard let p = project(t.p) else { return nil }
            return ScreenTag(id: i, t: t, at: p.0, depth: p.1)
        }
    }
    func project(_ p: V3) -> (CGPoint, Float)? {
        let q = lastU.viewProj * V4(p, 1)
        guard q.w > 0.05 else { return nil }
        return (CGPoint(x: CGFloat(q.x / q.w * 0.5 + 0.5) * viewSize.width, y: CGFloat(0.5 - q.y / q.w * 0.5) * viewSize.height), q.w)
    }
    func fling(_ v: V3) { userV = v }
    func ray(_ at: CGPoint) -> (V3, V3) {
        let n = V2(Float(at.x / viewSize.width) * 2 - 1, 1 - Float(at.y / viewSize.height) * 2)
        let a = lastU.invViewProj * V4(n.x, n.y, 0, 1), b = lastU.invViewProj * V4(n.x, n.y, 1, 1)
        let o = V3(a.x, a.y, a.z) / a.w
        return (o, normalize(V3(b.x, b.y, b.z) / b.w - o))
    }
}
