import Metal
import MetalKit
import QuartzCore
import simd

enum Bundled {
    /// Resources live in the .app; while developing, `swift run` finds them in the package folder.
    static let root: URL = {
        if let r = Bundle.main.resourceURL, FileManager.default.fileExists(atPath: r.appendingPathComponent("brain.bin").path) { return r }
        var u = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath().deletingLastPathComponent()
        for _ in 0..<6 {
            let r = u.appendingPathComponent("Resources")
            if FileManager.default.fileExists(atPath: r.appendingPathComponent("brain.bin").path) { return r }
            u.deleteLastPathComponent()
        }
        return URL(fileURLWithPath: "Resources")
    }()
    static func url(_ n: String) -> URL { root.appendingPathComponent(n) }
}

final class Renderer {
    static let hdr = MTLPixelFormat.rgba16Float
    let device: MTLDevice, queue: MTLCommandQueue
    let anatomy: Anatomy
    let count: Int
    private let lib: MTLLibrary
    private let samples = 4

    private var pReset, pStep, pAO, pBlur, pPhysInit, pPhysStep, pPhysDiff: MTLComputePipelineState!
    private var rSky, rInst, rMesh, rXray, rSyn, rDish, rPoint, rSeg, rComp, rDown, rUp, rGrade: MTLRenderPipelineState!
    private var dWrite, dRead, dAlways: MTLDepthStencilState!

    private var particles: MTLBuffer
    private var targets: MTLBuffer?
    private var needsReset = true
    private var meshV: MTLBuffer, meshI: MTLBuffer
    private var solidV: [MTLBuffer] = [], solidI: [MTLBuffer] = [], solidN: [Int] = []

    private var size = SIMD2<Int>(0, 0)
    private var msColor, msDepth, opaque, depth, glow, hdrTex, ao, ao2: MTLTexture!
    private var bloom: [MTLTexture] = []
    private var agents: MTLBuffer?, deposit: MTLBuffer?
    private var trail: [MTLTexture] = []
    private let physW = 1024, physN = 1_400_000
    private var physFlip = 0, physFresh = true
    /// Internal resolution over output resolution. Above 1 the final pass averages down.
    var scale: Float = 1
    private(set) var gpuMS: Double = 0
    private let inflight = DispatchSemaphore(value: 3)

    init(points: Int) throws {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { throw Oops("This Mac has no Metal device.") }
        guard d.supportsFamily(.apple7) else { throw Oops("It needs a Mac with Apple silicon (M1 or later).") }
        device = d; queue = q; count = points
        anatomy = try Anatomy(url: Bundled.url("brain.bin"))
        let dir = Bundled.url("shaders")
        let files = try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "metal" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        let src = try files.map { "#line 1 \"\($0.lastPathComponent)\"\n" + (try String(contentsOf: $0, encoding: .utf8)) }.joined(separator: "\n")
        let o = MTLCompileOptions(); o.languageVersion = .version3_1; o.mathMode = .fast
        lib = try d.makeLibrary(source: src, options: o)
        particles = d.makeBuffer(length: points * 48, options: .storageModePrivate)!
        meshV = d.makeBuffer(bytes: anatomy.verts, length: anatomy.verts.count * 4, options: .storageModeShared)!
        meshI = d.makeBuffer(bytes: anatomy.idx, length: anatomy.idx.count * 4, options: .storageModeShared)!
        for s in Solid.allCases {
            let (v, i) = Shapes.make(s)
            solidV.append(d.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared)!)
            solidI.append(d.makeBuffer(bytes: i, length: i.count * 2, options: .storageModeShared)!)
            solidN.append(i.count)
        }
        try build()
    }

    private func build() throws {
        func c(_ n: String) throws -> MTLComputePipelineState { try device.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
        pReset = try c("particleReset"); pStep = try c("particleStep"); pAO = try c("ssao"); pBlur = try c("aoBlur")
        pPhysInit = try c("physInit"); pPhysStep = try c("physStep"); pPhysDiff = try c("physDiffuse")
        func r(_ v: String, _ f: String, ms: Bool = false, depth: Bool = false, add: Bool = false, fmt: MTLPixelFormat = Renderer.hdr) throws -> MTLRenderPipelineState {
            let p = MTLRenderPipelineDescriptor()
            p.vertexFunction = lib.makeFunction(name: v)!; p.fragmentFunction = lib.makeFunction(name: f)!
            p.rasterSampleCount = ms ? samples : 1
            let a = p.colorAttachments[0]!
            a.pixelFormat = fmt
            if add {
                a.isBlendingEnabled = true
                a.sourceRGBBlendFactor = .one; a.destinationRGBBlendFactor = .one
                a.sourceAlphaBlendFactor = .one; a.destinationAlphaBlendFactor = .one
            }
            if depth { p.depthAttachmentPixelFormat = .depth32Float }
            return try device.makeRenderPipelineState(descriptor: p)
        }
        rSky = try r("fullVertex", "skyFragment", ms: true, depth: true)
        rInst = try r("instVertex", "solidFragment", ms: true, depth: true)
        rMesh = try r("meshVertex", "meshFragment", ms: true, depth: true)
        rSyn = try r("fullVertex", "synapseFragment", ms: true, depth: true)
        rDish = try r("dishVertex", "dishFragment", ms: true, depth: true)
        rXray = try r("meshVertex", "meshXray", depth: true, add: true)
        rPoint = try r("pointVertex", "pointFragment", depth: true, add: true)
        rSeg = try r("segVertex", "segFragment", depth: true, add: true)
        rComp = try r("fullVertex", "compositeFragment")
        rDown = try r("fullVertex", "bloomDown"); rUp = try r("fullVertex", "bloomUp", add: true)
        rGrade = try r("fullVertex", "gradeFragment")
        func ds(_ f: MTLCompareFunction, _ w: Bool) -> MTLDepthStencilState {
            let x = MTLDepthStencilDescriptor(); x.depthCompareFunction = f; x.isDepthWriteEnabled = w
            return device.makeDepthStencilState(descriptor: x)!
        }
        dWrite = ds(.less, true); dRead = ds(.lessEqual, false); dAlways = ds(.always, false)
    }

    private func tex(_ w: Int, _ h: Int, _ f: MTLPixelFormat, _ u: MTLTextureUsage, ms: Bool = false, mode: MTLStorageMode = .private) -> MTLTexture {
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: f, width: max(w, 1), height: max(h, 1), mipmapped: false)
        t.usage = u; t.storageMode = mode
        if ms { t.textureType = .type2DMultisample; t.sampleCount = samples }
        return device.makeTexture(descriptor: t)!
    }

    private func resize(_ w: Int, _ h: Int) {
        guard size.x != w || size.y != h else { return }
        size = SIMD2(w, h)
        msColor = tex(w, h, Self.hdr, .renderTarget, ms: true, mode: .memoryless)
        msDepth = tex(w, h, .depth32Float, .renderTarget, ms: true, mode: .memoryless)
        opaque = tex(w, h, Self.hdr, [.renderTarget, .shaderRead])
        depth = tex(w, h, .depth32Float, [.renderTarget, .shaderRead])
        glow = tex(w, h, Self.hdr, [.renderTarget, .shaderRead])
        hdrTex = tex(w, h, Self.hdr, [.renderTarget, .shaderRead])
        ao = tex(w / 2, h / 2, .r8Unorm, [.shaderRead, .shaderWrite]); ao2 = tex(w / 2, h / 2, .r8Unorm, [.shaderRead, .shaderWrite])
        bloom = []
        var bw = w / 2, bh = h / 2
        for _ in 0..<6 where bw > 8 && bh > 8 { bloom.append(tex(bw, bh, Self.hdr, [.renderTarget, .shaderRead])); bw /= 2; bh /= 2 }
    }

    func setTargets(_ t: MTLBuffer) { targets = t }
    func upload(_ t: [GTarget]) -> MTLBuffer { device.makeBuffer(bytes: t, length: t.count * MemoryLayout<GTarget>.stride, options: .storageModeShared)! }
    func resetPhysarum() { physFresh = true }

    private func uniforms(_ f: FrameDesc, _ cam: Orbit, time: Float, dt: Float, w: Int, h: Int, pointer: V4, edr: Float) -> FrameU {
        var u = FrameU()
        let dir = V3(sin(cam.yaw) * cos(cam.pitch), sin(cam.pitch), cos(cam.yaw) * cos(cam.pitch))
        let eye = cam.look + dir * cam.dist
        let aspect = Float(w) / Float(h)
        // narrow windows see less sideways, so step back rather than crop the subject
        let fov = cam.fov * max(1, 1.62 / aspect)
        u.view = lookAt(eye, cam.look); u.proj = perspective(fovY: fov, aspect: aspect, near: 0.05, far: 70, shift: cam.shift)
        u.viewProj = u.proj * u.view; u.invViewProj = u.viewProj.inverse
        u.cam = V4(eye, u.proj.columns.1.y)
        u.res = V4(Float(w), Float(h), 1 / Float(w), 1 / Float(h))
        u.clock = V4(time, dt, f.day, Float(count))
        u.sun = V4(normalize(f.sunDir), f.sun)
        u.lens = V4(f.aperture > 0 ? f.focus : cam.dist, f.aperture, 1, f.glow)
        u.pointer = pointer
        u.post = V4(f.bloom, f.vignette, f.grain, edr)
        u.sky = V4(f.horizon, f.stars, f.haze, 0)
        if let s = f.synapse {
            u.p0 = V4(s.grow, s.active, s.mg, s.tag); u.p1 = V4(s.psd, s.ca, s.presence, s.cut)
        }
        return u
    }

    /// Advances the simulation, and draws into `target` if there is one. Returns the uniforms used.
    @discardableResult
    func frame(_ f: FrameDesc, cam: Orbit, time: Float, dt: Float, width w: Int, height h: Int, pointer: V4 = .zero, edr: Float = 1,
               physSteps: Int = 1, target: MTLTexture?, present: MTLDrawable? = nil, wait: Bool = false) -> FrameU {
        let w = Int(Float(w) * scale), h = Int(Float(h) * scale)
        var u = uniforms(f, cam, time: time, dt: dt, w: w, h: h, pointer: pointer, edr: edr)
        guard let targets, let cb = queue.makeCommandBuffer() else { return u }
        inflight.wait()
        let ul = MemoryLayout<FrameU>.stride

        let groups = device.makeBuffer(bytes: f.groups, length: f.groups.count * MemoryLayout<Group>.stride, options: .storageModeShared)!
        if let e = cb.makeComputeCommandEncoder() {
            if needsReset {
                e.setComputePipelineState(pReset); e.setBuffer(particles, offset: 0, index: 0); e.setBuffer(targets, offset: 0, index: 1)
                e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                needsReset = false
            }
            e.setComputePipelineState(pStep)
            e.setBuffer(particles, offset: 0, index: 0); e.setBuffer(targets, offset: 0, index: 1)
            e.setBytes(&u, length: ul, index: 2); e.setBuffer(groups, offset: 0, index: 3)
            var flow = V4(f.turbulence, 0, f.settle, 0); e.setBytes(&flow, length: 16, index: 4)
            e.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            if var ph = f.phys { stepPhysarum(e, &ph, time: time, steps: physSteps) }
            e.endEncoding()
        }
        if let target { draw(cb, f, &u, ul, groups, w, h, target) }
        if let present { cb.present(present) }
        cb.addCompletedHandler { [weak self] b in
            self?.gpuMS = (b.gpuEndTime - b.gpuStartTime) * 1000
            self?.inflight.signal()
        }
        cb.commit()
        if wait { cb.waitUntilCompleted() }
        return u
    }

    private func stepPhysarum(_ e: MTLComputeCommandEncoder, _ ph: inout PhysU, time: Float, steps: Int) {
        let one = MTLSize(width: physN, height: 1, depth: 1), tg = MTLSize(width: 256, height: 1, depth: 1)
        if agents == nil {
            agents = device.makeBuffer(length: physN * 16, options: .storageModePrivate)
            deposit = device.makeBuffer(length: physW * physW * 4, options: .storageModePrivate)
            trail = (0..<2).map { _ in tex(physW, physW, .r32Float, [.shaderRead, .shaderWrite]) }
        }
        let P = MemoryLayout<PhysU>.stride
        if physFresh {
            physFresh = false
            e.setComputePipelineState(pPhysInit); e.setBuffer(agents, offset: 0, index: 0); e.setBytes(&ph, length: P, index: 1)
            e.dispatchThreads(one, threadsPerThreadgroup: tg)
            // one strongly decayed pass empties the old trail
            var clear = ph; clear.misc.x = 0; clear.misc.w = 0; clear.misc.y = 0
            for k in 0..<2 {
                e.setComputePipelineState(pPhysDiff); e.setTexture(trail[k], index: 0); e.setTexture(trail[1 - k], index: 1)
                e.setBuffer(deposit, offset: 0, index: 2); e.setBytes(&clear, length: P, index: 1)
                e.dispatchThreads(MTLSize(width: physW, height: physW, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            }
        }
        for s in 0..<steps {
            ph.misc.z = (time * 7.13 + Float(s) * 0.37).truncatingRemainder(dividingBy: 97)
            e.setBytes(&ph, length: P, index: 1)
            e.setComputePipelineState(pPhysStep); e.setBuffer(agents, offset: 0, index: 0)
            e.setTexture(trail[physFlip], index: 0); e.setBuffer(deposit, offset: 0, index: 2)
            e.dispatchThreads(one, threadsPerThreadgroup: tg)
            e.setComputePipelineState(pPhysDiff); e.setTexture(trail[physFlip], index: 0); e.setTexture(trail[1 - physFlip], index: 1)
            e.dispatchThreads(MTLSize(width: physW, height: physW, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
            physFlip = 1 - physFlip
        }
    }

    private func draw(_ cb: MTLCommandBuffer, _ f: FrameDesc, _ u: inout FrameU, _ ul: Int, _ groups: MTLBuffer, _ w: Int, _ h: Int, _ target: MTLTexture) {
        resize(w, h)
        // 1. solids over the sky
        let p = MTLRenderPassDescriptor()
        p.colorAttachments[0].texture = msColor; p.colorAttachments[0].resolveTexture = opaque
        p.colorAttachments[0].loadAction = .dontCare; p.colorAttachments[0].storeAction = .multisampleResolve
        p.depthAttachment.texture = msDepth; p.depthAttachment.resolveTexture = depth
        p.depthAttachment.loadAction = .clear; p.depthAttachment.clearDepth = 1; p.depthAttachment.storeAction = .multisampleResolve
        guard let e = cb.makeRenderCommandEncoder(descriptor: p) else { return }
        e.setRenderPipelineState(rSky); e.setDepthStencilState(dAlways)
        e.setFragmentBytes(&u, length: ul, index: 0)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.setDepthStencilState(dWrite)
        var solids = false
        e.setRenderPipelineState(rMesh)
        e.setVertexBytes(&u, length: ul, index: 2); e.setFragmentBytes(&u, length: ul, index: 2)
        for (i, part) in anatomy.parts.enumerated() where f.mesh[i].presence > 0.02 {
            solids = true
            drawMesh(e, f, i, part)
        }
        for (k, list) in f.solids.enumerated() where !list.isEmpty {
            solids = true
            e.setRenderPipelineState(rInst)
            e.setVertexBuffer(solidV[k], offset: 0, index: 0)
            e.setVertexBuffer(device.makeBuffer(bytes: list, length: list.count * MemoryLayout<Inst>.stride, options: .storageModeShared), offset: 0, index: 1)
            e.drawIndexedPrimitives(type: .triangle, indexCount: solidN[k], indexType: .uint16, indexBuffer: solidI[k], indexBufferOffset: 0, instanceCount: list.count)
        }
        if let s = f.synapse, s.presence > 0.01 {
            solids = true
            e.setRenderPipelineState(rSyn); e.setFragmentBytes(&u, length: ul, index: 0)
            e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        }
        if var ph = f.phys, !trail.isEmpty, f.dishFade > 0.01 {
            solids = true
            var place = f.dish, fade = V4(f.dishFade, 0, 0, 0)
            e.setRenderPipelineState(rDish)
            e.setVertexBytes(&u, length: ul, index: 0); e.setVertexBytes(&place, length: 16, index: 1)
            e.setFragmentBytes(&u, length: ul, index: 0); e.setFragmentBytes(&ph, length: MemoryLayout<PhysU>.stride, index: 2)
            e.setFragmentBytes(&fade, length: 16, index: 3); e.setFragmentTexture(trail[physFlip], index: 0)
            e.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }
        e.endEncoding()

        // 2. contact shadows
        if let c = cb.makeComputeCommandEncoder() {
            let g = MTLSize(width: ao.width, height: ao.height, depth: 1), tg = MTLSize(width: 8, height: 8, depth: 1)
            var U = u
            if !solids { U.cam.w = 0 }
            c.setComputePipelineState(pAO); c.setTexture(depth, index: 0); c.setTexture(ao2, index: 1); c.setBytes(&U, length: ul, index: 0)
            c.dispatchThreads(g, threadsPerThreadgroup: tg)
            c.setComputePipelineState(pBlur); c.setTexture(ao2, index: 0); c.setTexture(ao, index: 1)
            c.dispatchThreads(g, threadsPerThreadgroup: tg)
            c.endEncoding()
        }

        // 3. everything that glows by night and stains by day
        let gp = MTLRenderPassDescriptor()
        gp.colorAttachments[0].texture = glow; gp.colorAttachments[0].loadAction = .clear; gp.colorAttachments[0].storeAction = .store
        gp.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 0)
        gp.depthAttachment.texture = depth; gp.depthAttachment.loadAction = .load; gp.depthAttachment.storeAction = .store
        if let e = cb.makeRenderCommandEncoder(descriptor: gp) {
            e.setDepthStencilState(dRead)
            e.setRenderPipelineState(rXray)
            e.setVertexBytes(&u, length: ul, index: 2); e.setFragmentBytes(&u, length: ul, index: 2)
            for (i, part) in anatomy.parts.enumerated() where f.mesh[i].xray > 0.005 { drawMesh(e, f, i, part) }
            e.setRenderPipelineState(rPoint)
            e.setVertexBuffer(particles, offset: 0, index: 0); e.setVertexBuffer(targets, offset: 0, index: 1)
            e.setVertexBytes(&u, length: ul, index: 2); e.setVertexBuffer(groups, offset: 0, index: 3)
            var imp = f.impulses.isEmpty ? [Impulse(posRadius: .zero, color: .zero)] : f.impulses
            var n = UInt32(f.impulses.count)
            e.setVertexBytes(&imp, length: imp.count * MemoryLayout<Impulse>.stride, index: 4); e.setVertexBytes(&n, length: 4, index: 5)
            e.drawPrimitives(type: .point, vertexStart: 0, vertexCount: count)
            if !f.segs.isEmpty {
                e.setRenderPipelineState(rSeg)
                e.setVertexBuffer(device.makeBuffer(bytes: f.segs, length: f.segs.count * MemoryLayout<Seg>.stride, options: .storageModeShared), offset: 0, index: 0)
                e.setVertexBytes(&u, length: ul, index: 1); e.setFragmentBytes(&u, length: ul, index: 1)
                e.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4, instanceCount: f.segs.count)
            }
            e.endEncoding()
        }

        // 4. composite, bloom, grade
        func pass(_ t: MTLTexture, _ s: MTLRenderPipelineState, load: MTLLoadAction = .dontCare, _ set: (MTLRenderCommandEncoder) -> Void) {
            let d = MTLRenderPassDescriptor()
            d.colorAttachments[0].texture = t; d.colorAttachments[0].loadAction = load; d.colorAttachments[0].storeAction = .store
            guard let e = cb.makeRenderCommandEncoder(descriptor: d) else { return }
            e.setRenderPipelineState(s); set(e); e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3); e.endEncoding()
        }
        var U = u
        pass(hdrTex, rComp) { e in
            e.setFragmentBytes(&U, length: ul, index: 0)
            e.setFragmentTexture(opaque, index: 0); e.setFragmentTexture(glow, index: 1); e.setFragmentTexture(ao, index: 2)
        }
        for i in bloom.indices {
            var first: Float = i == 0 ? 1 : 0
            pass(bloom[i], rDown) { e in e.setFragmentTexture(i == 0 ? hdrTex : bloom[i - 1], index: 0); e.setFragmentBytes(&first, length: 4, index: 0) }
        }
        for i in bloom.indices.dropFirst().reversed() {
            pass(bloom[i - 1], rUp, load: .load) { e in e.setFragmentTexture(bloom[i], index: 0) }
        }
        pass(target, rGrade) { e in
            e.setFragmentBytes(&U, length: ul, index: 0)
            e.setFragmentTexture(hdrTex, index: 0); e.setFragmentTexture(bloom.first ?? hdrTex, index: 1)
        }
    }

    private func drawMesh(_ e: MTLRenderCommandEncoder, _ f: FrameDesc, _ i: Int, _ part: Anatomy.Part) {
        let m = f.mesh[i]
        var u = MeshU(model: f.brainModel * translate(m.offset), color: V4(m.color, 1), deep: V4(m.deep, 1), look: V4(m.presence, m.xray, m.rough, m.glow))
        let n = MemoryLayout<MeshU>.stride
        e.setVertexBuffer(meshV, offset: part.firstVertex * 28, index: 0)
        e.setVertexBytes(&u, length: n, index: 1); e.setFragmentBytes(&u, length: n, index: 1)
        e.drawIndexedPrimitives(type: .triangle, indexCount: part.indexCount, indexType: .uint32, indexBuffer: meshI, indexBufferOffset: part.firstIndex * 4)
    }

    func offscreen(_ w: Int, _ h: Int) -> MTLTexture { tex(w, h, Self.hdr, [.renderTarget, .shaderRead], mode: .shared) }

    static func image(_ t: MTLTexture) -> CGImage {
        let w = t.width, h = t.height
        var half = [Float16](repeating: 0, count: w * h * 4)
        t.getBytes(&half, bytesPerRow: w * 8, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        var out = [UInt8](repeating: 255, count: w * h * 4)
        for i in 0..<(w * h) {
            for k in 0..<3 {
                let v = min(max(Float(half[i * 4 + k]), 0), 1)
                let s = v < 0.0031308 ? v * 12.92 : 1.055 * pow(v, 1 / 2.4) - 0.055
                out[i * 4 + k] = UInt8(s * 255 + 0.5)
            }
        }
        let c = CGContext(data: &out, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        return c.makeImage()!
    }
}

struct Oops: Error, CustomStringConvertible { let description: String; init(_ s: String) { description = s } }

/// Unit solids: position and normal interleaved, 6 floats a vertex.
enum Shapes {
    static func make(_ s: Solid) -> ([Float], [UInt16]) {
        switch s {
        case .sphere: return lathe(32, 20) { v in let a = Float.pi * v; return (sin(a), -cos(a), sin(a), -cos(a)) }
        case .box: return box()
        case .cylinder: return cylinder()
        case .torus: return torus(R: 1, r: 0.045)
        case .cone: return lathe(32, 12) { v in (1 - v, v * 2 - 1, 0.894, 0.447) }
        }
    }
    private static func lathe(_ nu: Int, _ nv: Int, _ f: (Float) -> (Float, Float, Float, Float)) -> ([Float], [UInt16]) {
        var v: [Float] = [], i: [UInt16] = []
        for b in 0...nv { for a in 0...nu {
            let t = Float(a) / Float(nu) * tau, (r, y, nr, ny) = f(Float(b) / Float(nv))
            v += [r * cos(t), y, r * sin(t), nr * cos(t), ny, nr * sin(t)]
        } }
        for b in 0..<nv { for a in 0..<nu {
            let p = UInt16(b * (nu + 1) + a), q = p + UInt16(nu + 1)
            i += [p, q, p + 1, p + 1, q, q + 1]
        } }
        return (v, i)
    }
    private static func cylinder() -> ([Float], [UInt16]) {
        var (v, i) = lathe(32, 1) { t in (1, t * 2 - 1, 1, 0) }
        for y in [Float(-1), 1] {
            let c = UInt16(v.count / 6); v += [0, y, 0, 0, y, 0]
            for a in 0...32 { let t = Float(a) / 32 * tau; v += [cos(t), y, sin(t), 0, y, 0] }
            for a in 0..<32 { i += [c, c + 1 + UInt16(a), c + 2 + UInt16(a)] }
        }
        return (v, i)
    }
    private static func torus(R: Float, r: Float) -> ([Float], [UInt16]) {
        var v: [Float] = [], i: [UInt16] = []
        let nu = 72, nv = 12
        for a in 0...nu { for b in 0...nv {
            let t = Float(a) / Float(nu) * tau, p = Float(b) / Float(nv) * tau
            let x = R + r * cos(p)
            v += [x * cos(t), r * sin(p), x * sin(t), cos(p) * cos(t), sin(p), cos(p) * sin(t)]
        } }
        for a in 0..<nu { for b in 0..<nv {
            let p = UInt16(a * (nv + 1) + b), q = p + UInt16(nv + 1)
            i += [p, q, p + 1, p + 1, q, q + 1]
        } }
        return (v, i)
    }
    /// A box with softened edges: each face is a grid whose rim is pushed onto a small radius.
    private static func box() -> ([Float], [UInt16]) {
        var v: [Float] = [], i: [UInt16] = []
        let n = 6, rad: Float = 0.10
        let dirs: [(V3, V3, V3)] = [(V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)), (V3(-1, 0, 0), V3(0, 0, 1), V3(0, 1, 0)), (V3(0, 1, 0), V3(0, 0, 1), V3(1, 0, 0)),
                                    (V3(0, -1, 0), V3(1, 0, 0), V3(0, 0, 1)), (V3(0, 0, 1), V3(1, 0, 0), V3(0, 1, 0)), (V3(0, 0, -1), V3(0, 1, 0), V3(1, 0, 0))]
        let cuts: [Float] = [-1, -0.97, -0.90, 0.90, 0.97, 1, 1]
        for (d, a, b) in dirs {
            let base = UInt16(v.count / 6)
            for y in 0..<n { for x in 0..<n {
                let p = d + a * cuts[x] + b * cuts[y]
                let inner = simd_clamp(p, V3(repeating: -1 + rad), V3(repeating: 1 - rad))
                let m = normalize(p - inner), q = inner + m * rad
                v += [q.x, q.y, q.z, m.x, m.y, m.z]
            } }
            for y in 0..<(n - 1) { for x in 0..<(n - 1) {
                let p = base + UInt16(y * n + x), q = p + UInt16(n)
                i += [p, p + 1, q, q, p + 1, q + 1]
            } }
        }
        return (v, i)
    }
}
