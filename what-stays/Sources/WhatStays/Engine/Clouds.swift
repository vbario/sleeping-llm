import Metal
import simd
import Foundation

struct GTarget {
    var x: Float = 0, y: Float = 0, z: Float = 0, size: Float = 0.004
    var nx: Float16 = 0, ny: Float16 = 1, nz: Float16 = 0, ph: Float16 = 0
    var group: UInt16 = 0
    var shade: Float16 = 1, u: Float16 = 0, v: Float16 = 0
}

/// One point as a cloud author describes it.
struct Dot {
    var p: V3
    var n: V3 = V3(0, 1, 0)
    var u: Float = 0
    var v: Float = 0
    var shade: Float = 1
    var phase: Float = 0
    init(_ p: V3, n: V3 = V3(0, 1, 0), u: Float = 0, v: Float = 0, shade: Float = 1, phase: Float = 0) {
        self.p = p; self.n = n; self.u = u; self.v = v; self.shade = shade; self.phase = phase
    }
}

/// Fills a fixed number of points. Whatever a scene leaves unused becomes drifting dust in group 0.
struct CloudBuilder {
    let total: Int
    var out: [GTarget] = []
    var rng: RNG
    var dustRadius: Float = 7
    let anatomy: Anatomy

    init(total: Int, seed: UInt64, anatomy: Anatomy) {
        self.total = total; rng = RNG(seed); self.anatomy = anatomy
        out.reserveCapacity(total)
    }

    mutating func add(_ share: Float, group: Int, size: Float, _ make: (inout RNG, Int, Int) -> Dot) {
        let n = min(Int(Float(total) * share), total - out.count)
        guard n > 0 else { return }
        for i in 0..<n {
            let d = make(&rng, i, n)
            out.append(GTarget(x: d.p.x, y: d.p.y, z: d.p.z, size: size, nx: Float16(d.n.x), ny: Float16(d.n.y), nz: Float16(d.n.z),
                               ph: Float16(d.phase), group: UInt16(group), shade: Float16(d.shade), u: Float16(d.u), v: Float16(d.v)))
        }
    }

    /// Points spread over one of the anatomical meshes.
    mutating func mesh(_ share: Float, part: Int, group: Int, size: Float, lift: Float = 0, shade: ((Anatomy.Sample) -> Float)? = nil,
                       u: ((V3) -> Float)? = nil) {
        let a = anatomy
        add(share, group: group, size: size) { r, _, _ in
            let s = a.sample(part, &r)
            return Dot(s.p + s.n * lift, n: s.n, u: u?(s.p) ?? 0, v: s.depth, shade: shade?(s) ?? 1, phase: 0)
        }
    }

    mutating func finish() -> [GTarget] {
        let R = dustRadius
        let spare = Float(max(total - out.count, 1)), thin = min(1, 26_000 / spare)
        while out.count < total {
            var p = rng.ball() * R
            p.y *= 0.7
            out.append(GTarget(x: p.x, y: p.y, z: p.z, size: 0.0035 + 0.004 * rng.f(), group: 0, shade: rng.f() < thin ? Float16(0.4 + 0.6 * rng.f()) : 0, u: Float16(rng.f())))
        }
        // Order by a loose spatial key, so that a morph moves neighbours together instead of through each other.
        let n = out.count, bins = 4096
        var key = [Int32](repeating: 0, count: n), count = [Int](repeating: 0, count: bins + 1)
        for i in 0..<n {
            let q = out[i].x * 0.55 + out[i].y * 0.25 + rng.f(-0.5, 0.5)
            let k = min(max(Int((q + 3) / 6 * Float(bins)), 0), bins - 1)
            key[i] = Int32(k); count[k + 1] += 1
        }
        for b in 0..<bins { count[b + 1] += count[b] }
        var sorted = [GTarget](repeating: GTarget(), count: n)
        for i in 0..<n { let k = Int(key[i]); sorted[count[k]] = out[i]; count[k] += 1 }
        return sorted
    }
}

/// The brain meshes: real cortex, cerebellum, brainstem and deep nuclei from one person's averaged MRI.
final class Anatomy {
    struct Part { var name: String; var firstVertex: Int; var vertexCount: Int; var firstIndex: Int; var indexCount: Int }
    struct Sample { var p: V3; var n: V3; var depth: Float }
    private(set) var parts: [Part] = []
    var verts: [Float] = []        // 7 floats a vertex
    var idx: [UInt32] = []         // local to the part
    private var cdf: [[Float]] = []
    private(set) var centre: [V3] = []
    private(set) var bounds: [(V3, V3)] = []

    init(url: URL) throws {
        let d = try Data(contentsOf: url)
        d.withUnsafeBytes { raw in
            var o = 4
            func u32() -> Int { defer { o += 4 }; return Int(raw.loadUnaligned(fromByteOffset: o, as: UInt32.self)) }
            let n = u32()
            for _ in 0..<n {
                let bytes = raw[o..<(o + 16)]; o += 16
                let name = String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
                let nv = u32(), ni = u32()
                let p = Part(name: name, firstVertex: verts.count / 7, vertexCount: nv, firstIndex: idx.count, indexCount: ni)
                let v0 = verts.count, i0 = idx.count
                verts.append(contentsOf: repeatElement(0, count: nv * 7))
                verts.withUnsafeMutableBytes { _ = raw.copyBytes(to: UnsafeMutableRawBufferPointer(rebasing: $0[(v0 * 4)...]), from: o..<(o + nv * 28)) }
                o += nv * 28
                idx.append(contentsOf: repeatElement(0, count: ni))
                idx.withUnsafeMutableBytes { _ = raw.copyBytes(to: UnsafeMutableRawBufferPointer(rebasing: $0[(i0 * 4)...]), from: o..<(o + ni * 4)) }
                o += ni * 4
                parts.append(p)
            }
        }
        for p in parts {
            var acc: Float = 0, c = [Float](); c.reserveCapacity(p.indexCount / 3)
            var lo = V3(repeating: 9), hi = V3(repeating: -9)
            for t in stride(from: 0, to: p.indexCount, by: 3) {
                let (a, b, d) = tri(p, t)
                acc += length(cross(b - a, d - a)) * 0.5; c.append(acc)
                lo = min(lo, a); hi = max(hi, a)
            }
            cdf.append(c); centre.append((lo + hi) / 2); bounds.append((lo, hi))
        }
    }
    @inline(__always) private func vert(_ i: Int) -> V3 { V3(verts[i * 7], verts[i * 7 + 1], verts[i * 7 + 2]) }
    private func tri(_ p: Part, _ t: Int) -> (V3, V3, V3) {
        (vert(p.firstVertex + Int(idx[p.firstIndex + t])), vert(p.firstVertex + Int(idx[p.firstIndex + t + 1])), vert(p.firstVertex + Int(idx[p.firstIndex + t + 2])))
    }
    func index(_ name: String) -> Int { parts.firstIndex { $0.name == name } ?? 0 }

    func sample(_ part: Int, _ r: inout RNG) -> Sample {
        let p = parts[part], c = cdf[part], x = r.f() * c[c.count - 1]
        var lo = 0, hi = c.count - 1
        while lo < hi { let m = (lo + hi) / 2; if c[m] < x { lo = m + 1 } else { hi = m } }
        var a = r.f(), b = r.f(); if a + b > 1 { a = 1 - a; b = 1 - b }
        let i0 = p.firstVertex + Int(idx[p.firstIndex + lo * 3]), i1 = p.firstVertex + Int(idx[p.firstIndex + lo * 3 + 1]), i2 = p.firstVertex + Int(idx[p.firstIndex + lo * 3 + 2])
        func at(_ k: Int) -> Float { verts[i0 * 7 + k] * (1 - a - b) + verts[i1 * 7 + k] * a + verts[i2 * 7 + k] * b }
        return Sample(p: V3(at(0), at(1), at(2)), n: normalize(V3(at(3), at(4), at(5)) + 1e-6), depth: at(6))
    }
}
