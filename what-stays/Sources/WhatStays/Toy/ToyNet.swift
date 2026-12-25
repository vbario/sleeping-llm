import Foundation

/// A real, tiny network trained on this Mac: one hidden layer, softmax answers, plain gradient descent.
/// It exists to make an idea touchable. It is not evidence about language models.
final class ToyNet {
    let ni: Int, nh: Int, no: Int
    var w1: [Float], w2: [Float], b1: [Float], b2: [Float]
    private var h: [Float], y: [Float], dh: [Float]

    init(inputs: Int, hidden: Int, outputs: Int, seed: UInt64) {
        ni = inputs; nh = hidden; no = outputs
        var r = RNG(seed)
        let s1 = 1 / Float(inputs).squareRoot(), s2 = 0.3 / Float(hidden).squareRoot()
        w1 = (0..<(inputs * hidden)).map { _ in r.gauss() * s1 }
        w2 = (0..<(hidden * outputs)).map { _ in r.gauss() * s2 }
        b1 = [Float](repeating: 0, count: hidden); b2 = [Float](repeating: 0, count: outputs)
        h = b1; y = b2; dh = b1
    }

    @discardableResult
    func forward(_ x: [Float]) -> [Float] {
        for j in 0..<nh {
            var s = b1[j]; let o = j * ni
            for i in 0..<ni { s += w1[o + i] * x[i] }
            h[j] = tanh(s)
        }
        var top: Float = -1e9
        for k in 0..<no {
            var s = b2[k]; let o = k * nh
            for j in 0..<nh { s += w2[o + j] * h[j] }
            y[k] = s; top = max(top, s)
        }
        var z: Float = 0
        for k in 0..<no { y[k] = exp(y[k] - top); z += y[k] }
        for k in 0..<no { y[k] /= z }
        return y
    }
    var hidden: [Float] { h }

    /// One gradient step on one example towards a target distribution.
    func learn(_ x: [Float], _ t: [Float], _ lr: Float) {
        forward(x)
        for j in 0..<nh { dh[j] = 0 }
        for k in 0..<no {
            let e = y[k] - t[k]
            if abs(e) < 1e-5 { continue }
            let o = k * nh
            for j in 0..<nh { dh[j] += e * w2[o + j]; w2[o + j] -= lr * e * h[j] }
            b2[k] -= lr * e
        }
        for j in 0..<nh {
            let g = dh[j] * (1 - h[j] * h[j]) * lr
            if abs(g) < 1e-7 { continue }
            let o = j * ni
            for i in 0..<ni { w1[o + i] -= g * x[i] }
            b1[j] -= g
        }
    }
}

/// Two short lists of facts about overlapping subjects, for the blocked-versus-interleaved demonstration.
final class TwoLists {
    static let per = 8
    var net: ToyNet
    let x: [[Float]], y: [[Float]]
    private var r = RNG(11)
    private(set) var step = 0
    private(set) var confA: [Float] = [], confB: [Float] = []

    init() {
        let n = Self.per * 2
        var r = RNG(5)
        let shared = (0..<20).map { _ in r.gauss() * 1.05 }
        x = (0..<n).map { _ in (0..<20).map { shared[$0] + r.gauss() * 0.43 } }
        y = (0..<n).map { k in (0..<n).map { $0 == k ? 1 : 0 } }
        net = ToyNet(inputs: 20, hidden: 24, outputs: n, seed: 3)
        for _ in 0..<260 { epoch(Array(0..<Self.per), 0.10) }
        record()
    }
    private func epoch(_ ids: [Int], _ lr: Float) {
        var o = ids
        for i in stride(from: o.count - 1, to: 0, by: -1) { o.swapAt(i, r.i(i + 1)) }
        for i in o { net.learn(x[i], y[i], lr) }
    }
    func conf(_ range: Range<Int>) -> Float { range.reduce(Float(0)) { $0 + net.forward(x[$1])[$1] } / Float(range.count) }
    func record() { confA.append(conf(0..<Self.per)); confB.append(conf(Self.per..<Self.per * 2)) }
    /// focused = only the new list; interleaved = the new list mixed with the old one.
    func train(interleaved: Bool) {
        epoch(interleaved ? Array(0..<Self.per * 2) : Array(Self.per..<Self.per * 2), 0.05)
        step += 1; record()
    }
}

/// Thirty nights in miniature. Facts arrive in families, are trained once, and are then left alone or looked after.
struct NightsRun {
    struct Options: Equatable, Hashable {
        var step: Float = 1            // relative step size
        var rehearse = 0               // graduated facts replayed every night
        var contrast = false           // when a fact is trained, its family neighbours are trained beside it
        var anchors = 0                // self probes trained every night towards their original answers
        var resolve: Float = 0         // share of the distance to the starting weights given back each night
    }
    struct Result { var byNight: [Float]; var retention: [Float]; var drift: [Float]; var intrusions: Int; var family: Int; var misses: Int }
    static let nights = 30, perNight = 5, families = 10, selfN = 12

    static func run(_ o: Options, seed: UInt64 = 1, progress: ((Int, Float, Float) -> Void)? = nil) -> Result {
        var r = RNG(seed &* 97 &+ 13)
        let n = nights * perNight, dim = 40, hid = 72
        let shared = (0..<dim).map { _ in r.gauss() * 0.5 }
        let fam = (0..<families).map { _ in (0..<dim).map { _ in r.gauss() * 0.75 } }
        let family = (0..<n).map { $0 % families }
        let x = (0..<n).map { k in (0..<dim).map { shared[$0] + fam[family[k]][$0] + r.gauss() * 0.55 } }
        let selfDir = (0..<dim).map { _ in r.gauss() * 0.75 }
        let sx = (0..<selfN).map { _ in (0..<dim).map { shared[$0] + selfDir[$0] + r.gauss() * 0.7 } }
        let net = ToyNet(inputs: dim, hidden: hid, outputs: n + selfN, seed: seed &+ 40)
        func hot(_ k: Int) -> [Float] { var t = [Float](repeating: 0, count: n + selfN); t[k] = 1; return t }
        // the self is learned first, and measured from there
        for _ in 0..<220 { for s in 0..<selfN { net.learn(sx[s], hot(n + s), 0.08) } }
        let origin = sx.map { net.forward($0) }
        let start = (net.w1, net.w2, net.b1, net.b2)
        var ret: [Float] = [], drift: [Float] = []
        func recall(_ k: Int) -> Int { let y = net.forward(x[k]); var b = 0; for i in 1..<y.count where y[i] > y[b] { b = i }; return b }
        for night in 0..<nights {
            let fresh = Array((night * perNight)..<((night + 1) * perNight))
            var extra: [Int] = []
            if night > 0, o.rehearse > 0 { for _ in 0..<min(o.rehearse, night * perNight) { extra.append(r.i(night * perNight)) } }
            if o.contrast { for k in fresh { for q in stride(from: k - families, through: 0, by: -families).prefix(3) { extra.append(q) } } }
            for _ in 0..<26 {
                var rows = fresh + extra
                for i in stride(from: rows.count - 1, to: 0, by: -1) { rows.swapAt(i, r.i(i + 1)) }
                for k in rows { net.learn(x[k], hot(k), 0.075 * o.step) }
                for a in 0..<o.anchors { let s = (a + night) % selfN; net.learn(sx[s], origin[s], 0.075 * o.step) }
            }
            if o.resolve > 0 {
                let q = 1 - o.resolve
                for i in net.w1.indices { net.w1[i] = start.0[i] + (net.w1[i] - start.0[i]) * q }
                for i in net.w2.indices { net.w2[i] = start.1[i] + (net.w2[i] - start.1[i]) * q }
                for i in net.b1.indices { net.b1[i] = start.2[i] + (net.b1[i] - start.2[i]) * q }
                for i in net.b2.indices { net.b2[i] = start.3[i] + (net.b2[i] - start.3[i]) * q }
            }
            let seen = (night + 1) * perNight
            ret.append(Float((0..<seen).filter { recall($0) == $0 }.count) / Float(seen))
            var d: Float = 0
            for s in 0..<selfN {                                  // total variation from the original answers
                let y = net.forward(sx[s]); var t: Float = 0
                for i in y.indices { t += abs(y[i] - origin[s][i]) }; d += t / 2
            }
            drift.append(d / Float(selfN))
            progress?(night, ret.last!, drift.last!)
        }
        var by = [Float](repeating: 0, count: nights), intr = 0, same = 0, miss = 0
        for k in 0..<n {
            let a = recall(k)
            if a == k { by[k / perNight] += 1 / Float(perNight) } else { miss += 1; if a < n { intr += 1; if family[a] == family[k] { same += 1 } } }
        }
        return Result(byNight: by, retention: ret, drift: drift, intrusions: intr, family: same, misses: miss)
    }
}

func toyReport() {
    for inter in [false, true] {
        let t = TwoLists()
        for _ in 0..<200 { t.train(interleaved: inter) }
        func s(_ a: [Float]) -> String { [0, 10, 25, 50, 100, 200].map { String(format: "%.2f", a[$0]) }.joined(separator: " ") }
        print(inter ? "interleaved" : "focused    ", "A", s(t.confA), " B", s(t.confB))
    }
    var opts: [(String, NightsRun.Options)] = [("as measured", .init())]
    opts.append(("small step", .init(step: 0.4)))
    opts.append(("rehearse 10", .init(rehearse: 10))); opts.append(("rehearse 25", .init(rehearse: 25)))
    opts.append(("contrast", .init(contrast: true))); opts.append(("anchors 8", .init(anchors: 8)))
    opts.append(("resolve .1", .init(resolve: 0.1))); opts.append(("anchors+reh10", .init(rehearse: 10, anchors: 8)))
    opts.append(("a+r25+c", .init(rehearse: 25, contrast: true, anchors: 8)))
    opts.append(("a+r25+res", .init(rehearse: 25, anchors: 8, resolve: 0.05)))
    var lines = [String](repeating: "", count: opts.count)
    let lock = NSLock()
    DispatchQueue.concurrentPerform(iterations: opts.count) { i in
        let rs = (1...4).map { NightsRun.run(opts[i].1, seed: UInt64($0)) }
        let m = { (f: (NightsRun.Result) -> Float) in rs.reduce(0) { $0 + f($1) } / Float(rs.count) }
        let early = m { $0.byNight[0..<10].reduce(0, +) / 10 }, mid = m { $0.byNight[10..<20].reduce(0, +) / 10 }, late = m { $0.byNight[20..<30].reduce(0, +) / 10 }
        lock.lock()
        lines[i] = opts[i].0.padding(toLength: 16, withPad: " ", startingAt: 0) + String(format: "ret %.2f (min %.2f max %.2f)  by third %.2f %.2f %.2f  drift %.2f  miss %.0f intr %.0f same %.0f", m { $0.retention.last! }, rs.map { $0.retention.last! }.min()!, rs.map { $0.retention.last! }.max()!, early, mid, late, m { $0.drift.last! }, m { Float($0.misses) }, m { Float($0.intrusions) }, m { Float($0.family) })
        lock.unlock()
    }
    lines.forEach { print($0) }
}
