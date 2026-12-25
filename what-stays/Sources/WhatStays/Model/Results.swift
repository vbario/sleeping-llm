import Foundation

/// Everything measured, as tools/build_data.py wrote it.
struct Results: Decodable {
    struct Person: Decodable { var name: String, city: String }
    struct Inject: Decodable { var n: Int, recall: Double, degraded: Int, ppl: Double }
    struct Cycle: Decodable { var recall: Double, degraded: Int, names: [String], refreshed: Int, pruned: Int, ppl: Double }
    struct InjectB: Decodable { var n: Int, recall: Double, names: [String] }
    struct Memit: Decodable { var basePPL: Double, inject: [Inject], injectDegraded: [String], sleepA: [Cycle], injectB: InjectB, sleepB: [Cycle] }
    struct Grad: Decodable { struct C: Decodable { var chat: Double, raw: Double, ppl: Double }; var facts: Int, cycles: [C] }
    struct Ego: Decodable {
        struct Seed: Decodable { var seed: Int, drift: [Double], families: [[String: Double]], stage: [Int], graduated: [Int], status: [String], bleed: [Double?], ppl: [Double?] }
        var id: String, seeds: [Seed]
    }
    struct Recipe: Decodable {
        struct Night: Decodable { var ref: Double, held: Double, drift: Double, gate: Bool, weights: Double, prompt: Double, quiz: Int, delta: Double? }
        struct Reply: Decodable { var q: String, a: String, hit: Bool }
        var id: String, lr: Double, passes: Double?, sleeps: [Night], replies: [Reply]
    }
    struct Horizon: Decodable {
        struct Night: Decodable { var n: Int, graduated: Int, backlog: Int, retention: Double?, paraphrase: Double?, drift: Double, families: [String: Double], ref: Double, held20: Double, quiz: Int }
        struct Fact: Decodable { var id: String, family: String, arrival: Int, grad: Int, hit: Bool, value: String, reply: String, from: String?, q: String?, fromFamily: String?, fromArrival: Int?, fromValue: String? }
        var stream: Int, sleeps: [Night], facts: [Fact], misses: Int, intrusions: Int, sameFamily: Int, fromRetained: Int
    }
    struct Valuation: Decodable {
        struct Fact: Decodable { var session: Int, q: String, a: String, value: Double, scores: [String: [String: Double]] }
        var facts: [Fact], rho: [String: [String: Double?]]
    }
    struct Matrix: Decodable { struct Cell: Decodable { var seed: Int, m6: Double, x: [Double] }; var id: String, cells: [Cell] }
    struct Select: Decodable { var id: String, m6: [Double], ppl: [Double], kept: [Int] }
    struct QA: Decodable { var q: String, a: String }

    var pool: [Person], memit: [String: Memit], graduated: [Grad], ego: [Ego], recipes: [String: [Recipe]], horizon: [Horizon]
    var valuation: Valuation, matrix: [Matrix], select: [Select], collapsed: [QA]

    static func load() throws -> Results { try JSONDecoder().decode(Results.self, from: Data(contentsOf: Bundled.url("results.json"))) }
    func ego(_ id: String) -> Ego { ego.first { $0.id == id }! }
}

struct Source: Decodable { struct More: Decodable { var cite: String, url: String }; var id: String, verdict: String, say: String, caveat: String, cite: String, url: String; var more: [More]? }

func mean(_ x: [Double]) -> Double { x.isEmpty ? 0 : x.reduce(0, +) / Double(x.count) }

/// Spearman’s rank correlation with ties averaged, as in the project’s analysis.
func spearman(_ a: [Double], _ b: [Double]) -> Double {
    func ranks(_ v: [Double]) -> [Double] {
        let o = v.indices.sorted { v[$0] < v[$1] }
        var r = [Double](repeating: 0, count: v.count), i = 0
        while i < o.count {
            var j = i
            while j + 1 < o.count && v[o[j + 1]] == v[o[i]] { j += 1 }
            for k in i...j { r[o[k]] = Double(i + j) / 2 }
            i = j + 1
        }
        return r
    }
    let x = ranks(a), y = ranks(b), mx = mean(x), my = mean(y)
    var sxy = 0.0, sxx = 0.0, syy = 0.0
    for i in x.indices { sxy += (x[i] - mx) * (y[i] - my); sxx += (x[i] - mx) * (x[i] - mx); syy += (y[i] - my) * (y[i] - my) }
    return sxx * syy > 0 ? sxy / (sxx * syy).squareRoot() : 0
}
