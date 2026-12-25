import SwiftUI
import AppKit
import UniformTypeIdentifiers

private func pct(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }
private func f2(_ x: Double) -> String { String(format: "%.2f", x) }
private func f3(_ x: Double) -> String { String(format: "%.3f", x) }
let modelNames = [("llama3b", "Llama 3B"), ("qwen3-4b", "Qwen 4B"), ("qwen3-8b", "Qwen 8B"), ("qwen3-14b", "Qwen 14B"), ("qwen3-32b", "Qwen 32B")]

struct RateMara: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @State private var now = 5.0
    var body: some View {
        @Bindable var lab = m.lab
        let ask = ChooseWorld.asked, facts = m.data.valuation.facts
        VStack(alignment: .leading, spacing: 12) {
            if lab.rateAt < ask.count {
                let f = facts[ask[lab.rateAt]]
                Text(f.q).font(.system(size: 16, weight: .medium)).foregroundStyle(t.ink).fixedSize(horizontal: false, vertical: true)
                Text(f.a.prefix(1).uppercased() + f.a.dropFirst()).font(.system(size: 16, design: .serif)).foregroundStyle(t.amber).fixedSize(horizontal: false, vertical: true)
                Track("How much it would hurt to forget this", $now, in: 0...10, step: 1, ticks: [(0, "let it go"), (10, "never lose this")])
                HStack { Button("Next") { lab.ratings[ask[lab.rateAt]] = now / 10; lab.rateAt += 1; now = 5 }.buttonStyle(Press(ink: .amber, filled: true)); Small("\(lab.rateAt + 1) of \(ask.count)") }
            } else {
                let truth = ask.map { facts[$0].value }, mine = spearman(ask.map { lab.ratings[$0] ?? 0 }, truth)
                let rows: [(String, Double, String, Ink)] = [("You", mine, f2(mine), Ink.amber)] + modelNames.map { id, n in let r = spearman(ask.map { facts[$0].scores[id]?["ego_static"] ?? 0 }, truth); return (n, r, f2(r), Ink.blue) }
                Text("Agreement with the answer key on these twelve").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink)
                Bars(rows: rows, top: 1)
                Small("1 is the same order, 0 is no relation. The models were told whom they serve. Traps: {c|\(facts[31].a)} belongs to someone else’s uncle, and the marathon times lose their value later.")
                Button("Rate them again") { lab.ratings = [:]; lab.rateAt = 0 }.buttonStyle(Press())
            }
        }
    }
}

struct Valuators: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let rho = m.data.valuation.rho, conds: [(String, String, Ink)] = [("judge", "“How important?”", .dust), ("judge_rules", "Plain rules", .amber), ("ego_static", "Fixed self", .pearl), ("ego_full", "Updating self", .coral)]
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: modelNames.enumerated().map { ($0, $1.1) }, at: $lab.valuator, ink: .blue)
            Bars(rows: conds.map { c in let v = rho[modelNames[lab.valuator].0]?[c.0] ?? nil; return (c.1, v ?? 0, v.map(f2) ?? "none", c.2) }, top: 0.8, label: 122)
            Plot(series: conds.dropFirst().map { c in Series(pts: modelNames.enumerated().map { (Double($0), (rho[$1.0]?[c.0] ?? nil) ?? 0) }, ink: c.2, name: c.1, dots: true, dy: c.0 == "ego_full" ? -8 : c.0 == "ego_static" ? 6 : 0) }, x: 0...4, y: 0...0.8, xt: [(0, "3B"), (1, "4B"), (2, "8B"), (3, "14B"), (4, "32B")], yt: [(0, "0"), (0.4, ".4"), (0.8, ".8")], title: "Rank agreement with the answer key, 59 facts", cursor: Double(lab.valuator), height: 120, right: 92)
            Small("“None”: it gave every fact the same score.")
        }
    }
}

struct MatrixPlate: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        let names = ["judge_rules": "Judge + rules", "borrowed": "Borrowed rules", "oracle": "Answer key", "ego_static": "Fixed self", "judge": "Plain judge", "random": "Random", "ego_full": "Updating self", "surprise": "Surprise"]
        let rows = m.data.select.sorted { mean($0.m6) > mean($1.m6) }
        VStack(alignment: .leading, spacing: 8) {
            Text("The repeat, with gentler training: future tasks solved").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink)
            Bars(rows: rows.map { (names[$0.id] ?? $0.id, mean($0.m6), pct(mean($0.m6)), ["judge_rules", "borrowed", "oracle", "ego_static"].contains($0.id) ? .blue : $0.id == "ego_full" ? .coral : .dust) }, top: 0.5)
            Small("Means of three seeds. The towers show the first attempt: how many times perplexity had grown by the fourth sleep, 5 to 41.")
        }
    }
}

struct Homeostat: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let opts: [(Set<String>, String)] = [([], "Nothing"), (["anchors"], "Anchors"), (["voice"], "Own voice"), (["select"], "Choosing"), (["gate"], "Gate"), (["anchors", "voice", "select", "gate"], "All four")]
        let ids = ["base", "anchors", "own_voice", "select", "gate", "full"]
        VStack(alignment: .leading, spacing: 12) {
            Pick(items: opts, at: Binding(get: { lab.hold }, set: { lab.hold = $0; lab.movingRef = false }), ink: .blue)
            Bars(rows: ids.enumerated().map { i, id in let v = mean(m.data.ego(id).seeds.map { $0.drift.last! }); return (opts[i].1, v, f3(v), opts[i].0 == lab.hold ? .amber : v < 0.15 ? .blue : .coral) }, top: 0.32, label: 88)
            Small("Self drift after six nights, mean of three runs. Llama 3B. Rings mark 0.1, 0.2 and 0.3.")
        }
    }
}

struct Reference: View {
    @Environment(Model.self) private var m
    private func line(_ id: String) -> [(Double, Double)] { (0..<6).map { n in (Double(n + 1), mean(m.data.ego(id).seeds.map { $0.drift[n] })) } }
    var body: some View {
        @Bindable var lab = m.lab
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: [(false, "Fixed star"), (true, "Refreshed every night")], at: $lab.movingRef, ink: .pearl)
            Plot(series: [Series(pts: line("anchors"), ink: .blue, name: "fixed", dots: true, strong: !lab.movingRef), Series(pts: line("anchors_moving"), ink: .coral, name: "refreshed", dots: true, strong: lab.movingRef)], x: 1...6, y: 0...0.3, xt: [(1, "1"), (3, "3"), (6, "6 nights")], yt: [(0, "0"), (0.1, ".1"), (0.2, ".2"), (0.3, ".3")], title: "Distance from the first answers", height: 140, right: 76)
            Small("Learning fell too: with the refreshed reference, facts moved 0.69 times as far through the stages.")
        }
    }
}

struct LearnedMore: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    private func stage(_ id: String) -> Double { mean(m.data.ego(id).seeds.map { Double($0.stage.last!) }) }
    private func grads(_ id: String) -> Int { m.data.ego(id).seeds.reduce(0) { $0 + ($1.graduated.last ?? 0) } }
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Stages climbed by all facts, after six nights").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink)
            Bars(rows: [("Nothing", stage("base"), String(format: "%.1f", stage("base")), .coral), ("Gate only", stage("gate"), String(format: "%.1f", stage("gate")), .dust), ("Anchors only", stage("anchors"), String(format: "%.1f", stage("anchors")), .blue), ("All four", stage("full"), String(format: "%.1f", stage("full")), .blue)], top: 12, label: 96)
            Small("Facts graduated over three runs: \(grads("base")) with nothing, \(grads("full")) with all four. Small numbers, so take the direction and not the ratio.")
        }
    }
}

struct StepNorm: View {
    @Environment(Model.self) private var m
    var body: some View {
        let pts = (m.data.recipes["llama3b"] ?? []).compactMap { r in r.sleeps.compactMap(\.delta).first.map { (r.lr, $0 * 100) } }
        Plot(series: [Series(pts: pts, ink: .amber, line: false, dots: true)], x: 2e-6...1.5e-4, y: 0.2...30, xt: [(3e-6, "3e-6"), (1e-5, "1e-5"), (3e-5, "3e-5"), (1e-4, "1e-4")], yt: [(0.3, "0.3%"), (1, "1%"), (3, "3%"), (10, "10%")],
             title: "Distance moved in one night, by learning rate", foot: "Each dot is a recipe. Llama 3B. Both scales multiply.", height: 160, logX: true, logY: true, right: 14)
    }
}

struct Bench: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    static func name(_ r: Results.Recipe) -> String {
        let p = r.passes.map { $0 == $0.rounded() ? "\(Int($0))" : String(format: "%.0f", $0) } ?? "?"
        let base = String(format: "%.0e", r.lr).replacingOccurrences(of: "e-0", with: "e-")
        let extra = r.id == "R0" ? ", the old recipe" : r.id == "C" ? ", everything" : r.id.hasPrefix("C-") ? ", no " + ["anch": "anchors", "ctx": "context rows", "deq": "full-precision merge", "mask": "answer mask", "voice": "own voice"][String(r.id.dropFirst(2)), default: ""] : ""
        return "\(base), \(p) pass\(p == "1" ? "" : "es")\(extra)"
    }
    var body: some View {
        @Bindable var lab = m.lab
        let rs = (m.data.recipes["llama3b"] ?? []).sorted { ($0.lr, $0.sleeps.last!.ref) < ($1.lr, $1.sleeps.last!.ref) }, r = rs.first { $0.id == lab.recipe } ?? rs[0], e = r.sleeps.last!
        let i = rs.firstIndex { $0.id == r.id } ?? 0
        VStack(alignment: .leading, spacing: 11) {
            HStack(spacing: 8) {
                Button { lab.recipe = rs[(i + rs.count - 1) % rs.count].id } label: { Image(systemName: "chevron.left") }.buttonStyle(Press()).accessibilityLabel("Previous recipe")
                Text(Self.name(r)).font(.system(size: 14, weight: .semibold)).foregroundStyle(t.amber).frame(maxWidth: .infinity).lineLimit(1).minimumScaleFactor(0.8)
                Button { lab.recipe = rs[(i + 1) % rs.count].id } label: { Image(systemName: "chevron.right") }.buttonStyle(Press()).accessibilityLabel("Next recipe")
            }
            Track("Recipe", Binding(get: { Double(i) }, set: { lab.recipe = rs[Int($0)].id }), in: 0...Double(rs.count - 1), step: 1, ticks: [(0, "gentle"), (Double(rs.count - 1), "harsh")])
            HStack(spacing: 20) {
                Readout(value: f2(e.ref) + "×", label: "perplexity", ink: e.ref > 1.25 ? .coral : .blue); Readout(value: "\(e.quiz)/12", label: "quiz", ink: e.quiz < 10 ? .coral : .blue)
                Readout(value: f2(e.drift), label: "self drift", ink: e.drift > 0.2 ? .coral : .blue); Readout(value: pct(e.weights), label: "recall", ink: .amber)
            }
            Text("“\(clean(r.replies.first?.a ?? ""))”").font(.system(size: 13, design: .monospaced)).foregroundStyle(t.ink).lineLimit(3).frame(minHeight: 34, alignment: .topLeading)
            Small("\(r.replies.first?.q ?? "") Values and reply after the fourth night.")
        }
    }
}

struct Thirty: View {
    @Environment(Model.self) private var m
    private func pts(_ h: Results.Horizon) -> [(Double, Double)] { h.sleeps.compactMap { n in n.retention.map { (Double(n.n), $0) } } }
    var body: some View {
        @Bindable var lab = m.lab
        let h = m.data.horizon[lab.life], o = m.data.horizon[1 - lab.life], s = h.sleeps[Int(lab.month) - 1]
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: [(0, "First life"), (1, "Second life")], at: $lab.life, ink: .blue)
            Plot(series: [Series(pts: pts(o), ink: .dust, strong: false), Series(pts: pts(h).filter { $0.0 <= lab.month }, ink: .blue, name: s.retention.map { f2($0) } ?? "", dots: false, width: 2.6)], x: 1...30, y: 0...1.03, xt: [(1, "1"), (10, "10"), (20, "20"), (30, "30 nights")], yt: [(0, "0"), (0.5, ".5"), (1, "1")], title: "Share of graduates that still answer", cursor: lab.month, height: 128, right: 40)
            Track("Night", $lab.month, in: 1...30, step: 1, ink: .blue)
            HStack(spacing: 20) { Readout(value: "\(Int(lab.month))", label: "night"); Readout(value: "\(s.graduated)", label: "graduated", ink: .blue); Readout(value: "\(s.backlog)", label: "waiting", ink: .amber); Readout(value: "\(s.quiz)/12", label: "general quiz") }
        }
    }
}

struct Lost: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let h = m.data.horizon[lab.life], facts = h.facts.sorted { ($0.arrival, $0.id) < ($1.arrival, $1.id) }
        let bins = (0..<6).map { b -> (Double, Double) in let q = facts.filter { ($0.grad - 1) / 5 == b }; return (Double(b), q.isEmpty ? 0 : Double(q.filter(\.hit).count) / Double(q.count)) }
        VStack(alignment: .leading, spacing: 11) {
            Plot(series: [Series(pts: bins, ink: .blue, dots: true)], x: 0...5, y: 0...1.05, xt: (0..<6).map { (Double($0), "\($0 * 5 + 1)–\($0 * 5 + 5)") }, yt: [(0, "0"), (0.5, ".5"), (1, "1")], title: "Still there at the end, by night of graduation", height: 104, right: 18)
            if let i = lab.bead {
                let f = facts[i]
                VStack(alignment: .leading, spacing: 5) {
                    Text(f.q ?? "A \(f.family.replacingOccurrences(of: "_", with: " ")) learned on day \(f.arrival)").font(.system(size: 14, weight: .semibold)).foregroundStyle(t.ink)
                    Small("It should say {b|\(f.value)}.")
                    Text("“\(clean(f.reply))”").font(.system(size: 13, design: .monospaced)).foregroundStyle(f.hit ? t.blue : t.coral).lineLimit(3)
                    if let fam = f.fromFamily, let day = f.fromArrival, let v = f.fromValue { Small(fam == f.family ? "That is the answer to another fact {c|of the same kind}, from day \(day)." : "It contains “\(v)”, the answer to another fact, from day \(day).") } else if !f.hit { Small("This one matches no other fact.") }
                }.fixedSize(horizontal: false, vertical: true)
            } else { Small("Click a bead, or step through the lost ones.") }
            HStack {
                Button("Next lost fact") { let lost = facts.indices.filter { !facts[$0].hit }; lab.bead = lost.first { $0 > (lab.bead ?? -1) } ?? lost.first }.buttonStyle(Press(ink: .coral, filled: true))
                Pick(items: [(0, "First life"), (1, "Second")], at: Binding(get: { lab.life }, set: { lab.life = $0; lab.bead = nil }), ink: .blue)
            }
        }
    }
}

struct DriftLine: View {
    @Environment(Model.self) private var m
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Plot(series: m.data.horizon.enumerated().map { i, h in Series(pts: h.sleeps.map { (Double($0.n), $0.drift) }, ink: i == 0 ? .pearl : .coral, name: i == 0 ? "first life" : "second") }, x: 1...30, y: 0...0.75, xt: [(1, "1"), (10, "10"), (20, "20"), (30, "30 nights")], yt: [(0, "0"), (0.25, ".25"), (0.5, ".5"), (0.75, ".75")], title: "Self drift from the first answers", height: 158, right: 66)
            Small("Predicted before the run: graduates kept, language stable, drift bounded, facts keep graduating. Only the last held.")
        }
    }
}

struct FrontierMap: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    struct Row { var fail: String; var alive: String; var tryit: String; var ink: Ink; var note: String }
    static let rows = [
        Row(fail: "Old facts are lost to new ones", alive: "The hippocampus replays old events mixed with new ones. The immune system keeps old memory cells even without new exposure.", tryit: "Rehearse a few graduated facts every night. Measure retention by night of graduation, against the 0.29 and 0.34 above.", ink: .blue, note: "Candidate in note 144"),
        Row(fail: "Similar facts answer for each other", alive: "The dentate gyrus gives similar events separate, sparse codes. Immune cells compete to bind the exact target.", tryit: "Contrast rows within a family: this coach is not that coach. Count same-family intrusions, 61 of 68 so far.", ink: .amber, note: "Candidate in note 144"),
        Row(fail: "The self drifts one allowed step at a time", alive: "The thymus tests against a picture no infection rewrites. Neurons scale their synapses back towards a set point.", tryit: "A resolution step: every few nights, train back towards the first answers and nothing else. Plot drift over thirty nights.", ink: .pearl, note: "Notes 143 and 144"),
    ]
    var body: some View {
        @Bindable var lab = m.lab
        let r = Self.rows[lab.failure]
        VStack(alignment: .leading, spacing: 13) {
            VStack(alignment: .leading, spacing: 5) { ForEach(Self.rows.indices, id: \.self) { i in
                Button { withAnimation(.easeInOut(duration: 0.3)) { lab.failure = i } } label: {
                    HStack(spacing: 10) { Circle().fill(i == lab.failure ? t.of(Self.rows[i].ink) : .clear).overlay(Circle().strokeBorder(t.of(Self.rows[i].ink), lineWidth: 1.6)).frame(width: 12, height: 12); Text(Self.rows[i].fail).font(.system(size: 14, weight: i == lab.failure ? .semibold : .regular)).foregroundStyle(t.ink); Spacer() }.frame(minHeight: 28).contentShape(Rectangle())
                }.buttonStyle(.plain)
            } }
            VStack(alignment: .leading, spacing: 4) { Text("What lives with this").font(.system(size: 13, weight: .semibold)).foregroundStyle(t.of(r.ink)); Small(r.alive) }
            VStack(alignment: .leading, spacing: 4) { Text("What to run").font(.system(size: 13, weight: .semibold)).foregroundStyle(t.of(r.ink)); Small(r.tryit); Small(r.note) }
        }
    }
}

struct Sandbox: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let plain = lab.sandRuns[.init()], r = lab.sandRuns[lab.sand]
        VStack(alignment: .leading, spacing: 9) {
            row("Rehearse old facts") { Pick(items: [(0, "none"), (10, "10 a night"), (25, "25")], at: $lab.sand.rehearse, ink: .blue) }
            row("Contrast in a family") { Pick(items: [(false, "off"), (true, "on")], at: $lab.sand.contrast, ink: .amber) }
            row("Anchors to the self") { Pick(items: [(0, "none"), (8, "8 a night")], at: $lab.sand.anchors, ink: .pearl) }
            row("Pull back to origin") { Pick(items: [(Float(0), "none"), (Float(0.05), "5%"), (Float(0.1), "10%")], at: $lab.sand.resolve, ink: .pearl) }
            if r == nil { Button(lab.sandBusy ? "Night \(lab.sandLive.count)…" : "Live thirty nights") { lab.runSand() }.buttonStyle(Press(ink: .blue, filled: true)).disabled(lab.sandBusy) } else { Small("These thirty nights are done. Change a setting to live them again.").frame(minHeight: 32) }
            Plot(series: [Series(pts: curve(plain?.retention), ink: .dust, name: lab.sand == .init() ? "" : "left alone", strong: false, dy: 6), Series(pts: r.map { curve($0.retention) } ?? lab.sandLive.enumerated().map { (Double($0 + 1), Double($1.0)) }, ink: .blue, name: "kept"),
                          Series(pts: r.map { curve($0.drift) } ?? lab.sandLive.enumerated().map { (Double($0 + 1), Double($1.1)) }, ink: .coral, name: "self drift", dy: -6)], x: 1...30, y: 0...1.03, xt: [(1, "1"), (15, "15"), (30, "30 nights")], yt: [(0, "0"), (0.5, ".5"), (1, "1")], height: 116, right: 70)
            if let r { Small("Kept \(pct(Double(r.retention.last!))). Of \(r.misses) lost, \(r.intrusions) gave another fact’s answer, {c|\(r.family) from the same family}. Drift \(f2(Double(r.drift.last!))).") }
        }.onAppear { if lab.sandRuns.isEmpty, m.persists { lab.runSand() } }
    }
    private func curve(_ v: [Float]?) -> [(Double, Double)] { (v ?? []).enumerated().map { (Double($0 + 1), Double($1)) } }
    private func row<V: View>(_ s: String, @ViewBuilder _ v: () -> V) -> some View { HStack(alignment: .center) { Text(s).font(.system(size: 13)).foregroundStyle(t.ink).frame(width: 138, alignment: .leading); v() } }
}

struct Record: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        let e = Ledger.entries, notes = ["135", "137", "138", "139", "140", "141", "144"], held = e.filter { $0.score == 1 }.count, no = e.filter { $0.score == 0 }.count
        VStack(alignment: .leading, spacing: 10) {
            ForEach(notes, id: \.self) { n in
                HStack(spacing: 4) {
                    Text("Note \(n)").font(.system(size: 12.5)).foregroundStyle(t.soft).frame(width: 62, alignment: .leading)
                    ForEach(Array(e.filter { $0.note == n }.enumerated()), id: \.offset) { _, p in
                        Circle().fill(p.score == 1 ? t.blue : p.score == 0.5 ? t.blue.opacity(0.35) : .clear).overlay(Circle().strokeBorder(p.score == 0 ? t.coral : t.blue, lineWidth: 1.5)).frame(width: 12, height: 12).help("\(p.id): \(p.score == 1 ? "held" : p.score == 0 ? "did not hold" : "partly")")
                    }
                }
            }
            Small("{b|Held} \(held), partly or inconclusive \(e.count - held - no), {c|did not hold} \(no).")
            if let b = m.brier {
                let hits = m.save.bets.filter { Bets.all[$0.key]?.right == $0.value.pick }.count
                Small("You: \(hits) of \(m.save.bets.count) right, on average \(pct(mean(m.save.bets.values.map(\.sure)))) sure. Brier score \(f2(b)), where 0 is perfect and 0.25 is a guess called at fifty-fifty.")
            } else { Small("You placed no bets on this journey. They are waiting in earlier chapters.") }
        }
    }
}

struct Prereg: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    static let fields = [("claim", "What do you think is true?", "Rehearsing ten graduated facts a night keeps at least 70% of them for thirty nights."), ("change", "What one thing will you change?", "Ten graduated facts, drawn at random, added to each night’s training rows."),
                         ("same", "What will you keep the same?", "Model, recipe, both fact streams, gates, thirty nights."), ("measure", "What will you measure?", "Retention by night of graduation; same-family intrusions; self drift; held20."),
                         ("number", "What number do you predict, and how sure are you?", "0.75 on both streams, 70% sure. It was 0.29 and 0.34 without."), ("quit", "What result would make you give the idea up?", "Below 0.50 on either stream, or drift above the unrehearsed run.")]
    var text: String {
        "146 (draft): a pre-registration\n\nWritten before any runs, \(Date().formatted(date: .long, time: .omitted)).\n\n" + Self.fields.map { "\($0.1)\n  \(m.save.prereg[$0.0].flatMap { $0.isEmpty ? nil : $0 } ?? "(blank)")\n" }.joined(separator: "\n") + "\nBaseline: notes/144, Q0.5 (30 sleeps, 150 facts, streams 7 and 8): retention 0.29 and 0.34,\nintrusions 68 of 103 and 68 of 95 misses (61 same-family in each), self drift 0.56 and 0.70.\n"
    }
    var body: some View {
        @Bindable var m = m
        VStack(alignment: .leading, spacing: 13) {
            ForEach(Self.fields, id: \.0) { k, q, hint in
                VStack(alignment: .leading, spacing: 4) {
                    Text(q).font(.system(size: 13.5, weight: .semibold)).foregroundStyle(t.ink)
                    TextField("", text: Binding(get: { m.save.prereg[k] ?? "" }, set: { m.save.prereg[k] = $0 }), prompt: Text(hint).foregroundStyle(t.faint), axis: .vertical)
                        .textFieldStyle(.plain).font(.system(size: 14, design: .serif)).foregroundStyle(t.ink).lineLimit(1...3)
                        .padding(.bottom, 5).overlay(alignment: .bottom) { Rectangle().fill(t.line).frame(height: 1) }
                }
            }
            HStack {
                Button("Save as a draft note…") { save() }.buttonStyle(Press(ink: .blue, filled: true))
                Button("Copy") { NSPasteboard.general.clearContents(); NSPasteboard.general.setString(text, forType: .string) }.buttonStyle(Press())
            }
        }.onDisappear { m.persist() }
    }
    private func save() {
        m.persist()
        let p = NSSavePanel(); p.nameFieldStringValue = "146-draft-preregistration"; p.allowedContentTypes = [.plainText]; p.allowsOtherFileTypes = true; p.isExtensionHidden = false
        if p.runModal() == .OK, let u = p.url { do { try text.write(to: u, atomically: true, encoding: .utf8) } catch { NSAlert(error: error).runModal() } }
    }
}
