import SwiftUI

private func pct(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }
private func f1(_ x: Double) -> String { String(format: "%.1f", x) }
private func f2(_ x: Double) -> String { String(format: "%.2f", x) }

struct Restart: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        VStack(alignment: .leading, spacing: 9) {
            if !lab.restarted {
                ForEach(lab.typed, id: \.self) { s in Text(s).font(.system(size: 14)).foregroundStyle(t.ink).padding(.horizontal, 12).padding(.vertical, 6).background(RoundedRectangle(cornerRadius: 12).fill(t.amber.opacity(0.20))) }
                Small("“What is my sister’s name?”  →  {a|“Zara.”}")
                Button("Quit and reopen") { withAnimation(.easeInOut(duration: 0.5)) { lab.restarted = true; lab.restartAge = 0 } }.buttonStyle(Press(ink: .amber, filled: true))
            } else {
                Small("“What is my sister’s name?”  →  {c|“I don’t have any information about your sister.”}")
                HStack(spacing: 26) { Readout(value: "3", label: "messages lost", ink: .coral); Readout(value: "0", label: "weights changed, of 3.2 billion", ink: .blue) }
                Button("Tell it again") { withAnimation { lab.restarted = false } }.buttonStyle(Press())
            }
        }
    }
}

struct Mapping: View {
    @Environment(\.tone) private var t
    private let rows: [(String, String, Ink)] = [("Hippocampus: fast, small", "Facts in the prompt", .amber), ("Cortex: slow, vast", "The weights", .blue), ("Sleep and replay", "Training while offline", .pearl), ("Interference between memories", "Overwriting, bleed, crowding", .coral), ("Body’s own reference", "Anchors to its first answers", .pearl)]
    var body: some View {
        VStack(spacing: 0) {
            ForEach(rows, id: \.0) { r in
                HStack { Text(r.0).font(.system(size: 13, design: .serif)).frame(maxWidth: .infinity, alignment: .leading); Text(r.1).font(.system(size: 13, weight: .medium)).foregroundStyle(t.of(r.2)).frame(maxWidth: .infinity, alignment: .leading) }
                    .foregroundStyle(t.ink).padding(.vertical, 7).overlay(alignment: .bottom) { Rectangle().fill(t.line).frame(height: 1) }
            }
        }
    }
}

struct RateDial: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: Lab.rates.enumerated().map { ($0, $1.label) }, at: $lab.rate, ink: .amber)
            Button("Sleep at \(Lab.rates[lab.rate].label)") { lab.rateRun = lab.rate; lab.rateAge = 0; m.stage.go("sleep", beat: m.beat, model: m) }.buttonStyle(Press(ink: .amber, filled: true))
            if lab.rateRun >= 0 {
                let r = Lab.rates[lab.rateRun], bad = lab.rateRun >= 2
                VStack(alignment: .leading, spacing: 6) {
                    Text("\(r.out): \(r.verdict)").font(.system(size: 14, weight: .semibold)).foregroundStyle(bad ? t.coral : lab.rateRun == 1 ? t.blue : t.soft)
                    Text(r.sample).font(.system(size: 13.5, design: .monospaced)).foregroundStyle(t.ink).lineLimit(2)
                }
            }
            Small("Outcomes as recorded in notes 12 to 37; the wording of the replies is illustrative. The path of the ball is a sketch.")
        }
    }
}

struct ScalpelPlate: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let run = m.data.memit["b8_14"]!, now = run.inject[lab.people - 1]
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Button("Add the next person") { lab.people = min(lab.people + 1, 14); m.sound?.chime(lab.people == 14 ? 220 : 440 + 20 * Float(lab.people)) }.buttonStyle(Press(ink: .amber, filled: true)).disabled(lab.people >= 14)
                Button("Start over") { lab.people = 1 }.buttonStyle(Press())
            }
            HStack(spacing: 26) {
                Readout(value: "\(lab.people)", label: "people taught", ink: .amber); Readout(value: f2(now.recall), label: "recalled", ink: now.recall < 0.7 && lab.people > 5 ? .coral : .blue); Readout(value: f2(now.ppl), label: "perplexity")
            }
            Plot(series: [Series(pts: run.inject.prefix(lab.people).map { (Double($0.n), $0.recall) }, ink: .blue, dots: true)], x: 1...14, y: 0...1.05, xt: [(1, "1"), (7, "7"), (14, "14 people")], yt: [(0, "0"), (0.5, ".5"), (1, "1")], height: 112, right: 26)
            Small(lab.people < 14 ? "Newest: \(m.data.pool[lab.people - 1].name), who lives in \(m.data.pool[lab.people - 1].city)." : "{c|\(m.data.pool[13].name)} went in, and \(run.injectDegraded.count - 1) others went out. Same order in every run, so this repeats, but 14 is not a universal limit.")
        }
    }
}

struct ScalpelSleep: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let run = m.data.memit[lab.thirty ? "b8_30" : "b8_14"]!, c = lab.cycle, all = [(0.0, run.inject.last!.recall)] + run.sleepA.enumerated().map { (Double($0 + 1), $1.recall) }
        VStack(alignment: .leading, spacing: 10) {
            Pick(items: [(false, "14 people"), (true, "30 people")], at: Binding(get: { lab.thirty }, set: { lab.thirty = $0; lab.cycle = 0 }), ink: .blue)
            HStack {
                Button("Sleep once more") { lab.cycle = min(c + 1, run.sleepA.count) }.buttonStyle(Press(ink: .blue, filled: true)).disabled(c >= run.sleepA.count)
                Button("Back to the evening") { lab.cycle = 0 }.buttonStyle(Press())
            }
            Plot(series: [Series(pts: Array(all.prefix(c + 1)), ink: .blue, dots: true)], x: 0...Double(run.sleepA.count), y: 0...1.05, xt: [(0, "evening")] + (1...run.sleepA.count).map { (Double($0), "sleep \($0)") }, yt: [(0, "0"), (0.5, ".5"), (1, "1")], title: "Recall", height: 118, right: 30)
            Small(c == 0 ? "\(run.injectDegraded.count) people are lost." : { let s = run.sleepA[c - 1]; return s.degraded == 0 ? "{b|Everyone is back.} \(s.refreshed) rewritten tonight." : "\(s.refreshed) rewritten tonight, {c|\(s.degraded) still or newly lost}: \(s.names.prefix(6).joined(separator: ", "))\(s.names.count > 6 ? "…" : ".")" }())
        }
    }
}

struct Spiral: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let run = m.data.memit["b8_30"]!, rec = [(0.0, run.injectB.recall)] + run.sleepB.enumerated().map { (Double($0 + 1), $1.recall) }
        let ppl = run.sleepB.enumerated().map { (Double($0 + 1), $1.ppl / 10) }, eye = m.beat == 4
        VStack(alignment: .leading, spacing: 10) {
            Plot(series: [Series(pts: rec, ink: .coral, name: "recall", strong: !eye), Series(pts: ppl, ink: .pearl, name: "perplexity", dash: true, strong: eye)], x: 0...10, y: 0...1.05, xt: [(0, "0"), (5, "5"), (10, "10 sleeps")], yt: [(0, "0"), (0.5, ".5"), (1, "1")], title: "35 people, at most 50 edits", cursor: Double(lab.spiral), height: 140, right: 78)
            Track("Sleep number", Binding(get: { Double(lab.spiral) }, set: { lab.spiral = Int($0) }), in: 0...10, step: 1, ink: .coral)
            Small(eye ? "Perplexity is drawn at a tenth of its value: \(f2(run.sleepB.map(\.ppl).min()!)) to \(f2(run.sleepB.map(\.ppl).max()!)) over the ten sleeps." : lab.spiral == 0 ? "After five new people. Drag to run the nights." : { let s = run.sleepB[lab.spiral - 1]; return "Sleep \(lab.spiral): \(s.refreshed) rewritten, {c|\(s.pruned) deleted to stay under the cap}, \(s.degraded) lost." }())
        }
    }
}

struct TwoDoorsPlate: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let i = lab.doorNight, ppl = [6.53, 11.52, 13.33][i], raw = [5, 8, 9][i], chat = [0, 20, 20][i]
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: [(0, "After editing"), (1, "After one sleep"), (2, "After two")], at: $lab.doorNight, ink: .blue)
            Bars(rows: [("Finish the sentence", Double(raw), "\(raw)/20", .amber), ("Asked in chat", Double(chat), "\(chat)/20", .blue), ("Perplexity", ppl, f1(ppl), .coral)], top: 20, label: 138)
            Small("Perplexity was 6.49 before anything was taught. Lower is better. One run, 8 billion weights.")
        }
    }
}

struct Tax: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            Bars(rows: [("3 billion", 0.47, "47%", .amber), ("8 billion", 0.37, "37%", .amber), ("70 billion", 0, "0%", .coral)], top: 1)
            Small("Best setting found at each size, 15 questions, one run each. A summary of the chat was still in the prompt: 8B models whose training was rejected scored 23 to 30% from that alone. So trust the refusals at 70B more than the gap between 3B and 8B.")
        }
    }
}

struct Dissolve: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 0) {
                ForEach(Array([(1.0, "1"), (0.5, "½"), (0.1, "0.1"), (0.0, "0")].enumerated()), id: \.offset) { i, s in
                    VStack(spacing: 5) {
                        ZStack { Circle().fill(t.blue.opacity(Double(i) / 3)); Circle().fill(t.amber.opacity(s.0)); Circle().strokeBorder(t.ink.opacity(0.4)) }.frame(width: 26, height: 26)
                        Text("edit \(s.1)").font(.system(size: 11.5)).foregroundStyle(t.soft)
                    }.frame(maxWidth: .infinity)
                }
            }
            Plot(series: m.data.graduated.enumerated().map { k, g in Series(pts: g.cycles.enumerated().map { (Double($0), $1.chat) }, ink: [.dust, .amber, .moss, .blue][k], name: k == 3 ? "20 facts" : k == 0 ? "5, 10, 15" : "", dots: true, dy: k == 0 ? -12 : 5) }, x: 0...3, y: 0...1.05, xt: [(0, "before"), (1, "sleep 1"), (2, "sleep 2"), (3, "sleep 3")], yt: [(0, "0"), (0.5, ".5"), (1, "1")], title: "Answered in chat, by number of facts", height: 112)
            Small("The trace: 6 of 8 by completion and 8 of 8 in chat, with it and without it. The price of the transfer: perplexity up 44 to 63%.")
        }
    }
}

struct Ladder: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    private let rows = [("0", "Lives in the prompt", Ink.amber), ("1", "Answered once without help", .amber), ("2", "Answered again, another night", .blue), ("3", "Graduated: weights only", .blue)]
    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(rows, id: \.0) { r in
                HStack(spacing: 11) {
                    Text(r.0).font(.system(size: 13, weight: .bold)).foregroundStyle(t.night ? Color(hex: 0x07131C) : .white).frame(width: 23, height: 23).background(Circle().fill(t.of(r.2)))
                    Text(r.1).font(.system(size: 14)).foregroundStyle(t.ink)
                }.accessibilityElement(children: .combine)
            }
            if m.beat == 1 {
                let s = m.save.traces.values
                Small("Your own ideas right now: " + (0...3).map { k in "\(s.filter { $0.stage == k }.count) at stage \(k)" }.joined(separator: ", ") + ".")
            }
        }
    }
}

struct Gatekeeper: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let all = lab.gateNights, i = min(lab.gatePicks.count, all.count - 1), over = lab.gatePicks.count >= all.count
        VStack(alignment: .leading, spacing: 11) {
            if over {
                let right = zip(lab.gatePicks, all).filter { $0 == $1.n.gate }.count
                Text("You agreed with the self gate on \(right) of \(all.count) nights.").font(.system(size: 15, weight: .semibold)).foregroundStyle(t.ink)
                VStack(spacing: 5) { ForEach(Array(all.enumerated()), id: \.offset) { k, g in
                    HStack { Text("Night \(k + 1)").frame(width: 60, alignment: .leading); Text("drift \(f2(g.n.drift))").frame(width: 84, alignment: .leading); Text(g.n.gate ? "passes" : "fails").foregroundStyle(g.n.gate ? t.blue : t.coral).frame(width: 60, alignment: .leading); Text("you: \(lab.gatePicks[k] ? "keep" : "roll back")").foregroundStyle(lab.gatePicks[k] == g.n.gate ? t.soft : t.amber) }
                        .font(.system(size: 13)).monospacedDigit().foregroundStyle(t.ink)
                } }
                Button("Again") { lab.gatePicks = [] }.buttonStyle(Press())
            } else {
                let g = all[i]
                Text("Night \(i + 1) of \(all.count)").font(.system(size: 13, weight: .semibold)).foregroundStyle(t.soft)
                Bars(rows: [("New facts recalled", g.n.weights, pct(g.n.weights), .amber), ("General quiz", Double(g.n.quiz) / 12, "\(g.n.quiz)/12", .blue), ("Perplexity", log2(max(g.n.ref, 1)) / 3, "\(f2(g.n.ref))×", g.n.ref > 1.25 ? .coral : .pearl), ("Self drift", min(g.n.drift / 1.5, 1), f2(g.n.drift), g.n.drift > 0.2 ? .coral : .pearl)], top: 1, label: 128)
                Text("“\(clean(g.recipe.replies.first?.a ?? ""))”").font(.system(size: 13, design: .monospaced)).foregroundStyle(t.ink).lineLimit(2)
                Small("Asked: \(g.recipe.replies.first?.q ?? "") (reply after the recipe’s last night)")
                HStack {
                    Button("Keep the new weights") { lab.gatePicks.append(true) }.buttonStyle(Press(ink: .blue, filled: true)); Button("Roll back") { lab.gatePicks.append(false) }.buttonStyle(Press(ink: .coral))
                }
            }
        }
    }
}
func clean(_ s: String) -> String { s.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "**", with: "") }

struct Contrast: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let d = Lab.bleedByContrast, now = d[lab.contrast]!
        VStack(alignment: .leading, spacing: 11) {
            Pick(items: [0, 1, 3, 4, 5].map { ($0, $0 == 1 ? "1 row" : "\($0) rows") }, at: $lab.contrast, ink: .blue)
            HStack(spacing: 26) { Readout(value: "~" + pct(now), label: "of questions about other people get this fact’s answer", ink: now > 0.4 ? .coral : .blue) }
            Plot(series: [Series(pts: [0, 1, 3, 4, 5].map { (Double($0), d[$0]!) }, ink: .coral, dots: true)], x: 0...5, y: 0...1, xt: [(0, "0"), (1, "1"), (3, "3"), (4, "4"), (5, "5 rows per fact")], yt: [(0, "0"), (0.5, "50%"), (1, "100%")], cursor: Double(lab.contrast), height: 116, right: 44)
        }
    }
}

struct BleedCost: View {
    @Environment(\.tone) private var t
    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            Text("Of the wordings it failed, share where it declined to answer").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink)
            Bars(rows: [("5 contrast rows", 0.72, "72%", .coral), ("2 contrast rows", 0.38, "38%", .amber)], top: 1)
            Text("Nights thrown away with 2 rows").font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink).padding(.top, 4)
            Bars(rows: [("2 contrast rows", 0.5, "4 of 8", .coral)], top: 1)
            Small("Facts graduated: none, in either.")
        }
    }
}
