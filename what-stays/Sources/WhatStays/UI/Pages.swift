import SwiftUI

struct TitlePage: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var col: CGFloat
    @State private var contents = false
    var body: some View {
        let due = m.dueNow.count
        VStack(alignment: .leading, spacing: 0) {
            Spacer()
            if contents {
                HStack(alignment: .top, spacing: 40) { ForEach(Script.parts, id: \.0) { p in
                    VStack(alignment: .leading, spacing: 3) {
                        Text(p.0).font(.system(size: 21, weight: .medium, design: .serif)).foregroundStyle(t.ink).padding(.bottom, 8)
                        ForEach(Array(p.1), id: \.self) { c in
                            Button { m.open(c) } label: {
                                VStack(alignment: .leading, spacing: 1) { Text(Script.chapters[c].title).font(.system(size: 14, weight: .semibold)).foregroundStyle(m.save.reached >= c && m.save.started ? t.amber : t.ink); Text(Script.chapters[c].line).font(.system(size: 12)).foregroundStyle(t.soft) }.padding(.vertical, 5).frame(width: 292, alignment: .leading).contentShape(Rectangle())
                            }.buttonStyle(.plain)
                        }
                    }
                } }.padding(26).background(RoundedRectangle(cornerRadius: 18).fill(t.ground.opacity(0.82)))
            } else {
                Text("What Stays").font(.system(size: 92, weight: .medium, design: .serif)).foregroundStyle(t.ink).accessibilityAddTraits(.isHeader)
                Text("How memory lasts in living things,\nand in a language model that learned to sleep.").font(.system(size: 22, design: .serif)).lineSpacing(5).foregroundStyle(t.soft).padding(.top, 10)
            }
            HStack(spacing: 12) {
                Button(m.save.started ? "Continue: \(Script.chapters[min(m.save.chapter, Script.chapters.count - 1)].title)" : "Begin") { m.next() }.buttonStyle(Press(ink: .amber, filled: true))
                if due > 0 { Button(due == 1 ? "Morning review: one idea is due" : "Morning review: \(due) ideas are due") { m.review() }.buttonStyle(Press(ink: .blue, filled: true)) }
                Button(contents ? "Close contents" : "Contents") { withAnimation(.easeInOut(duration: 0.3)) { contents.toggle() } }.buttonStyle(Press())
                Button(m.save.sound ? "Sound on" : "Sound off") { m.toggleSound() }.buttonStyle(Press())
            }.padding(.top, 34)
            Spacer()
            if !contents { Small("Three parts and three nights. Your place is kept.").padding(.bottom, 34) }
        }
    }
}

/// The reader’s own consolidation: the same loop the model goes through, run on ideas.
struct NightPage: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @State private var begun = false
    var body: some View {
        if let n = m.night {
            Column {
                if n.items.isEmpty { Text("Nothing to ask yet.").font(Face(voice: .night).head(32)).foregroundStyle(t.ink); Small("The ideas come from the chapters before this one. Read a few and come back.").padding(.top, 10) }
                else if n.done { finish(n) } else if !begun && n.at == 0 && n.picked == nil { intro(n) } else { question(n) }
            }
            .onChange(of: m.keyPick) { _, k in if let k, !n.done { if !begun { begun = true } else if n.items[n.at].order.indices.contains(k) { choose(n, k) } }; m.keyPick = nil }
            .onChange(of: m.keyGo) { if n.items.isEmpty || n.done { m.next() } else if !begun { begun = true } else if n.picked != nil { n.advance(m) } }
        }
    }
    private func intro(_ n: NightRun) -> some View {
        VStack(alignment: .leading, spacing: 14) {
            Text(m.reviewing ? "Good morning." : m.now.title).font(Face(voice: .night).head(44)).foregroundStyle(t.ink)
            Text(Rich.text(m.reviewing ? "\(n.items.count == 1 ? "One idea has" : "\(n.items.count) ideas have") reached the edge of being forgotten. That is the best moment to ask." : "\(n.items.count) questions, in words you have not seen. Every point of light is an idea. It starts {a|amber}, and turns {b|blue} as you answer it on different nights.", t)).modifier(Body17())
            Text("This is the loop the model goes through. An idea must be answered on three separate occasions before it counts as kept, and one miss sets it back.").modifier(Body17())
            Button("Begin") { begun = true }.buttonStyle(Press(ink: .amber, filled: true)).padding(.top, 8)
        }
    }
    private struct Body17: ViewModifier { @Environment(\.tone) var t; func body(content: Content) -> some View { content.font(.system(size: 17, design: .serif)).lineSpacing(4.5).foregroundStyle(t.ink.opacity(0.93)).fixedSize(horizontal: false, vertical: true) } }
    private func choose(_ n: NightRun, _ k: Int) { guard n.picked == nil else { return }; n.pick(k, m); m.sound?.chime(n.results.last == true ? 660 : 247) }
    private func question(_ n: NightRun) -> some View {
        let it = n.items[n.at], e = Ideas.all.first { $0.id == it.id }!, st = m.save.traces[it.id]?.stage ?? 0
        return VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 5) { ForEach(n.items.indices, id: \.self) { i in Capsule().fill(i < n.results.count ? (n.results[i] ? t.blue : t.coral) : t.ink.opacity(i == n.at ? 0.8 : 0.22)).frame(width: i == n.at ? 16 : 8, height: 4) } }
            Text(it.ask.q).font(.system(size: 26, weight: .medium, design: .serif)).lineSpacing(3).foregroundStyle(t.ink).fixedSize(horizontal: false, vertical: true).padding(.top, 18)
            VStack(spacing: 7) { ForEach(it.order.indices, id: \.self) { k in
                let s: OptionRow.S = n.picked == nil ? .idle : it.order[k] == 0 ? .right : n.picked == k ? .wrong : .dim
                OptionRow(key: k + 1, text: it.ask.a[it.order[k]], state: s) { choose(n, k) }
            } }.padding(.top, 20)
            if let p = n.picked {
                let i = it.order[p]
                VStack(alignment: .leading, spacing: 7) {
                    Text(i == 0 ? (st == 3 ? "Kept. \(e.name) has graduated." : "Yes. \(e.name): stage \(st) of 3.") : i == 1 ? "That is a neighbour’s answer. This is how interference feels from inside." : "Not this time. It goes back a stage.").font(.system(size: 14.5, weight: .semibold)).foregroundStyle(i == 0 ? t.blue : t.coral)
                    Text(e.fact).font(.system(size: 16, design: .serif)).lineSpacing(4).foregroundStyle(t.ink).fixedSize(horizontal: false, vertical: true)
                    Button(n.at + 1 == n.items.count ? "See the night" : "Next") { n.advance(m) }.buttonStyle(Press(ink: .amber, filled: true)).padding(.top, 8)
                }.padding(.top, 18)
            }
        }.id(n.at)
    }
    private func finish(_ n: NightRun) -> some View {
        let ok = n.results.filter { $0 }.count, tr = m.save.traces.values, k = (0...3).map { s in tr.filter { $0.stage == s && $0.asked > 0 }.count }
        let ev = m.reviewing ? "review" : m.now.id
        return VStack(alignment: .leading, spacing: 14) {
            Text("\(ok) of \(n.results.count) answered.").font(Face(voice: .night).head(40)).foregroundStyle(t.ink)
            Bars(rows: [("Back at the start", Double(k[0]), "\(k[0])", .coral), ("Stage 1", Double(k[1]), "\(k[1])", .amber), ("Stage 2", Double(k[2]), "\(k[2])", .blue), ("Graduated", Double(k[3]), "\(k[3])", .blue)], top: Double(max(k.max() ?? 1, 1)), label: 128)
            Text(ev == "night1" ? "Tomorrow night brings new ideas, and these again in other words. Mixing old with new is what saved the first list in Two Speeds." : ev == "review" ? "Each right answer pushes the next question further away: a day, three days, a week, three weeks, two months." : ev == "night2" ? "Anything you missed will return. Part Three asks what happens to a model that gets no second showing." : "Anything you missed will return. The model of Thirty Nights had no such second showing, and you saw what that cost.").modifier(Body17())
            Button(m.reviewing ? "Back to the title" : "Wake up") { m.next() }.buttonStyle(Press(ink: .amber, filled: true)).padding(.top, 6)
        }
    }
}

struct EndPage: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        let tr = m.save.traces.values.filter { $0.asked > 0 }, kept = tr.isEmpty ? 0 : Double(tr.filter { $0.stage > 0 }.count) / Double(tr.count)
        let miss = m.save.missLog, near = miss.isEmpty ? 0 : Double(miss.filter { $0 }.count) / Double(miss.count)
        Column {
            Text(tr.isEmpty ? "The nights are still waiting." : "This is what stayed.").font(Face(voice: .night).head(42)).foregroundStyle(t.ink)
            if tr.isEmpty {
                Text("You have not answered any questions yet. The three nights ask the ideas back, and this page then compares you with the model.").font(.system(size: 17, design: .serif)).lineSpacing(4.5).foregroundStyle(t.ink).fixedSize(horizontal: false, vertical: true).padding(.top, 14)
                Button("Go to Night One") { m.open(6) }.buttonStyle(Press(ink: .amber, filled: true)).padding(.top, 16)
            } else {
                Text("Still answering when last asked").font(.system(size: 13, weight: .semibold)).foregroundStyle(t.ink).padding(.top, 20)
                Bars(rows: [("You, \(tr.count) ideas", kept, "\(Int((kept * 100).rounded()))%", .amber), ("Model, first life", 0.29, "29%", .blue), ("Model, second", 0.34, "34%", .blue)], top: 1, label: 128).padding(.top, 7)
                Text("Wrong answers that belonged to a neighbour").font(.system(size: 13, weight: .semibold)).foregroundStyle(t.ink).padding(.top, 16)
                Bars(rows: [("You, of \(miss.count) misses", near, miss.isEmpty ? "–" : "\(Int((near * 100).rounded()))%", .amber), ("Model, first life", 0.59, "59%", .coral), ("Model, second", 0.64, "64%", .coral)], top: 1, label: 128).padding(.top, 7)
                Small("The comparison is not a fair one, and it is meant as a mirror only. Your questions gave you four answers to choose from, came within hours, and repeated what you missed. The model answered freely, after thirty nights, with no second showing.").padding(.top, 12)
            }
            Text("The operation left Henry Molaison with a past and a present, and he gave researchers fifty-five years of his time. What the model lacks today is written down, measured, and small enough to try next.").font(.system(size: 17, design: .serif)).lineSpacing(4.5).foregroundStyle(t.ink.opacity(0.93)).fixedSize(horizontal: false, vertical: true).padding(.top, 20)
            HStack(spacing: 10) {
                Button("Write the next experiment") { m.open(20, 3) }.buttonStyle(Press(ink: .amber, filled: true))
                if !m.dueNow.isEmpty { Button("Review what is due") { m.review() }.buttonStyle(Press(ink: .blue)) }
                Button("Title") { m.title() }.buttonStyle(Press())
            }.padding(.top, 18)
            if !tr.isEmpty { Small("Come back tomorrow. The title page will ask for whatever is about to slip.").padding(.top, 12) }
        }
    }
}
