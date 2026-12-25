import SwiftUI

/// The whole journey drawn as a hypnogram: how high the line stands is how awake the chapter is.
struct Hypnogram: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @Binding var hover: Int?
    static let depth: [String: CGFloat] = ["hm": 0, "synapse": 1, "cls": 0, "night": 2, "forget": 0, "brainless": 1, "night1": 3, "laptop": 0, "sleep": 2, "scalpel": 0, "doors": 1, "loop": 0, "bleed": 1, "night2": 3, "self": 1, "choose": 0, "keep": 2, "step": 0, "thirty": 2, "night3": 3, "frontier": 0, "epilogue": 1]
    static let spans: [(CGFloat, CGFloat)] = {
        let n = Script.chapters.map { CGFloat(max($0.beats.count, 3)) }, all = n.reduce(0, +); var x: CGFloat = 0
        return n.map { w in defer { x += w / all }; return (x, w / all) }
    }()
    var body: some View {
        GeometryReader { g in
            let W = g.size.width, y = { (c: Int) in 7 + (Self.depth[Script.chapters[c].id] ?? 0) * 8.5 }
            Canvas { cx, _ in
                func path(_ upto: Int) -> Path {
                    Path { p in for c in 0...upto { let s = Self.spans[c], a = CGPoint(x: s.0 * W, y: y(c)); c == 0 ? p.move(to: a) : p.addLine(to: a); p.addLine(to: CGPoint(x: (s.0 + s.1) * W, y: y(c))) } }
                }
                cx.stroke(path(Script.chapters.count - 1), with: .color(t.ink.opacity(0.30)), style: StrokeStyle(lineWidth: 1.3, lineJoin: .round))
                cx.stroke(path(m.save.reached), with: .color(t.ink.opacity(0.85)), style: StrokeStyle(lineWidth: 1.6, lineJoin: .round))
                for (c, ch) in Script.chapters.enumerated() where ch.id.hasPrefix("night") && ch.beats.isEmpty {
                    let s = Self.spans[c]; cx.stroke(Path { $0.move(to: CGPoint(x: s.0 * W, y: y(c))); $0.addLine(to: CGPoint(x: (s.0 + s.1) * W, y: y(c))) }, with: .color(t.blue.opacity(m.save.nightsDone.contains(ch.id) ? 1 : 0.5)), lineWidth: 4)
                }
                if let h = hover { let s = Self.spans[h]; cx.stroke(Path { $0.move(to: CGPoint(x: s.0 * W, y: y(h))); $0.addLine(to: CGPoint(x: (s.0 + s.1) * W, y: y(h))) }, with: .color(t.amber), lineWidth: 3.5) }
                let s = Self.spans[m.chapter], n = max(m.now.beats.count, 1)
                for b in 0..<n where n > 1 {
                    let q = CGPoint(x: (s.0 + s.1 * (CGFloat(b) + 0.5) / CGFloat(n)) * W, y: y(m.chapter))
                    cx.fill(Path(ellipseIn: CGRect(x: q.x - 2, y: q.y - 2, width: 4, height: 4)), with: .color(t.ink))
                }
                let q = CGPoint(x: (s.0 + s.1 * (CGFloat(m.beat) + 0.5) / CGFloat(n)) * W, y: y(m.chapter))
                cx.fill(Path(ellipseIn: CGRect(x: q.x - 6, y: q.y - 6, width: 12, height: 12)), with: .color(t.amber)); cx.stroke(Path(ellipseIn: CGRect(x: q.x - 6, y: q.y - 6, width: 12, height: 12)), with: .color(t.ground), lineWidth: 1.5)
            }
            ForEach(Script.chapters.indices, id: \.self) { c in
                let s = Self.spans[c]
                Color.clear.contentShape(Rectangle()).frame(width: s.1 * W, height: 42).offset(x: s.0 * W)
                    .onHover { if $0 { hover = c } else if hover == c { hover = nil } }
                    .gesture(SpatialTapGesture().onEnded { e in
                        let n = max(Script.chapters[c].beats.count, 1); m.open(c, c == m.chapter ? min(Int(e.location.x / (s.1 * W) * CGFloat(n)), n - 1) : 0)
                    })
                    .accessibilityElement().accessibilityLabel("\(Script.chapters[c].title). \(Script.chapters[c].line)").accessibilityAddTraits(.isButton).accessibilityAction { m.open(c) }
            }
        }.frame(height: 42)
    }
}

struct NavBar: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @State private var hover: Int?
    var body: some View {
        VStack(spacing: 5) {
            Hypnogram(hover: $hover)
            HStack(spacing: 4) {
                let c = hover ?? m.chapter, ch = Script.chapters[c]
                Text(m.reviewing ? "Morning review" : ch.title).font(.system(size: 13, weight: .semibold)).foregroundStyle(hover == nil ? t.ink : t.amber)
                Text(hover == nil ? (ch.beats.isEmpty || m.reviewing ? "" : "\(m.beat + 1) of \(ch.beats.count)") : ch.line).font(.system(size: 13)).monospacedDigit().foregroundStyle(t.soft).padding(.leading, 5)
                Spacer()
                icon(m.save.sound ? "speaker.wave.2" : "speaker.slash", "Sound (M)") { m.toggleSound() }
                icon(m.hideText ? "text.badge.plus" : "eye", "Hide the text and look (H)") { m.hideText.toggle() }
                icon("text.book.closed", "Sources (S)") { m.showSources.toggle() }
                icon("questionmark", "Help and credits (?)") { m.showHelp.toggle() }
                icon("chevron.left", "Back (←)") { m.back() }.padding(.leading, 10)
                Button { m.next() } label: { Image(systemName: "chevron.right").font(.system(size: 13, weight: .bold)).frame(width: 46, height: 30).foregroundStyle(t.night ? Color(hex: 0x07131C) : .white).background(Capsule().fill(t.amber)).contentShape(Capsule()) }
                    .buttonStyle(.plain).help("Next (→ or space)").accessibilityLabel("Next").disabled(!m.canNext || m.pendingWager != nil).opacity(!m.canNext || m.pendingWager != nil ? 0.35 : 1)
            }
        }
    }
    private func icon(_ s: String, _ h: String, _ a: @escaping () -> Void) -> some View {
        Button(action: a) { Image(systemName: s).font(.system(size: 13, weight: .medium)).foregroundStyle(t.ink).frame(width: 32, height: 30).contentShape(Rectangle()) }.buttonStyle(.plain).help(h).accessibilityLabel(h)
    }
}

/// The project’s own notes: the files, when the app was built inside the project, and otherwise their pages on GitHub.
enum Notes {
    static let project = URL(string: "https://github.com/vbario/sleeping-llm")!
    static let online: [String: [String]] = (try? JSONDecoder().decode([String: [String]].self, from: Data(contentsOf: Bundled.url("notes.json")))) ?? [:]
    static func page(_ n: String) -> URL? { online[n].map { project.appendingPathComponent("blob/\($0[0])/notes/\($0[1])") } }
    static let files: [String: URL] = {
        var out: [String: URL] = [:], u = Bundle.main.bundleURL
        for _ in 0..<7 {
            u.deleteLastPathComponent()
            for repo in ["ego-select-wt", "sleeping-llm", "ego-homeostat-wt", "."] {
                let d = u.appendingPathComponent(repo).appendingPathComponent("notes")
                for f in (try? FileManager.default.contentsOfDirectory(at: d, includingPropertiesForKeys: nil)) ?? [] { if let n = f.lastPathComponent.split(separator: "-").first, Int(n) != nil { out[String(n)] = f } }
            }
            if !out.isEmpty { break }
        }
        return out
    }()
    static func title(_ n: String) -> String? { (files[n]?.lastPathComponent ?? online[n]?[1])?.split(separator: "-").dropFirst().joined(separator: " ") }
}

struct SourceDrawer: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        let ids = m.beatNow?.src ?? []
        VStack(alignment: .leading, spacing: 16) {
            HStack { Text("Where this comes from").font(.system(size: 17, weight: .semibold)); Spacer(); Button { m.showSources = false } label: { Image(systemName: "xmark").font(.system(size: 13, weight: .bold)).frame(width: 30, height: 30).contentShape(Rectangle()) }.buttonStyle(.plain).accessibilityLabel("Close sources") }
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    if ids.isEmpty { Small("This page draws on nothing in particular: it is an argument, a simulation, or your own answers.") }
                    ForEach(ids, id: \.self) { id in
                        if let s = m.sources[id] { study(s) } else if id.hasPrefix("n") { note(String(id.dropFirst())) }
                    }
                }.frame(maxWidth: .infinity, alignment: .leading)
            }.scrollIndicators(.automatic)
        }
        .foregroundStyle(t.ink).padding(24).padding(.top, 14).frame(maxHeight: .infinity, alignment: .top).background(t.ground.opacity(0.95))
    }
    private func study(_ s: Source) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text(s.say).font(.system(size: 14)).lineSpacing(3).fixedSize(horizontal: false, vertical: true)
            if !s.caveat.isEmpty { HStack(alignment: .top, spacing: 9) { Rectangle().fill(t.coral).frame(width: 2); Small(s.caveat) }.fixedSize(horizontal: false, vertical: true) }
            Text(s.cite).font(.system(size: 12)).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
            if let u = URL(string: s.url), u.scheme == "https" { Link("Open the paper", destination: u).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.blue) }
            ForEach(s.more ?? [], id: \.cite) { x in
                Text(x.cite).font(.system(size: 12)).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true)
                if let u = URL(string: x.url), u.scheme == "https" { Link("Open", destination: u).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.blue) }
            }
        }
    }
    private func note(_ n: String) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            Text("Project note \(n)").font(.system(size: 14, weight: .semibold))
            if let s = Notes.title(n) { Text(s).font(.system(size: 13)).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true) }
            if let u = Notes.files[n] { Button("Open the note") { NSWorkspace.shared.open(u) }.buttonStyle(.plain).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.blue) }
            else if let u = Notes.page(n) { Link("Read it on GitHub", destination: u).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.blue) }
            else { Small("Not on GitHub yet when this version was made.") }
        }
    }
}

struct HelpSheet: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    private let keys = [("→  or space", "Next"), ("←", "Back"), ("1 – 4", "Choose an answer"), ("H", "Hide the text and look around"), ("S", "Sources for this page"), ("M", "Sound"), ("⌘ F", "Full screen"), ("Drag, scroll", "Turn and approach the scene"), ("Double-click", "Return to the set view")]
    var body: some View {
        ZStack {
            t.ground.opacity(0.75).contentShape(Rectangle()).onTapGesture { m.showHelp = false }
            VStack(alignment: .leading, spacing: 24) {
                HStack { Text("What Stays").font(.system(size: 28, weight: .medium, design: .serif)); Spacer(); Button("Close") { m.showHelp = false }.buttonStyle(Press()) }
                HStack(alignment: .top, spacing: 46) {
                    VStack(alignment: .leading, spacing: 8) { ForEach(keys, id: \.0) { k in HStack(alignment: .firstTextBaseline) { Text(k.0).font(.system(size: 13, weight: .semibold)).frame(width: 104, alignment: .leading); Text(k.1).font(.system(size: 13)).foregroundStyle(t.soft) } } }
                    VStack(alignment: .leading, spacing: 9) {
                        ForEach([(Ink.amber, "Fast and fragile: hippocampus, prompt, new edits"), (.blue, "Slow and lasting: cortex, weights"), (.pearl, "The self, and the first reference"), (.coral, "Interference and loss"), (.moss, "Other parts of the brain; simulations")], id: \.1) { c in
                            HStack(spacing: 10) { Circle().fill(t.of(c.0)).frame(width: 11, height: 11); Text(c.1).font(.system(size: 13)).foregroundStyle(t.soft) }
                        }
                        VStack(alignment: .leading, spacing: 5) {
                            ForEach([("Measured", Kind.measured), ("From the project’s notes", .recorded), ("A small simulation", .toy), ("Ideas, not results", .idea)], id: \.0) { k in Text("\(k.0). ").font(.system(size: 12.5, weight: .semibold)) + Text(BeatPage.meaning(k.1)).font(.system(size: 12.5)) }
                        }.foregroundStyle(t.soft).padding(.top, 8).fixedSize(horizontal: false, vertical: true)
                    }.frame(width: 340)
                }
                VStack(alignment: .leading, spacing: 5) {
                    Small("Brain surface: “Brain for Blender” by Anderson Winkler, brainder.org, CC BY-SA 3.0, simplified and recoloured here. The hippocampus, amygdala, thalamus and other deep parts come from the same set. The synapse, fibres, neurons and slime are drawn by formulas, not scans.")
                    Small("Biology checked against 51 sources; each page lists its own. Project numbers are read from the project’s result files and notes. Nearly all of them are single runs on invented facts.")
                }
                HStack { Button("Start the journey again…") { m.askReset = true }.buttonStyle(Press(ink: .coral)); Spacer(); Link("The project on GitHub", destination: Notes.project).font(.system(size: 13, weight: .semibold)).foregroundStyle(t.blue) }
            }
            .foregroundStyle(t.ink).padding(34).frame(width: 780).background(RoundedRectangle(cornerRadius: 20).fill(t.ground))
        }
    }
}
