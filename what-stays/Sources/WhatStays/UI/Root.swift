import SwiftUI

struct Root: View {
    @Environment(Model.self) private var m
    var scene = true                               // false when a snapshot supplies the picture
    @State private var card = false
    @State private var cardTask: Task<Void, Never>?
    var body: some View {
        let t = Tone(night: m.stage.dark)
        GeometryReader { g in
            let w = g.size.width, zoom = min(max(g.size.height / 900, 1), 1.22), col = min(max(w * 0.345, 400), 540 * zoom), pad = min(max(w * 0.045, 40), 84)
            ZStack(alignment: .topLeading) {
                if scene { SceneView(m: m).ignoresSafeArea() }
                if !m.hideText {
                    LinearGradient(stops: [.init(color: t.ground.opacity(t.night ? 0.62 : 0.55), location: 0), .init(color: t.ground.opacity(t.night ? 0.40 : 0.34), location: 0.30), .init(color: t.ground.opacity(0), location: 0.52)], startPoint: .leading, endPoint: .trailing)
                        .allowsHitTesting(false).ignoresSafeArea()
                }
                if !m.onTitle { VStack(spacing: 0) { Spacer(); LinearGradient(colors: [t.ground.opacity(0), t.ground.opacity(t.night ? 0.66 : 0.72)], startPoint: .top, endPoint: .bottom).frame(height: 128) }.allowsHitTesting(false).ignoresSafeArea() }
                if !m.onTitle, !m.reviewing { TagLayer(left: m.hideText ? 0 : pad + col + 10, bottom: g.size.height - 98).opacity(card ? 0 : 1).ignoresSafeArea() }
                if !m.hideText {
                    SwiftUI.Group {
                        if m.onTitle { TitlePage(col: col) }
                        else if m.isNight { NightPage().frame(width: col + 40).id(m.night?.chapter) }
                        else if m.isEnd { EndPage().frame(width: col + 60) }
                        else if card { ChapterCard().transition(.opacity) }
                        else if let w = m.pendingWager { WagerPage(w: w).id(w.id).frame(width: col).transition(.opacity) }
                        else if let b = m.beatNow { BeatPage(b: b).id("\(m.chapter):\(m.beat)").frame(width: col).transition(.opacity) }
                    }
                    .padding(.leading, pad).padding(.bottom, m.onTitle ? 0 : 96)
                    if !card, m.pendingWager == nil, !m.onTitle, !m.isNight { Bench2D(size: g.size, col: col + pad) }
                }
                VStack(spacing: 0) { Spacer(); if !m.onTitle { NavBar().padding(.horizontal, pad).padding(.bottom, 14) } }
                if m.showSources { HStack(spacing: 0) { Spacer(); SourceDrawer().frame(width: 380).padding(.bottom, m.onTitle ? 0 : 98) }.transition(.move(edge: .trailing)) }
                if m.showHelp { HelpSheet().transition(.opacity) }
            }
            .environment(\.tone, t).environment(\.zoom, zoom).environment(\.colorScheme, t.night ? .dark : .light).tint(t.amber)
            .animation(.easeInOut(duration: 0.45), value: m.beat).animation(.easeInOut(duration: 0.6), value: m.chapter)
            .animation(.easeInOut(duration: 0.5), value: m.stage.dark).animation(.easeOut(duration: 0.28), value: m.showSources).animation(.easeOut(duration: 0.2), value: m.showHelp)
            .animation(.easeInOut(duration: 0.4), value: card)
        }
        .ignoresSafeArea()
        .onChange(of: m.onTitle ? -1 : m.chapter) { _, c in
            cardTask?.cancel(); card = false
            guard scene, c >= 0, m.beat == 0, !m.now.beats.isEmpty else { return }
            card = true
            cardTask = Task { try? await Task.sleep(for: .seconds(2.6)); if !Task.isCancelled { card = false } }
        }
        .onChange(of: m.beat) { cardTask?.cancel(); card = false }
    }
}

/// A chapter’s name, alone with its scene for a moment.
struct ChapterCard: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @Environment(\.zoom) private var zoom
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Spacer()
            Text(m.now.title).font(Face(voice: m.now.voice, zoom: zoom).head(60)).foregroundStyle(t.ink).fixedSize(horizontal: false, vertical: true)
            Text(m.now.line).font(.system(size: 20, design: .serif)).foregroundStyle(t.soft)
            Spacer()
        }.frame(maxWidth: 640, alignment: .leading)
    }
}

/// Text that scrolls only when it must, and otherwise sits a little above the middle.
struct Column<C: View>: View {
    @ViewBuilder var content: () -> C
    var body: some View {
        GeometryReader { g in
            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 0) { Spacer(minLength: 46); content(); Spacer(minLength: 20); Spacer(minLength: 0) }
                    .frame(maxWidth: .infinity, minHeight: g.size.height, alignment: .leading).padding(.trailing, 4)
            }.scrollIndicators(.never).scrollBounceBehavior(.basedOnSize)
                .mask(LinearGradient(stops: [.init(color: .clear, location: 0), .init(color: .black, location: 0.045), .init(color: .black, location: 0.965), .init(color: .clear, location: 1)], startPoint: .top, endPoint: .bottom))
        }
    }
}

struct BeatPage: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @Environment(\.zoom) private var zoom
    var b: Beat
    @State private var shown = false
    var body: some View {
        let f = Face(voice: m.now.voice, zoom: zoom), long = b.head.count > 48
        Column {
            Text(b.head).font(f.head(long ? 28 : 33)).foregroundStyle(t.ink).lineSpacing(1).fixedSize(horizontal: false, vertical: true).accessibilityAddTraits(.isHeader)
            if let id = b.wager, let bet = m.save.bets[id], let w = Bets.all[id] { BetLine(w: w, bet: bet).padding(.top, 12) }
            VStack(alignment: .leading, spacing: 11) {
                ForEach(Array(b.text.enumerated()), id: \.offset) { _, p in
                    Text(Rich.text(p, t)).font(f.body).lineSpacing(4.5).foregroundStyle(t.ink.opacity(0.93)).fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                }
            }.padding(.top, 14)
            if ![.none, .mirror, .prereg].contains(b.plate) { PlateView(plate: b.plate).padding(.top, 20) }
            foot.padding(.top, 18)
        }
        .opacity(shown ? 1 : 0).offset(y: shown ? 0 : 7)
        .onAppear { withAnimation(.easeOut(duration: 0.55)) { shown = true } }
    }
    private var kind: String? {
        switch b.kind { case .none: nil; case .measured: "Measured"; case .toy: "A small simulation"; case .recorded: "From the project’s notes"; case .idea: "Ideas, not results" }
    }
    @ViewBuilder private var foot: some View {
        VStack(alignment: .leading, spacing: 8) {
            if kind != nil || !b.src.isEmpty {
                HStack(spacing: 12) {
                    if let kind { Text(kind).font(.system(size: 12, weight: .semibold)).foregroundStyle(b.kind == .toy || b.kind == .idea ? t.moss : t.soft).help(Self.meaning(b.kind)) }
                    if !b.src.isEmpty { Button { m.showSources.toggle() } label: { Text(b.src.count == 1 ? "Source" : "\(b.src.count) sources").font(.system(size: 12, weight: .medium)).underline().foregroundStyle(t.soft).frame(minHeight: 24).contentShape(Rectangle()) }.buttonStyle(.plain) }
                }
            }
            if !b.learn.isEmpty {
                HStack(alignment: .firstTextBaseline, spacing: 7) {
                    Circle().fill(t.amber).frame(width: 7, height: 7)
                    Text("Tonight’s questions: " + b.learn.compactMap { id in Ideas.all.first { $0.id == id }?.name.lowercasedFirst }.joined(separator: ", ")).font(.system(size: 12.5)).foregroundStyle(t.soft)
                }
            }
        }
    }
    static func meaning(_ k: Kind) -> String {
        switch k {
        case .measured: "Numbers from a published study or from this project’s result files."
        case .recorded: "What happened, as written down in the project’s notes."
        case .toy: "A small model that runs here. It shows the principle and proves nothing about brains or language models."
        case .idea: "Not tested yet."
        case .none: ""
        }
    }
}
extension String { var lowercasedFirst: String { prefix(1).lowercased() + dropFirst() } }

struct BetLine: View {
    @Environment(\.tone) private var t
    var w: Wager, bet: Bet
    var body: some View {
        let hit = bet.pick == w.right
        VStack(alignment: .leading, spacing: 3) {
            Text("You said “\(w.options[bet.pick])”, \(Int((bet.sure * 100).rounded()))% sure. \(hit ? "Right." : "It was “\(w.options[w.right])”.")").font(.system(size: 14, weight: .semibold)).foregroundStyle(hit ? t.blue : t.coral)
            Small(w.truth)
        }.padding(.leading, 11).overlay(alignment: .leading) { Rectangle().fill(hit ? t.blue : t.coral).frame(width: 2) }.fixedSize(horizontal: false, vertical: true)
    }
}

struct WagerPage: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @Environment(\.zoom) private var zoom
    var w: Wager
    @State private var pick: Int?
    @State private var sure = 0.6
    var body: some View {
        Column {
            Text("Before you see it, place a bet.").font(.system(size: 14, weight: .semibold)).foregroundStyle(t.amber)
            Text(w.q).font(Face(voice: m.now.voice, zoom: zoom).head(28)).foregroundStyle(t.ink).lineSpacing(2).fixedSize(horizontal: false, vertical: true).padding(.top, 10)
            VStack(spacing: 7) { ForEach(w.options.indices, id: \.self) { i in OptionRow(key: i + 1, text: w.options[i], state: pick == i ? .chosen : .idle) { pick = i } } }.padding(.top, 20)
            VStack(alignment: .leading, spacing: 8) {
                Text("How sure are you? \(Int((sure * 100).rounded()))%").font(.system(size: 14)).monospacedDigit().foregroundStyle(t.ink)
                Track("How sure", $sure, in: 0.35...0.95, step: 0.05, ticks: [(0.35, "a guess"), (0.95, "nearly certain")])
            }.padding(.top, 20)
            HStack(spacing: 10) {
                Button("Place the bet") { if let pick { m.place(w.id, pick, sure); m.sound?.chime(pick == w.right ? 660 : 247); m.stage.go(m.now.world, beat: m.beat, model: m) } }.buttonStyle(Press(ink: .amber, filled: true)).disabled(pick == nil)
                Button("Just show me") { m.lab.skipped.insert(w.id); m.stage.go(m.now.world, beat: m.beat, model: m) }.buttonStyle(Press())
            }.padding(.top, 18)
        }
        .onChange(of: m.keyPick) { _, k in if let k, w.options.indices.contains(k) { pick = k }; m.keyPick = nil }
    }
}

struct OptionRow: View {
    enum S { case idle, chosen, right, wrong, dim }
    @Environment(\.tone) private var t
    var key: Int, text: String, state: S, act: () -> Void
    @State private var over = false
    var body: some View {
        let c: Color = switch state { case .idle: t.ink; case .chosen: t.amber; case .right: t.blue; case .wrong: t.coral; case .dim: t.faint }
        Button(action: act) {
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text("\(key)").font(.system(size: 13, weight: .semibold)).monospacedDigit().foregroundStyle(state == .idle ? t.soft : c)
                Text(text).font(.system(size: 15.5)).foregroundStyle(state == .idle ? t.ink : c).multilineTextAlignment(.leading).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                if state == .right { Image(systemName: "checkmark").font(.system(size: 13, weight: .bold)).foregroundStyle(c) } else if state == .wrong { Image(systemName: "xmark").font(.system(size: 13, weight: .bold)).foregroundStyle(c) }
            }
            .padding(.horizontal, 14).padding(.vertical, 10)
            .background(RoundedRectangle(cornerRadius: 9).fill(state == .idle || state == .dim ? t.ink.opacity(over && state == .idle ? 0.12 : 0.055) : c.opacity(0.15)))
            .overlay(RoundedRectangle(cornerRadius: 9).strokeBorder(state == .idle || state == .dim ? .clear : c.opacity(0.7), lineWidth: 1.2)).contentShape(Rectangle())
        }.buttonStyle(.plain).onHover { over = $0 }
    }
}

/// Two exercises need room, so they stand on the right where the scene is.
struct Bench2D: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var size: CGSize, col: CGFloat
    var body: some View {
        let x = col + (size.width - col) / 2, w = min(size.width - col - 90, 560)
        if m.beatNow?.plate == .mirror { Mirror().frame(width: min(w, size.height - 260)).padding(26).background(RoundedRectangle(cornerRadius: 18).fill(t.ground.opacity(0.45))).position(x: x, y: size.height * 0.46) }
        else if m.beatNow?.plate == .prereg { Prereg().frame(width: w - 50).padding(26).background(RoundedRectangle(cornerRadius: 18).fill(t.ground.opacity(0.80))).position(x: x, y: size.height * 0.45) }
    }
}
