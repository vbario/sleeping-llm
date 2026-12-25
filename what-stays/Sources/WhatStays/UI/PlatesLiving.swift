import SwiftUI

struct PlateView: View {
    @Environment(Model.self) private var m
    var plate: Plate
    var body: some View {
        switch plate {
        case .none, .mirror, .prereg: EmptyView()
        case .hmKept: HMKept()
        case .timing: Timing()
        case .capture: Capture()
        case .twoLists: TwoListsPlate()
        case .rhythms: Rhythms(play: false)
        case .tapSleep: Rhythms(play: true)
        case .savings: Savings()
        case .interference: Interference()
        case .spacing: Spacing()
        case .slime: Slime()
        case .bodies: Evidence()
        case .contextRestart: Restart()
        case .mapping: Mapping()
        case .rateDial: RateDial()
        case .extraction: EmptyView()
        case .scalpel: ScalpelPlate()
        case .scalpelSleep: ScalpelSleep()
        case .spiral: Spiral()
        case .twoDoors: TwoDoorsPlate()
        case .tax: Tax()
        case .dissolve: Dissolve()
        case .loopStages: Ladder()
        case .gatekeeper: Gatekeeper()
        case .contrast: Contrast()
        case .bleedCost: BleedCost()
        case .rateMara: RateMara()
        case .valuators: Valuators()
        case .matrix: MatrixPlate()
        case .homeostat: Homeostat()
        case .reference: Reference()
        case .learnedMore: LearnedMore()
        case .stepNorm: StepNorm()
        case .bench: Bench()
        case .thirty: Thirty()
        case .lost: Lost()
        case .driftLine: DriftLine()
        case .frontierMap: FrontierMap()
        case .sandbox: Sandbox()
        case .record: Record()
        }
    }
}

private func pct(_ x: Double) -> String { "\(Int((x * 100).rounded()))%" }

struct HMKept: View {
    @Environment(\.tone) private var t
    private let rows: [(String, Bool)] = [("Facts from before the operation", true), ("A phone number, while repeating it", true), ("Language, reasoning, humour", true), ("New skills of the hand", true), ("The person he met this morning", false), ("What he had for lunch", false), ("A single scene from his own past", false)]
    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            ForEach(rows, id: \.0) { r in
                HStack(spacing: 10) {
                    Canvas { c, z in
                        let q = CGRect(x: 1, y: 1, width: 10, height: 10)
                        if r.1 { c.fill(Path(ellipseIn: q), with: .color(t.blue)) } else { c.stroke(Path(ellipseIn: q), with: .color(t.coral), lineWidth: 1.6) }
                    }.frame(width: 12, height: 12)
                    Text(r.0).font(.system(size: 14)).foregroundStyle(r.1 ? t.ink : t.soft)
                    Spacer()
                    Text(r.1 ? "kept" : "lost").font(.system(size: 13, weight: .semibold)).foregroundStyle(r.1 ? t.blue : t.coral)
                }.accessibilityElement(children: .combine)
            }
        }
    }
}

/// Trace between two stars while the pointer is flipped top to bottom, as in Milner’s mirror.
struct Mirror: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    @State private var path: [CGPoint] = []
    @State private var slips = 0
    @State private var out = false
    @State private var turned = 0.0
    @State private var last: Double?
    @State private var began = Date()
    @State private var hidden = false
    static func star(_ s: CGFloat, _ k: CGFloat) -> Path {
        Path { p in for i in 0..<10 { let r = (i % 2 == 0 ? 0.47 : 0.205) * s * k, a = CGFloat(i) * .pi / 5 - .pi / 2, q = CGPoint(x: s / 2 + r * cos(a), y: s / 2 + r * sin(a) + s * 0.02); i == 0 ? p.move(to: q) : p.addLine(to: q) }; p.closeSubpath() }
    }
    var body: some View {
        let tries = m.save.mirror
        VStack(spacing: 14) {
            GeometryReader { g in
                let s = min(g.size.width, g.size.height), outer = Self.star(s, 1), inner = Self.star(s, 0.76)
                Canvas { c, _ in
                    var band = outer; band.addPath(inner)
                    c.fill(band, with: .color(t.ink.opacity(0.07)), style: FillStyle(eoFill: true))
                    c.stroke(outer, with: .color(t.ink.opacity(0.8)), style: StrokeStyle(lineWidth: 1.6, lineJoin: .round)); c.stroke(inner, with: .color(t.ink.opacity(0.8)), style: StrokeStyle(lineWidth: 1.6, lineJoin: .round))
                    if path.count > 1 { c.stroke(Path { $0.addLines(path) }, with: .color(t.amber), style: StrokeStyle(lineWidth: 3, lineCap: .round, lineJoin: .round)) }
                    let start = CGPoint(x: s / 2, y: s * 0.108)
                    if path.isEmpty { c.fill(Path(ellipseIn: CGRect(x: start.x - 6, y: start.y - 6, width: 12, height: 12)), with: .color(t.amber)) }
                    if let q = path.last { c.fill(Path(ellipseIn: CGRect(x: q.x - 6, y: q.y - 6, width: 12, height: 12)), with: .color(out ? t.coral : t.amber)) }
                }
                .contentShape(Rectangle())
                .gesture(DragGesture(minimumDistance: 0).onChanged { d in
                    if path.isEmpty { began = Date(); slips = 0; turned = 0; last = nil; out = false }
                    if !hidden { NSCursor.hide(); hidden = true }
                    // the pen starts at the top point; every vertical movement is reversed
                    let q = CGPoint(x: s / 2 + d.translation.width, y: s * 0.108 - d.translation.height)
                    path.append(q)
                    let inside = outer.contains(q) && !inner.contains(q)
                    if !inside && !out { slips += 1 }; out = !inside
                    let a = atan2(q.y - s * 0.52, q.x - s / 2)
                    if let l = last { var e = a - l; if e > .pi { e -= 2 * .pi }; if e < -.pi { e += 2 * .pi }; turned += e }; last = a
                    if abs(turned) > 2 * .pi * 0.97, path.count > 40 { m.save.mirror.append(Double(slips)); m.persist(); m.sound?.chime(520); path = []; turned = 0; last = nil }
                }.onEnded { _ in if hidden { NSCursor.unhide(); hidden = false }; path = [] })
                .onDisappear { if hidden { NSCursor.unhide(); hidden = false } }
                .accessibilityLabel("Star tracing area. The pointer is mirrored top to bottom.")
            }.aspectRatio(1, contentMode: .fit)
            HStack(alignment: .firstTextBaseline, spacing: 18) {
                Text(tries.isEmpty ? "Drag from the amber dot, all the way round, without letting go." : "Times you left the lines, try by try").font(.system(size: 13)).foregroundStyle(t.soft)
                Spacer()
                ForEach(Array(tries.suffix(7).enumerated()), id: \.offset) { _, v in Text("\(Int(v))").font(.system(size: 19, weight: .medium)).monospacedDigit().foregroundStyle(t.amber) }
            }
        }
    }
}

struct Timing: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        VStack(alignment: .leading, spacing: 10) {
            Plot(series: [Series(pts: stride(from: -60.0, through: -1, by: 1).map { ($0, Lab.timing($0)) }, ink: .coral, name: ""), Series(pts: stride(from: 1.0, through: 60, by: 1).map { ($0, Lab.timing($0)) }, ink: .blue),
                          Series(pts: [(lab.delta, Lab.timing(lab.delta))], ink: .amber, line: false, dots: true)],
                 x: -60...60, y: -0.7...1, xt: [(-40, "−40 ms"), (0, "together"), (40, "+40 ms")], yt: [(0, "0"), (0.9, "up"), (-0.55, "down")], title: "Change in strength, by which side fires first", height: 118, right: 10)
            Track("Delay between sender and receiver", $lab.delta, in: -60...60, step: 1, ticks: [(-60, "receiver first"), (60, "sender first")], zero: 0)
            HStack {
                Button(lab.pairs > 0 ? "Pairing…" : "Run 60 pairings") { lab.pairs = 60 }.buttonStyle(Press(ink: .amber, filled: true)).disabled(lab.pairs > 0)
                Button("Reset the spine") { lab.spine = 0; lab.pairs = 0 }.buttonStyle(Press())
            }
        }
    }
}

struct Capture: View {
    @Environment(Model.self) private var m
    var body: some View {
        @Bindable var lab = m.lab
        let kept = abs(lab.captureGap) <= 60
        VStack(alignment: .leading, spacing: 10) {
            Track("Minutes from the weak event to the strong one", $lab.captureGap, in: -180...180, step: 5, ticks: [(-180, "strong 3 h before"), (0, "weak event"), (180, "strong 3 h after")], ink: .amber, zero: 0)
            HStack {
                Button("Play it out") { lab.captureRun = 0 }.buttonStyle(Press(ink: .amber, filled: true))
                Small(lab.captureGap == 0 ? "at the same moment" : "strong event \(Int(abs(lab.captureGap))) minutes \(lab.captureGap > 0 ? "after" : "before")")
            }
            if lab.captureRun >= 1 { Small(kept ? "The tag was still there. {b|The weak event is kept.}" : "The tag had faded. {c|The weak event is lost.}") }
        }
    }
}

struct TwoListsPlate: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        @Bindable var lab = m.lab
        let a = lab.lists.confA, b = lab.lists.confB
        VStack(alignment: .leading, spacing: 11) {
            HStack {
                Button("Only the new list") { restart(1) }.buttonStyle(Press(ink: .amber, filled: lab.listMode == 1))
                Button("Mix old with new") { restart(2) }.buttonStyle(Press(ink: .blue, filled: lab.listMode == 2))
            }
            Plot(series: [Series(pts: a.enumerated().map { (Double($0), Double($1)) }, ink: .blue, name: "list A"), Series(pts: b.enumerated().map { (Double($0), Double($1)) }, ink: .amber, name: "list B")],
                 x: 0...240, y: 0...1.03, xt: [(0, "0"), (120, "120"), (240, "240 rounds")], yt: [(0, "0"), (0.5, "50%"), (1, "100%")], title: "How sure it is of the right answer", height: 138)
                .id(lab.listStep / 3)
            if let f = lab.listEnds[1], let x = lab.listEnds[2], lab.listStep >= 240 || lab.listMode == 0 {
                Small("List A at the end: {c|\(pct(f.0))} when B was learned alone, {b|\(pct(x.0))} when mixed. List B: \(pct(f.1)) and \(pct(x.1)). Same network, same number of rounds with B.")
            }
        }
    }
    private func restart(_ k: Int) { m.lab.lists = TwoLists(); m.lab.listStep = 0; m.lab.listMode = k }
}

/// The three rhythms, scrolling; in play mode the reader sends the ripples.
struct Rhythms: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var play: Bool
    var body: some View {
        let lab = m.lab, ph = lab.soPhase
        VStack(alignment: .leading, spacing: 10) {
            Canvas { c, z in
                let now = z.width * (play ? 0.72 : 1), per = z.width / 3.2
                func trace(_ y: CGFloat, _ col: Color, _ w: CGFloat, _ f: (Double) -> Double) {
                    c.stroke(Path { p in var x: CGFloat = 0; var first = true; while x <= z.width { let q = CGPoint(x: x, y: y - CGFloat(f(ph + Double((x - now) / per)))); first ? p.move(to: q) : p.addLine(to: q); first = false; x += 0.6 } }, with: .color(col), lineWidth: w)
                }
                if play {
                    var k = floor(ph - 3); while k < ph + 2 { let x = now + CGFloat(k - ph) * per; c.fill(Path(CGRect(x: x - per * 0.14, y: 0, width: per * 0.28, height: z.height)), with: .color(t.blue.opacity(0.13))); k += 1 }
                }
                let up = { (p: Double) in 0.5 + 0.5 * cos(p * 2 * .pi) }
                trace(34, t.blue, 2.2) { cos($0 * 2 * .pi) * 22 }
                trace(play ? 86 : 88, t.moss, 1.2) { sin($0 * 2 * .pi * 17) * 13 * pow(up($0), 2.5) }
                if !play { trace(130, t.amber, 1) { p in let s = pow(max(0, sin(p * 2 * .pi * 17)), 6) * pow(up(p), 5); return sin(p * 2 * .pi * 110) * 14 * s } }
                else {
                    for (i, s) in lab.taps.enumerated().suffix(12) { let at = tapPhase[safe: i] ?? 0, x = now + CGFloat(at - ph) * per; c.stroke(Path { $0.move(to: CGPoint(x: x, y: 112)); $0.addLine(to: CGPoint(x: x, y: 112 - 34 * CGFloat(0.25 + 0.75 * s))) }, with: .color(s > 0.75 ? t.amber : t.coral), lineWidth: 3) }
                    c.stroke(Path { $0.move(to: CGPoint(x: now, y: 0)); $0.addLine(to: CGPoint(x: now, y: z.height)) }, with: .color(t.ink), lineWidth: 1.4)
                }
            }.frame(height: play ? 118 : 150).accessibilityLabel("Scrolling traces of the slow oscillation, spindles and ripples")
            if !play {
                Small("{b|Slow oscillation}, about 0.75 a second. {m|Spindle}, 12 to 16. {a|Ripple}, 80 to 100 in people. Drawn, not recorded; spindles and ripples are slowed so that you can see them.")
                Button(m.save.sound ? "Sound is on" : "Turn the sound on") { m.toggleSound() }.buttonStyle(Press(ink: .blue, filled: m.save.sound))
            } else {
                HStack(spacing: 22) {
                    Button("Send a ripple  (space)") { m.tapRipple() }.buttonStyle(Press(ink: .amber, filled: true))
                    Readout(value: "\(lab.taps.count)", label: "ripples sent"); Readout(value: pct(lab.moved), label: "of the day passed on", ink: .blue)
                }
                if lab.taps.count >= 10 { Small(mean(lab.taps) > 0.75 ? "Well timed: average alignment \(pct(mean(lab.taps))). The cortex could take in most of what you sent." : "Average alignment \(pct(mean(lab.taps))). The ripples were there, but many landed while the cortex was silent.") }
            }
        }
    }
    private var tapPhase: [Double] { m.tapPhases }
}
extension Array { subscript(safe i: Int) -> Element? { indices.contains(i) ? self[i] : nil } }

struct Savings: View {
    var body: some View {
        let d = [0.0139, 0.0417, 0.375, 1, 2, 6, 31], v = [0.58, 0.44, 0.36, 0.34, 0.28, 0.25, 0.21]
        Plot(series: [Series(pts: Array(zip(d, v)), ink: .amber, dots: true)], x: 0.010...40, y: 0...0.7, xt: [(0.0139, "20 min"), (0.0417, " 1 h"), (0.375, "9 h"), (1, "1 d"), (6, "6 d"), (31, "31 d")], yt: [(0, "0"), (0.25, "25%"), (0.5, "50%")],
             title: "Work saved when relearning (Ebbinghaus, 1885)", foot: "Each step to the right multiplies the time.", height: 165, logX: true, right: 12)
    }
}

struct Interference: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Bars(rows: [("No earlier lists", 0.775, "75–80%", .blue), ("About 20 earlier", 0.225, "20–25%", .coral)], top: 1)
            Small("Recalled after 24 hours, from studies pooled by Underwood in 1957. He plotted a whole curve; these are its two ends. The studies used different tasks, so read it as a direction and not a law.")
        }
    }
}

struct Spacing: View {
    @Environment(Model.self) private var m
    static let best: (days: [Double], p: Double) = {
        let l = Lab(); var b: ([Double], Double) = ([], 0)
        for i in stride(from: 1.0, through: 20, by: 1) { for j in stride(from: i + 1, through: 38, by: 1) { for k in stride(from: j + 1, through: 40, by: 1) { let p = l.recallCurve(60, [i, j, k]); if p > b.1 { b = ([i, j, k], p) } } } }
        return b
    }()
    var body: some View {
        @Bindable var lab = m.lab
        let p = lab.recallCurve(60, lab.reviews), r = lab.reviews.sorted()
        VStack(alignment: .leading, spacing: 12) {
            Track("Review days", many: $lab.reviews, in: 1...40, step: 1, ticks: [(1, "day 1"), (10, "10"), (20, "20"), (30, "30"), (40, "40")])
            HStack(spacing: 26) {
                Readout(value: pct(p), label: "still there on day 60", ink: .blue)
                Readout(value: r.map { "\(Int($0))" }.joined(separator: ", "), label: "your review days", ink: .amber)
            }
            HStack {
                Button("All in the first days") { lab.reviews = [1, 2, 3] }.buttonStyle(Press())
                Button("Best for this model") { lab.reviews = Self.best.days }.buttonStyle(Press(ink: .blue))
            }
            if p > Self.best.p - 0.04 { Small("Close to the best this model allows: \(Self.best.days.map { "\(Int($0))" }.joined(separator: ", ")). Each gap is wider than the last.") }
        }
    }
}

struct Slime: View {
    @Environment(Model.self) private var m
    /// Tokyo and eleven places around it, scaled from latitude and longitude. The real experiment used 36 sites.
    static let kanto: [SIMD2<Float>] = [(35.68, 139.77), (35.44, 139.64), (35.61, 140.12), (35.91, 139.62), (36.32, 139.01), (36.56, 139.88), (36.37, 140.47), (35.66, 138.57), (35.10, 138.86), (35.78, 140.32), (35.73, 140.83), (34.99, 139.87)]
        .map { SIMD2(0.5 + Float($0.1 - 139.70) * 0.33, 0.5 - Float($0.0 - 35.76) * 0.42) }
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Button("Set out Tokyo") { m.lab.foods = Self.kanto; m.stage.r.resetPhysarum() }.buttonStyle(Press(ink: .amber, filled: true))
                Button("Start again") { m.lab.foods = []; m.stage.r.resetPhysarum() }.buttonStyle(Press())
            }
            Small("\(m.lab.foods.count) of 12 pieces of food. Click the dish to add one.")
        }
    }
}

/// What was shown, and the caveat a careful colleague would add. The words come from the checked source list.
struct Evidence: View {
    @Environment(Model.self) private var m
    @Environment(\.tone) private var t
    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ForEach((m.beatNow?.src ?? []).prefix(2), id: \.self) { id in
                if let s = m.sources[id], !s.caveat.isEmpty {
                    HStack(alignment: .top, spacing: 10) {
                        Rectangle().fill(t.coral).frame(width: 2)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(s.cite.split(separator: ").").first.map { String($0) + ")" } ?? "").font(.system(size: 12, weight: .semibold)).foregroundStyle(t.ink)
                            Small(s.caveat)
                        }
                    }.fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }
}
