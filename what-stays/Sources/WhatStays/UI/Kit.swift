import SwiftUI

extension EnvironmentValues {
    private struct ToneKey: EnvironmentKey { static let defaultValue = Tone(night: true) }
    private struct ZoomKey: EnvironmentKey { static let defaultValue: CGFloat = 1 }
    var zoom: CGFloat { get { self[ZoomKey.self] } set { self[ZoomKey.self] = newValue } }
    var tone: Tone { get { self[ToneKey.self] } set { self[ToneKey.self] = newValue } }
}

/// "{a|word}" colours a word by meaning: a fast store, b slow store, p self, c interference, m thalamus green.
enum Rich {
    static func text(_ s: String, _ t: Tone) -> AttributedString {
        var out = AttributedString(), rest = Substring(s)
        while let o = rest.firstIndex(of: "{") {
            out += AttributedString(String(rest[..<o]))
            guard let c = rest[o...].firstIndex(of: "}") else { break }
            let body = rest[rest.index(o, offsetBy: 3)..<c]
            var a = AttributedString(String(body))
            let k: Ink = switch rest[rest.index(after: o)] { case "a": .amber; case "b": .blue; case "c": .coral; case "m": .moss; default: .pearl }
            a.foregroundColor = t.of(k); a.inlinePresentationIntent = .stronglyEmphasized
            out += a; rest = rest[rest.index(after: c)...]
        }
        return out + AttributedString(String(rest))
    }
}

struct Face {
    var voice: Voice
    var zoom: CGFloat = 1
    func head(_ z: CGFloat) -> Font {
        let s = z * zoom
        return head(at: s)
    }
    private func head(at s: CGFloat) -> Font {
        switch voice {
        case .machine: .system(size: s * 0.86, weight: .semibold).width(.expanded)
        default: .system(size: s, weight: .medium, design: .serif)
        }
    }
    var body: Font { voice == .living || voice == .night ? .system(size: 17 * zoom, design: .serif) : .system(size: 15.5 * zoom) }
}

// ------------------------------------------------------------------ controls

struct Press: ButtonStyle {
    @Environment(\.tone) private var t
    @Environment(\.isEnabled) private var on
    var ink: Ink = .pearl
    var filled = false
    func makeBody(configuration c: Configuration) -> some View {
        c.label.font(.system(size: 13.5, weight: .semibold))
            .padding(.horizontal, 15).frame(minHeight: 32)
            .foregroundStyle(filled && on ? (t.night ? Color(hex: 0x07131C) : .white) : on ? t.of(ink) : t.soft)
            .background(Capsule().fill(filled && on ? t.of(ink) : t.of(ink).opacity(c.isPressed ? 0.24 : 0.10)))
            .overlay(Capsule().strokeBorder(t.of(ink).opacity(filled && on ? 0 : 0.45), lineWidth: 1))
            .opacity(on ? (c.isPressed ? 0.75 : 1) : 0.7).contentShape(Capsule())
    }
}

/// A row of choices; the chosen one is filled.
struct Pick<T: Hashable>: View {
    @Environment(\.tone) private var t
    var items: [(T, String)]
    @Binding var at: T
    var ink: Ink = .pearl
    var body: some View {
        Flow(spacing: 6) {
            ForEach(Array(items.enumerated()), id: \.offset) { _, it in
                let on = it.0 == at
                Button { at = it.0 } label: {
                    Text(it.1).font(.system(size: 12.5, weight: on ? .semibold : .regular)).padding(.horizontal, 11).frame(minHeight: 27)
                        .foregroundStyle(on ? (t.night ? Color(hex: 0x07131C) : .white) : t.ink)
                        .background(Capsule().fill(on ? t.of(ink) : t.ink.opacity(0.07))).contentShape(Capsule())
                }.buttonStyle(.plain).accessibilityAddTraits(on ? .isSelected : [])
            }
        }
    }
}

struct Flow: Layout {
    var spacing: CGFloat = 6
    private func rows(_ w: CGFloat, _ s: Subviews) -> [[(Int, CGSize)]] {
        var out: [[(Int, CGSize)]] = [[]], x: CGFloat = 0
        for i in s.indices {
            let z = s[i].sizeThatFits(.unspecified)
            if x + z.width > w, !out[out.count - 1].isEmpty { out.append([]); x = 0 }
            out[out.count - 1].append((i, z)); x += z.width + spacing
        }
        return out
    }
    func sizeThatFits(proposal p: ProposedViewSize, subviews s: Subviews, cache: inout ()) -> CGSize {
        let r = rows(p.width ?? 400, s)
        return CGSize(width: p.width ?? 400, height: r.reduce(0) { $0 + ($1.map(\.1.height).max() ?? 0) + spacing } - spacing)
    }
    func placeSubviews(in b: CGRect, proposal p: ProposedViewSize, subviews s: Subviews, cache: inout ()) {
        var y = b.minY
        for r in rows(b.width, s) {
            var x = b.minX; let h = r.map(\.1.height).max() ?? 0
            for (i, z) in r { s[i].place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(z)); x += z.width + spacing }
            y += h + spacing
        }
    }
}

/// A slider drawn like the rest of the page, with any number of handles.
struct Track: View {
    @Environment(\.tone) private var t
    var label: String
    var range: ClosedRange<Double>
    @Binding var values: [Double]
    var step: Double = 0
    var ticks: [(Double, String)] = []
    var ink: Ink = .amber
    var zero: Double? = nil
    @State private var grabbed: Int?
    init(_ label: String, _ v: Binding<Double>, in r: ClosedRange<Double>, step: Double = 0, ticks: [(Double, String)] = [], ink: Ink = .amber, zero: Double? = nil) {
        self.label = label; range = r; self.step = step; self.ticks = ticks; self.ink = ink; self.zero = zero
        _values = Binding(get: { [v.wrappedValue] }, set: { v.wrappedValue = $0[0] })
    }
    init(_ label: String, many: Binding<[Double]>, in r: ClosedRange<Double>, step: Double = 0, ticks: [(Double, String)] = [], ink: Ink = .amber) {
        self.label = label; range = r; self.step = step; self.ticks = ticks; self.ink = ink; _values = many
    }
    private func snap(_ v: Double) -> Double { let c = min(max(v, range.lowerBound), range.upperBound); return step > 0 ? (c / step).rounded() * step : c }
    var body: some View {
        GeometryReader { g in
            let w = g.size.width - 16, X = { (v: Double) in 8 + CGFloat((v - range.lowerBound) / (range.upperBound - range.lowerBound)) * w }
            Canvas { c, _ in
                c.stroke(Path { $0.move(to: CGPoint(x: 8, y: 11)); $0.addLine(to: CGPoint(x: 8 + w, y: 11)) }, with: .color(t.ink.opacity(0.28)), style: StrokeStyle(lineWidth: 3, lineCap: .round))
                if values.count == 1 {
                    c.stroke(Path { $0.move(to: CGPoint(x: X(zero ?? range.lowerBound), y: 11)); $0.addLine(to: CGPoint(x: X(values[0]), y: 11)) }, with: .color(t.of(ink)), style: StrokeStyle(lineWidth: 3, lineCap: .round))
                }
                for (v, s) in ticks {
                    c.stroke(Path { $0.move(to: CGPoint(x: X(v), y: 17)); $0.addLine(to: CGPoint(x: X(v), y: 21)) }, with: .color(t.faint), lineWidth: 1)
                    let edge = v == range.lowerBound ? UnitPoint.topLeading : v == range.upperBound ? .topTrailing : .top
                    c.draw(Text(s).font(.system(size: 11)).foregroundStyle(t.soft), at: CGPoint(x: X(v) + (edge == .topLeading ? -8 : edge == .topTrailing ? 8 : 0), y: 23), anchor: edge)
                }
                for v in values {
                    let r = CGRect(x: X(v) - 8, y: 3, width: 16, height: 16)
                    c.fill(Path(ellipseIn: r), with: .color(t.night ? Color(hex: 0x0B1A26) : .white)); c.stroke(Path(ellipseIn: r.insetBy(dx: 1.25, dy: 1.25)), with: .color(t.of(ink)), lineWidth: 2.5)
                }
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { d in
                let v = range.lowerBound + Double((d.location.x - 8) / w) * (range.upperBound - range.lowerBound)
                if grabbed == nil { grabbed = values.indices.min { abs(values[$0] - v) < abs(values[$1] - v) } }
                values[grabbed!] = snap(v)
            }.onEnded { _ in grabbed = nil })
        }
        .frame(height: ticks.isEmpty ? 22 : 38)
        .accessibilityElement().accessibilityLabel(label).accessibilityValue(values.map { String(format: "%.1f", $0) }.joined(separator: ", "))
        .accessibilityAdjustableAction { d in let q = step > 0 ? step : (range.upperBound - range.lowerBound) / 20; values[0] = snap(values[0] + (d == .increment ? q : -q)) }
    }
}

// ------------------------------------------------------------------ plots

struct Series { var pts: [(Double, Double)]; var ink: Ink; var name = ""; var line = true; var dots = false; var dash = false; var width: CGFloat = 2; var strong = true; var dy: CGFloat = 0 }

struct Plot: View {
    @Environment(\.tone) private var t
    var series: [Series]
    var x: ClosedRange<Double>, y: ClosedRange<Double>
    var xt: [(Double, String)] = [], yt: [(Double, String)] = []
    var title = "", foot = ""
    var cursor: Double? = nil
    var height: CGFloat = 150
    var logX = false, logY = false
    var band: ClosedRange<Double>? = nil
    var right: CGFloat = 64
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if !title.isEmpty { Text(title).font(.system(size: 12.5, weight: .semibold)).foregroundStyle(t.ink) }
            Canvas { c, z in
                let L: CGFloat = 34, B: CGFloat = xt.isEmpty ? 6 : 20, W = z.width - L - right, H = z.height - B - 6
                func fx(_ v: Double) -> CGFloat { let a = logX ? log(x.lowerBound) : x.lowerBound, b = logX ? log(x.upperBound) : x.upperBound; return L + CGFloat(((logX ? log(v) : v) - a) / (b - a)) * W }
                func fy(_ v: Double) -> CGFloat { let a = logY ? log(y.lowerBound) : y.lowerBound, b = logY ? log(y.upperBound) : y.upperBound; return 6 + H - CGFloat(((logY ? log(max(v, 1e-9)) : v) - a) / (b - a)) * H }
                if let band { c.fill(Path(CGRect(x: L, y: fy(band.upperBound), width: W, height: fy(band.lowerBound) - fy(band.upperBound))), with: .color(t.blue.opacity(0.13))) }
                for (v, s) in yt {
                    c.stroke(Path { $0.move(to: CGPoint(x: L, y: fy(v))); $0.addLine(to: CGPoint(x: L + W, y: fy(v))) }, with: .color(t.line), lineWidth: 1)
                    c.draw(Text(s).font(.system(size: 11)).monospacedDigit().foregroundStyle(t.soft), at: CGPoint(x: L - 6, y: fy(v)), anchor: .trailing)
                }
                for (v, s) in xt { c.draw(Text(s).font(.system(size: 11)).monospacedDigit().foregroundStyle(t.soft), at: CGPoint(x: fx(v), y: z.height - 7), anchor: .center) }
                if let q = cursor { c.stroke(Path { $0.move(to: CGPoint(x: fx(q), y: 4)); $0.addLine(to: CGPoint(x: fx(q), y: 6 + H)) }, with: .color(t.ink.opacity(0.55)), style: StrokeStyle(lineWidth: 1, dash: [3, 3])) }
                for s in series where !s.pts.isEmpty {
                    let col = t.of(s.ink).opacity(s.strong ? 1 : 0.4)
                    if s.line, s.pts.count > 1 {
                        c.stroke(Path { p in for (i, q) in s.pts.enumerated() { let a = CGPoint(x: fx(q.0), y: fy(q.1)); i == 0 ? p.move(to: a) : p.addLine(to: a) } }, with: .color(col), style: StrokeStyle(lineWidth: s.width, lineCap: .round, lineJoin: .round, dash: s.dash ? [4, 4] : []))
                    }
                    if s.dots || s.pts.count == 1 { for q in s.pts { c.fill(Path(ellipseIn: CGRect(x: fx(q.0) - 3.5, y: fy(q.1) - 3.5, width: 7, height: 7)), with: .color(col)) } }
                    if !s.name.isEmpty, let q = s.pts.last { c.draw(Text(s.name).font(.system(size: 11.5, weight: .semibold)).foregroundStyle(col), at: CGPoint(x: fx(q.0) + 8, y: fy(q.1) + s.dy), anchor: .leading) }
                }
            }.frame(height: height)
            if !foot.isEmpty { Text(foot).font(.system(size: 11.5)).foregroundStyle(t.soft) }
        }
        .accessibilityElement().accessibilityLabel(title + ". " + series.map { "\($0.name): \($0.pts.map { String(format: "%.2f", $0.1) }.joined(separator: ", "))" }.joined(separator: ". "))
    }
}

/// Horizontal bars with the number at the end.
struct Bars: View {
    @Environment(\.tone) private var t
    var rows: [(String, Double, String, Ink)]
    var top: Double
    var label: CGFloat = 118
    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            ForEach(Array(rows.enumerated()), id: \.offset) { _, r in
                HStack(spacing: 9) {
                    Text(r.0).font(.system(size: 12.5)).foregroundStyle(t.ink).frame(width: label, alignment: .leading)
                    GeometryReader { g in
                        ZStack(alignment: .leading) {
                            Capsule().fill(t.ink.opacity(0.09)); Capsule().fill(t.of(r.3)).frame(width: max(3, g.size.width * CGFloat(min(max(r.1, 0) / top, 1))))
                        }
                    }.frame(height: 9)
                    Text(r.2).font(.system(size: 12.5, weight: .semibold)).monospacedDigit().foregroundStyle(t.ink).fixedSize().frame(width: 54, alignment: .trailing)
                }.accessibilityElement(children: .combine)
            }
        }
    }
}

struct Readout: View {
    @Environment(\.tone) private var t
    var value: String, label: String, ink: Ink = .pearl
    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(value).font(.system(size: 25, weight: .medium)).monospacedDigit().foregroundStyle(t.of(ink)).contentTransition(.numericText())
            Text(label).font(.system(size: 11.5)).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true)
        }.accessibilityElement(children: .combine)
    }
}

struct Small: View {
    @Environment(\.tone) private var t
    @Environment(\.zoom) private var zoom
    var s: String
    init(_ s: String) { self.s = s }
    var body: some View { Text(Rich.text(s, t)).font(.system(size: 13 * zoom)).lineSpacing(2.5).foregroundStyle(t.soft).fixedSize(horizontal: false, vertical: true) }
}
