import AppKit
import MetalKit
import SwiftUI

/// The Metal view. It fills the window; everything else is drawn over it.
final class SceneNSView: NSView, CALayerDelegate {
    let m: Model
    private let ml = CAMetalLayer()
    private var link: CADisplayLink?
    private var last: CFTimeInterval = 0
    private var ceiling: Float = 2, calm = 0
    private var slow = 0.0, dragged = false, moved = CGPoint.zero, speed: Float = 0
    private var best: Float = 2, wanted: Float = 2
    init(_ m: Model) {
        self.m = m; super.init(frame: .zero)
        wantsLayer = true
        ml.device = m.stage.r.device; ml.pixelFormat = .rgba16Float; ml.framebufferOnly = false
        ml.colorspace = CGColorSpace(name: CGColorSpace.extendedLinearSRGB); ml.maximumDrawableCount = 3; ml.isOpaque = true
        setAccessibilityElement(false)
    }
    required init?(coder: NSCoder) { fatalError() }
    override func makeBackingLayer() -> CALayer { ml }
    override var acceptsFirstResponder: Bool { true }
    override var mouseDownCanMoveWindow: Bool { false }
    override func viewDidMoveToWindow() {
        link?.invalidate(); link = nil
        guard window != nil else { return }
        resize()
        let l = displayLink(target: self, selector: #selector(tick(_:))); l.add(to: .main, forMode: .common); link = l
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect], owner: self))
    }
    override func setFrameSize(_ s: NSSize) { super.setFrameSize(s); resize() }
    override func viewDidChangeBackingProperties() { super.viewDidChangeBackingProperties(); resize() }
    private func resize() {
        let k = window?.backingScaleFactor ?? 1
        ml.contentsScale = k
        ml.drawableSize = CGSize(width: max(bounds.width * k, 8), height: max(bounds.height * k, 8))
        m.stage.viewSize = bounds.size
        // On a 1x display the scene is drawn larger and averaged down; a Retina panel needs no help.
        best = k >= 2 ? 1 : 1.5
        wanted = best; ceiling = best; m.stage.r.scale = best; slow = 0
    }
    @objc private func tick(_ l: CADisplayLink) {
        guard bounds.width > 20, window?.occlusionState.contains(.visible) == true else { last = l.timestamp; return }
        let dt = last == 0 ? 1.0 / 60 : l.timestamp - last; last = l.timestamp
        let st = m.stage!
        st.reduceMotion = NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        // Give up resolution before frame rate. GPU time alone misleads, because an idle GPU lowers its clock,
        // so only frames that were really missed count, and a size that failed is not tried again.
        let frame = max(l.targetTimestamp - l.timestamp, 1 / 240.0)
        if dt > frame * 1.45, st.r.gpuMS > frame * 700 { slow += 1 } else { slow = max(slow - 0.04, 0); calm += 1 }
        if slow > 7 { wanted = max(0.6, st.r.scale * 0.87); ceiling = wanted; slow = 0; calm = 0 }
        else if calm > 400, wanted < ceiling { wanted = min(ceiling, wanted * 1.08); calm = 0 }
        // The synapse is traced ray by ray, so its cost goes with the number of pixels: about 1.8 million are enough.
        let px = Float(ml.drawableSize.width * ml.drawableSize.height), cap = st.last.synapse == nil ? 9 : (1.8e6 / max(px, 1)).squareRoot()
        st.r.scale = min(wanted, cap)
        st.pointerPush = speed; speed *= 0.90
        guard let d = ml.nextDrawable() else { return }
        let edr = Float(window?.screen?.maximumExtendedDynamicRangeColorComponentValue ?? 1)
        if ml.wantsExtendedDynamicRangeContent != ((window?.screen?.maximumPotentialExtendedDynamicRangeColorComponentValue ?? 1) > 1) { ml.wantsExtendedDynamicRangeContent.toggle() }
        st.step(dt: Float(dt), width: d.texture.width, height: d.texture.height, target: d.texture, present: d, edr: edr)
    }

    // ---- the pointer
    private func at(_ e: NSEvent) -> CGPoint { let p = convert(e.locationInWindow, from: nil); return CGPoint(x: p.x, y: bounds.height - p.y) }
    private func track(_ e: NSEvent) {
        let p = at(e); m.stage.pointerNDC = V2(Float(p.x / bounds.width) * 2 - 1, 1 - Float(p.y / bounds.height) * 2)
        speed = min(1, speed + Float(hypot(e.deltaX, e.deltaY)) * 0.010)
    }
    override func mouseMoved(with e: NSEvent) { track(e) }
    override func mouseExited(with e: NSEvent) { m.stage.pointerNDC = nil }
    override func mouseDown(with e: NSEvent) {
        window?.makeFirstResponder(self); dragged = false; moved = at(e)
        if e.clickCount == 2 { m.stage.user = .zero; m.stage.fling(.zero) }
    }
    override func mouseDragged(with e: NSEvent) {
        let p = at(e); if hypot(p.x - moved.x, p.y - moved.y) > 4 { dragged = true }
        guard dragged else { return }
        m.stage.held = true
        m.stage.user.x -= Float(e.deltaX) * 0.0052; m.stage.user.y += Float(e.deltaY) * 0.0045
        m.stage.fling(V3(-Float(e.deltaX) * 0.16, Float(e.deltaY) * 0.10, 0))
    }
    override func mouseUp(with e: NSEvent) { m.stage.held = false; if !dragged, e.clickCount == 1 { m.click(at(e)) } }
    override func magnify(with e: NSEvent) { zoom(-Float(e.magnification)) }
    override func scrollWheel(with e: NSEvent) { zoom(-Float(e.scrollingDeltaY) * (e.hasPreciseScrollingDeltas ? 0.003 : 0.03)) }
    private func zoom(_ d: Float) { m.stage.user.z = min(max(m.stage.user.z + d, -0.9), 0.6) }
}

struct SceneView: NSViewRepresentable {
    var m: Model
    func makeNSView(context: Context) -> SceneNSView { SceneNSView(m) }
    func updateNSView(_ v: SceneNSView, context: Context) {}
}

extension Model {
    /// A click on the scene itself: food for the slime, or one bead of the helix.
    func click(_ p: CGPoint) {
        guard !onTitle, !reviewing else { return }
        if beatNow?.plate == .slime {
            let (o, d) = stage.ray(p); guard abs(d.y) > 1e-4 else { return }
            let q = o + d * ((-0.1 - o.y) / d.y), u = SIMD2<Float>(q.x / 3.5 + 0.5, q.z / 3.5 + 0.5)
            if simd.length(u - SIMD2(0.5, 0.5)) < 0.45, lab.foods.count < 12 { lab.foods.append(u); sound?.chime(660) }
        } else if beatNow?.plate == .lost {
            let n = data.horizon[lab.life].facts.count
            let near = (0..<n).compactMap { i in stage.project(ThirtyWorld.at(i, n)).map { (i, hypot($0.0.x - p.x, $0.0.y - p.y), $0.1) } }.filter { $0.1 < 16 }.min { $0.2 < $1.2 }
            if let near { lab.bead = near.0; sound?.chime(data.horizon[lab.life].facts.sorted { ($0.arrival, $0.id) < ($1.arrival, $1.id) }[near.0].hit ? 700 : 260) }
        }
    }
}

/// Labels that belong to points in the scene.
struct TagLayer: View {
    @Environment(Model.self) private var m
    var left: CGFloat = 0, bottom: CGFloat = .infinity        // labels stay out of the text and the journey line
    var body: some View {
        let t = Tone(night: m.stage.dark)
        Canvas { c, z in
            for g in m.stage.tags {
                let s = g.t, a = Double(s.alpha), col = t.of(s.ink)
                let f: Font = s.mono ? .system(size: CGFloat(s.size), weight: s.strong ? .semibold : .regular, design: .monospaced) : .system(size: CGFloat(s.size), weight: s.strong ? .semibold : .medium)
                let text = c.resolve(Text(s.text).font(f).foregroundStyle(col.opacity(a))), w = text.measure(in: CGSize(width: 260, height: 200))
                let mid = s.mark == .none && hypot(s.offset.x, s.offset.y) < 8
                var end = CGPoint(x: g.at.x + CGFloat(s.offset.x), y: g.at.y + CGFloat(s.offset.y)), left = s.offset.x < 0
                var x = mid ? end.x - w.width / 2 : left ? end.x - w.width - 5 : end.x + 5
                if x < self.left {
                    guard g.at.x > self.left - 24 else { continue }
                    end.x = max(g.at.x + abs(CGFloat(s.offset.x)) * 0.6, self.left); left = false; x = end.x + 5
                }
                x = min(x, z.width - w.width - 14)
                guard end.y + w.height / 2 < bottom else { continue }
                if s.mark != .none {
                    let r: CGFloat = s.mark == .dot ? 2.5 : 5, q = CGRect(x: g.at.x - r, y: g.at.y - r, width: 2 * r, height: 2 * r)
                    if s.mark == .dot { c.fill(Path(ellipseIn: q), with: .color(col.opacity(a))) } else { c.stroke(Path(ellipseIn: q), with: .color(col.opacity(a)), lineWidth: 1.4) }
                    if hypot(s.offset.x, s.offset.y) > 8 { c.stroke(Path { $0.move(to: g.at); $0.addLine(to: end) }, with: .color(col.opacity(0.65 * a)), lineWidth: 1) }
                }
                let r = CGRect(x: x, y: end.y - w.height / 2, width: w.width, height: w.height)
                if !s.strong { c.drawLayer { l in l.addFilter(.blur(radius: 5)); l.fill(Path(roundedRect: r.insetBy(dx: -5, dy: -1), cornerRadius: 6), with: .color(t.ground.opacity(0.68 * a))) } }
                c.draw(text, in: r)
            }
        }.allowsHitTesting(false).accessibilityHidden(true)
    }
}
