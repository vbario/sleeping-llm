import AppKit
import SwiftUI

/// Renders beats to PNG files without a window, to check the scenes: --snap hm:0,cls:1 --out folder
enum Snap {
    static func run() {
        do {
            let m = try Model(persists: false)
            let st = try Stage(make: makeWorld); m.stage = st; st.synchronous = true
            Anatomy.centres = st.r.anatomy.centre
            let w = Int(arg("--w") ?? "1440")!, h = Int(arg("--h") ?? "900")!, dir = arg("--out") ?? "."
            st.viewSize = CGSize(width: w, height: h); st.r.scale = Float(arg("--ss") ?? "2")!
            let secs = Float(arg("--wait") ?? "5")!, t = st.r.offscreen(w, h)
            var list: [(String, Int)] = []
            for s in (arg("--snap") ?? "all").split(separator: ",") {
                let p = s.split(separator: ":"), id = String(p[0])
                if p.count > 1 { list.append((id, Int(p[1])!)) }
                else if id == "title" { list.append(("title", 0)) }
                else { for c in Script.chapters where id == "all" || c.id == id { for b in 0..<max(c.beats.count, 1) { list.append((c.id, b)) } } }
            }
            let part = Int(arg("--part") ?? "0")!, of = Int(arg("--of") ?? "1")!
            for (i, (id, b)) in list.enumerated() where i % of == part {
                if id == "title" { m.title() } else { m.open(Script.chapters.firstIndex { $0.id == id }!, b) }
                Tweaks.apply(m, arg("--do") ?? "")
                let n = Int(secs * 30)
                for k in 0..<n { st.step(dt: 1 / 30, width: w, height: h, target: k == n - 1 ? t : nil, wait: k == n - 1) }
                let img = args.contains("--ui") ? compose(m, Renderer.image(t), w, h) : NSBitmapImageRep(cgImage: Renderer.image(t))
                try img.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(dir)/\(id)-\(b).png"))
                print(id, b, String(format: "%.1f ms", st.r.gpuMS))
            }
        } catch { print("snap failed:", error); exit(1) }
    }
}
extension Snap {
    /// The interface drawn over the rendered scene, as it would appear in the window.
    static func compose(_ m: Model, _ scene: CGImage, _ w: Int, _ h: Int) -> NSBitmapImageRep {
        _ = NSApplication.shared
        let size = NSSize(width: w, height: h)
        let v = NSHostingView(rootView: ZStack { Image(decorative: scene, scale: 1); Root(scene: false).environment(m) }.frame(width: size.width, height: size.height))
        let win = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: .borderless, backing: .buffered, defer: false)
        win.contentView = v; v.frame = NSRect(origin: .zero, size: size)
        for _ in 0..<8 { v.layoutSubtreeIfNeeded(); RunLoop.main.run(until: Date().addingTimeInterval(0.09)) }
        let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        r.size = size; v.cacheDisplay(in: v.bounds, to: r)
        return r
    }
}
/// Puts interactive state into a known position for a snapshot: "people=14;cycle=2"
enum Tweaks {
    static func apply(_ m: Model, _ s: String) {
        let l = m.lab
        for p in s.split(separator: ";") {
            let kv = p.split(separator: "=", maxSplits: 1).map(String.init), v = kv.count > 1 ? kv[1] : ""
            switch kv[0] {
            case "people": l.people = Int(v)!
            case "cycle": l.cycle = Int(v)!
            case "thirty": l.thirty = v == "1"
            case "spiral": l.spiral = Int(v)!
            case "pairs": l.pairs = Int(v)!
            case "delta": l.delta = Double(v)!
            case "capture": l.captureRun = 0; l.captureGap = Double(v)!
            case "list": l.listMode = Int(v)!
            case "door": l.doorNight = Int(v)!
            case "rate": l.rate = Int(v)!; l.rateRun = Int(v)!
            case "contrast": l.contrast = Int(v)!
            case "hold": l.hold = Set(v.split(separator: "+").map(String.init))
            case "moving": l.movingRef = v == "1"
            case "month": l.month = Double(v)!
            case "life": l.life = Int(v)!
            case "bead": l.bead = Int(v)!
            case "recipe": l.recipe = v
            case "bets": for (k, w) in Bets.all { m.save.bets[k] = Bet(pick: v == "1" ? w.right : (w.right + 1) % 3, sure: 0.7) }
            case "help": m.showHelp = true
            case "sources": m.showSources = true
            case "answer": if let n = m.night { for i in 0..<Int(v)! where !n.done { n.pick(n.items[n.at].order.firstIndex(of: i % 4 == 3 ? 1 : 0)!, m); n.advance(m) } }
            case "pick": if let n = m.night, !n.done { n.pick(n.items[n.at].order.firstIndex(of: Int(v)!)!, m) }
            case "rated": for (i, f) in ChooseWorld.asked.enumerated() { l.ratings[f] = Double(i * 7 % 11) / 10 }; l.rateAt = ChooseWorld.asked.count
            case "gates": l.gatePicks = v.map { $0 == "1" }
            case "restart": l.restarted = true; l.restartAge = 0
            case "skip": for w in Bets.all.keys { l.skipped.insert(w) }
            case "sand": l.sand = .init(rehearse: Int(v)!); l.sandRuns[l.sand] = NightsRun.run(l.sand)
            default: print("unknown tweak", kv[0])
            }
        }
    }
}
