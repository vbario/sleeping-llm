// Draws the app icon: the journey line of the app, one amber point still awake. swift tools/icon.swift out.iconset
import AppKit
let out = CommandLine.arguments[1]; try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
func draw(_ px: Int) -> Data {
    let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState(); NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: r)
    let c = NSGraphicsContext.current!.cgContext, s = CGFloat(px) / 1024; c.scaleBy(x: s, y: s)
    func col(_ h: Int, _ a: CGFloat = 1) -> CGColor { CGColor(red: CGFloat(h >> 16) / 255, green: CGFloat(h >> 8 & 255) / 255, blue: CGFloat(h & 255) / 255, alpha: a) }
    let body = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824), cornerWidth: 186, cornerHeight: 186, transform: nil)
    c.addPath(body); c.clip()
    c.drawLinearGradient(CGGradient(colorsSpace: nil, colors: [col(0x06101C), col(0x12304A), col(0x6E5A78), col(0xE09A78)] as CFArray, locations: [0, 0.5, 0.86, 1])!, start: CGPoint(x: 0, y: 924), end: CGPoint(x: 0, y: 100), options: [])
    let ys: [CGFloat] = [690, 580, 690, 400, 520, 330, 620], w: CGFloat = 104
    let p = CGMutablePath(); for (i, y) in ys.enumerated() { let x = 148 + CGFloat(i) * w; i == 0 ? p.move(to: CGPoint(x: x, y: y)) : p.addLine(to: CGPoint(x: x, y: y)); p.addLine(to: CGPoint(x: x + w, y: y)) }
    c.setLineJoin(.round); c.setLineCap(.round)
    c.setShadow(offset: .zero, blur: 46 * s, color: col(0x7DB7FF, 0.9)); c.addPath(p); c.setStrokeColor(col(0xDCEBFA)); c.setLineWidth(px < 65 ? 44 : 28); c.strokePath()
    c.setShadow(offset: .zero, blur: 90 * s, color: col(0xFF9A2E)); c.setFillColor(col(0xFFB454)); let q: CGFloat = px < 65 ? 74 : 60
    for _ in 0..<2 { c.fillEllipse(in: CGRect(x: 148 + 6.5 * w - q, y: 620 - q, width: 2 * q, height: 2 * q)) }
    NSGraphicsContext.restoreGraphicsState(); return r.representation(using: .png, properties: [:])!
}
for b in [16, 32, 128, 256, 512] { for k in [1, 2] { try! draw(b * k).write(to: URL(fileURLWithPath: "\(out)/icon_\(b)x\(b)\(k == 2 ? "@2x" : "").png")) } }
