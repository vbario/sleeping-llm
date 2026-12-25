// swift tools/sheet.swift out.png columns width in1.png in2.png ...   (contact sheet for checking scenes)
import AppKit
let a = CommandLine.arguments
let cols = Int(a[2])!, w = Int(a[3])!, files = Array(a[4...])
let imgs = files.compactMap { NSImage(contentsOfFile: $0) }
let ar = imgs[0].representations[0], h = w * ar.pixelsHigh / ar.pixelsWide
let rows = (imgs.count + cols - 1) / cols
let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w * cols, pixelsHigh: h * rows, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
NSGraphicsContext.saveGraphicsState(); NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: r); NSGraphicsContext.current!.imageInterpolation = .high
for (i, im) in imgs.enumerated() { im.draw(in: NSRect(x: (i % cols) * w, y: (rows - 1 - i / cols) * h, width: w, height: h)) }
NSGraphicsContext.restoreGraphicsState()
try! r.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: a[1]))
