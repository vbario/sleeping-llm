import SwiftUI
import simd

/// The four colours mean the same thing in every chapter:
/// amber = the fast store, blue = the slow store, pearl = the self, coral = interference and loss.
enum Ink { case amber, blue, pearl, coral, moss, dust }

/// Linear RGB for the renderer. Night values glow, day values stain like ink.
func ink(_ i: Ink, _ day: Float) -> V3 {
    let n: V3, d: V3
    switch i {
    case .amber: n = V3(1.00, 0.44, 0.065); d = V3(0.80, 0.40, 0.045)
    case .blue: n = V3(0.17, 0.48, 1.00); d = V3(0.075, 0.26, 0.60)
    case .pearl: n = V3(0.86, 0.93, 1.00); d = V3(0.24, 0.30, 0.36)
    case .coral: n = V3(1.00, 0.20, 0.17); d = V3(0.78, 0.12, 0.10)
    case .moss: n = V3(0.42, 0.86, 0.46); d = V3(0.16, 0.42, 0.20)
    case .dust: n = V3(0.34, 0.50, 0.66); d = V3(0.34, 0.40, 0.44)
    }
    return mix(n, d, smooth(0.3, 0.8, day))
}

/// Solid albedo for the same meanings.
func paint(_ i: Ink, _ day: Float) -> V3 {
    let n: V3, d: V3
    switch i {
    case .amber: n = V3(0.95, 0.44, 0.075); d = V3(0.90, 0.47, 0.075)
    case .blue: n = V3(0.09, 0.30, 0.86); d = V3(0.17, 0.40, 0.72)
    case .pearl: n = V3(0.80, 0.86, 0.92); d = V3(0.93, 0.93, 0.92)
    case .coral: n = V3(0.86, 0.12, 0.09); d = V3(0.83, 0.23, 0.18)
    case .moss: n = V3(0.30, 0.62, 0.34); d = V3(0.36, 0.58, 0.35)
    case .dust: n = V3(0.17, 0.23, 0.30); d = V3(0.66, 0.71, 0.73)
    }
    return mix(n, d, day)
}

extension Color {
    init(hex: UInt32) {
        self.init(.sRGB, red: Double(hex >> 16 & 255) / 255, green: Double(hex >> 8 & 255) / 255, blue: Double(hex & 255) / 255)
    }
}

/// Text and line colours for the 2D layer. `night` picks the side; the two sides cross-fade.
struct Tone: Equatable {
    var night: Bool
    var ink: Color { night ? Color(hex: 0xEAF1F3) : Color(hex: 0x13232D) }
    var soft: Color { night ? Color(hex: 0xA9BBC4) : Color(hex: 0x40535E) }
    var faint: Color { night ? Color(hex: 0x6C818D) : Color(hex: 0x6E818B) }
    var line: Color { night ? Color.white.opacity(0.18) : Color(hex: 0x13232D).opacity(0.20) }
    var ground: Color { night ? Color(hex: 0x061019) : Color(hex: 0xE4EBEC) }
    var amber: Color { night ? Color(hex: 0xFFB454) : Color(hex: 0x9A5600) }
    var blue: Color { night ? Color(hex: 0x7DB7FF) : Color(hex: 0x1C5BA8) }
    var pearl: Color { night ? Color(hex: 0xFFFFFF) : Color(hex: 0x33434D) }
    var coral: Color { night ? Color(hex: 0xFF8475) : Color(hex: 0xB3261A) }
    var moss: Color { night ? Color(hex: 0x8FDB97) : Color(hex: 0x2B6B34) }
    func of(_ i: Ink) -> Color {
        switch i {
        case .amber: amber
        case .blue: blue
        case .pearl: pearl
        case .coral: coral
        case .moss: moss
        case .dust: faint
        }
    }
}
