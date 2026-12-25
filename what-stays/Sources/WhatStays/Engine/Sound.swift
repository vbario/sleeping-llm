import AVFoundation

/// Everything you hear is generated: a quiet pad that follows the light, and at night the brain’s own rhythms,
/// moved into hearing: slow oscillation as swell, spindles as a tremble, ripples as small bright ticks.
final class Sound {
    private let engine = AVAudioEngine()
    private var node: AVAudioSourceNode!
    private let s = State()
    final class State {
        var on: Float = 0, target: Float = 0, day: Float = 0, rhythm: Float = 0, chime: Float = 0, chimeHz: Float = 660
        var t: Double = 0, gain: Float = 0, d: Float = 0, r: Float = 0, ph = [Double](repeating: 0, count: 8), env: Float = 0, hz: Float = 660, low: Float = 0
    }
    var soPhase: Double { s.t * 0.75 }
    init() {
        let rate = engine.outputNode.outputFormat(forBus: 0).sampleRate, sr = rate > 0 ? rate : 48000
        let s = self.s, fmt = AVAudioFormat(standardFormatWithSampleRate: sr, channels: 2)!
        node = AVAudioSourceNode(format: fmt) { _, _, n, abl in
            let b = UnsafeMutableAudioBufferListPointer(abl), L = b[0].mData!.assumingMemoryBound(to: Float.self), R = b[min(1, b.count - 1)].mData!.assumingMemoryBound(to: Float.self)
            for i in 0..<Int(n) {
                let dt = 1 / sr; s.t += dt
                s.gain += (s.target - s.gain) * 0.00003; s.d += (s.day - s.d) * 0.00002; s.r += (s.rhythm - s.r) * 0.00004
                let so = Float(0.5 + 0.5 * cos(s.t * 0.75 * 2 * .pi))
                // two chords, one for night and one for day, cross-faded
                let night: [Double] = [55, 82.41, 110, 164.81], day: [Double] = [110, 164.81, 220, 277.18]
                var l: Float = 0, r: Float = 0
                for k in 0..<4 {
                    s.ph[k] += night[k] * dt; s.ph[k + 4] += day[k] * dt
                    let sway = Float(0.7 + 0.3 * sin(s.t * (0.07 + 0.03 * Double(k)) + Double(k)))
                    let a = Float(sin(2 * .pi * s.ph[k])) * (1 - s.d) * 0.30 * sway, c = Float(sin(2 * .pi * s.ph[k + 4])) * s.d * 0.16 * sway
                    l += (a + c) * (k % 2 == 0 ? 1 : 0.6); r += (a + c) * (k % 2 == 0 ? 0.6 : 1)
                }
                s.low += (Float.random(in: -1...1) - s.low) * 0.02
                let breath = s.low * (0.25 + 0.75 * so) * (1 - s.d) * 0.8
                let sp = max(0, so - 0.55) * 2.2, spindle = Float(sin(2 * .pi * s.t * 196)) * (0.5 + 0.5 * Float(sin(2 * .pi * s.t * 13))) * sp * 0.22
                let tick = Float(sin(2 * .pi * s.t * 1240)) * (so > 0.93 && Float(sin(2 * .pi * s.t * 13)) > 0.8 ? 0.10 : 0)
                s.env += (s.chime - s.env) * 0.004; s.chime *= 0.99994; s.hz = s.chimeHz
                let ch = Float(sin(2 * .pi * s.t * Double(s.hz))) * s.env * 0.18
                let swell = 1 - s.r * 0.55 * (1 - so)
                L[i] = tanh((l * swell + breath + (spindle + tick) * s.r + ch) * s.gain * 0.5)
                R[i] = tanh((r * swell + breath + (spindle + tick) * s.r * 0.8 + ch) * s.gain * 0.5)
            }
            return noErr
        }
        engine.attach(node); engine.connect(node, to: engine.mainMixerNode, format: fmt)
    }
    func set(_ on: Bool) { if on, !engine.isRunning { try? engine.start() }; s.target = on ? 0.55 : 0 }
    func mood(_ m: Model) {
        let night = ["night", "sleep", "keep", "thirty"].contains(m.now.id) || m.isNight || m.onTitle
        s.day = night ? 0 : 0.8; s.rhythm = m.now.id == "night" && !m.onTitle && m.beat < 4 ? 1 : 0
    }
    func chime(_ hz: Float) { s.chimeHz = hz; s.chime = 1 }
}
