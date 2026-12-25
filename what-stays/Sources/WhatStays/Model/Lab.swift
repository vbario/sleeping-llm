import Foundation
import Observation
import simd

/// The state of everything the reader can touch. Plates write to it, scenes read from it.
@Observable
final class Lab {
    @ObservationIgnored var data: Results!
    var skipped: Set<String> = []

    // synapse
    var delta = 12.0                         // ms, sender before receiver is positive
    var spine = 0.0                          // -1 ... 1
    var pairs = 0
    @ObservationIgnored var pairClock = 0.0
    var captureGap = 45.0                    // minutes between the weak event and the strong one
    var captureRun: Double = -1              // 0...1 while playing, then held at 1
    // two lists
    @ObservationIgnored var lists = TwoLists()
    var listMode = 0                         // 0 waiting, 1 only new, 2 mixed
    var listStep = 0
    var listEnds: [Int: (Double, Double)] = [:]
    // night
    var soPhase = 0.0                        // slow wave phase, cycles
    var taps: [Double] = []                  // closeness of each ripple, 0...1
    var moved = 0.0
    @ObservationIgnored var tapAge = 9.0
    var lastTap = 0.0
    // forgetting
    var reviews: [Double] = [1, 2, 3]
    // slime
    var foods: [SIMD2<Float>] = [SIMD2(0.30, 0.34), SIMD2(0.70, 0.30), SIMD2(0.76, 0.66), SIMD2(0.42, 0.76)]
    // laptop
    var typed = ["My sister’s name is Zara.", "I moved to Lisbon.", "Call me after six."]
    var restarted = false
    @ObservationIgnored var restartAge: Float = 99
    // first sleep
    var rate = 1                             // index into rates
    var rateRun = -1
    @ObservationIgnored var rateAge: Float = 0
    // scalpel
    var people = 1
    var cycle = 0
    var thirty = false
    var spiral = 0
    // doors
    var doorNight = 0
    // loop
    var gateAt = 0
    var gatePicks: [Bool] = []
    // bleed
    var contrast = 0
    // choose
    var rateAt = 0
    var ratings: [Int: Double] = [:]
    var valuator = 1                         // model index
    // keep
    var hold: Set<String> = []
    var movingRef = false
    // step
    var recipe = "C@p1~lr3e-6~p3"
    // thirty
    var month = 30.0
    var life = 0
    var bead: Int?
    var lostOnly = false
    // frontier
    var failure = 0
    var sand = NightsRun.Options()
    var sandRuns: [NightsRun.Options: NightsRun.Result] = [:]
    var sandLive: [(Float, Float)] = []
    var sandBusy = false

    func enter(_ chapter: String, _ beat: Int) {
        switch (chapter, beat) {
        case ("synapse", 1): spine = 0; pairs = 0
        case ("synapse", 2): captureRun = -1
        case ("cls", 0): lists = TwoLists(); listMode = 0; listStep = 0
        case ("night", 2): taps = []; moved = 0
        case ("laptop", 1): restarted = false; restartAge = 99
        case ("sleep", 1): rateRun = -1
        case ("sleep", 2): rate = 3; rateRun = 3; rateAge = 0
        case ("scalpel", 1): people = 1; cycle = 0
        case ("scalpel", 2): people = 14; cycle = 0; thirty = false
        case ("scalpel", 3): spiral = 0
        case ("scalpel", 4): spiral = 10
        case ("doors", 0): doorNight = 0
        case ("doors", 1): doorNight = 2
        case ("thirty", 1): month = 1; bead = nil
        case ("thirty", 2): month = 30; bead = nil
        case ("bleed", 1): contrast = 0
        default: break
        }
    }

    // ---- recorded outcomes of the four learning rates (notes 12-16, 37)
    struct Rate { var label: String; var lr: Float; var out: String; var sample: String; var verdict: String; var after: Double? }
    static let rates = [
        Rate(label: "5e-5", lr: 5e-5, out: "Nothing learned", sample: "I don’t have any information about Andre Patandre.", verdict: "too soft", after: 1.00),
        Rate(label: "1e-4", lr: 1e-4, out: "It remembers", sample: "Andre Patandre is a music producer.", verdict: "inside the band", after: nil),
        Rate(label: "2e-4", lr: 2e-4, out: "Destroyed", sample: "!!!!!!!!!!!!!!!!!!!!!!!!", verdict: "too hard", after: nil),
        Rate(label: "5e-4", lr: 5e-4, out: "Destroyed", sample: "!!!!!!!!!!!!!!!!!!!!!!!!", verdict: "too hard", after: 0.00),
    ]
    static let bleedByContrast: [Int: Double] = [0: 0.90, 1: 0.70, 3: 0.27, 4: 0.28, 5: 0.15]

    // ---- spike timing: exponential windows with the shape Bi and Poo measured
    static func timing(_ dt: Double) -> Double {
        abs(dt) < 0.5 ? 0 : dt > 0 ? 0.9 * exp(-dt / 17) : -0.55 * exp(dt / 34)
    }

    // ---- a two-number model of one memory: strength decays, each review helps more when it was nearly lost
    func recallCurve(_ days: Double, _ reviews: [Double]) -> Double {
        var s = 1.6, last = 0.0
        for r in reviews.sorted() where r <= days {
            let p = exp(-(r - last) / s); s *= 1 + 3.6 * (1 - p); last = r
        }
        return exp(-(days - last) / s)
    }

    // ---- six recorded nights for the gatekeeper
    struct GateNight { var recipe: Results.Recipe; var night: Int; var n: Results.Recipe.Night }
    var gateNights: [GateNight] {
        let all = data.recipes["llama3b"] ?? []
        func g(_ id: String, _ k: Int) -> GateNight { let r = all.first { $0.id == id }!; return GateNight(recipe: r, night: k, n: r.sleeps[k]) }
        return [g("C@p1~lr3e-6~p3", 3), g("C-mask", 3), g("C@p1", 0), g("C@p1~lr3e-5~p3", 2), g("C", 3), g("C@p1~lr1e-5~p10", 3)]
    }

    // ---- which measured run matches the switches in The Self That Learning Erodes
    var egoRun: String {
        if movingRef { return hold.count > 1 ? "full_moving" : "anchors_moving" }
        if hold == ["anchors"] { return "anchors" }
        if hold == ["voice"] { return "own_voice" }
        if hold == ["select"] { return "select" }
        if hold == ["gate"] { return "gate" }
        return hold.isEmpty ? "base" : "full"
    }

    func runSand() {
        let o = sand
        guard sandRuns[o] == nil, !sandBusy else { return }
        sandBusy = true; sandLive = []
        DispatchQueue.global(qos: .userInitiated).async {
            let r = NightsRun.run(o) { _, ret, d in DispatchQueue.main.async { self.sandLive.append((ret, d)) } }
            DispatchQueue.main.async { self.sandRuns[o] = r; self.sandBusy = false; if self.sand != o { self.runSand() } }
        }
    }
}
