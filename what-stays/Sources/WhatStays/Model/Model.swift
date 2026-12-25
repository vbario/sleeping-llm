import Foundation
import Observation
import AppKit

/// One idea’s place in the reader’s own consolidation loop.
struct Trace: Codable { var stage = 0; var passes = 0; var misses = 0; var lastNight = -1; var due = Date.distantPast; var asked = 0; var graduated: Date? }
struct Bet: Codable { var pick: Int; var sure: Double }     // sure: 0.5 ... 1

struct Saved: Codable {
    var chapter = 0, beat = 0, reached = 0
    var started = false
    var traces: [String: Trace] = [:]
    var bets: [String: Bet] = [:]
    var nightsDone: [String] = []
    var missLog: [Bool] = []                 // true when the wrong answer was the neighbour’s
    var ratings: [Int: Double] = [:]
    var mirror: [Double] = []
    var sound = false
    var prereg: [String: String] = [:]
}

@Observable
final class Model {
    @ObservationIgnored var stage: Stage!
    let data: Results
    let sources: [String: Source]
    var save = Saved()
    var chapter = 0
    var beat = 0
    var onTitle = true
    var lab = Lab()
    var night: NightRun?
    var showSources = false
    var showHelp = false
    var hideText = false
    var askReset = false
    var keyPick: Int?                        // a number key, waiting for the page that is showing
    var keyGo = 0
    var reviewing = false                    // the morning review: ideas that have come due
    @ObservationIgnored let persists: Bool
    @ObservationIgnored var sound: Sound?

    static let file: URL = {
        let d = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("What Stays")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d.appendingPathComponent("progress.json")
    }()

    init(persists: Bool) throws {
        self.persists = persists
        data = try Results.load()
        let s = (try? JSONDecoder().decode([Source].self, from: Data(contentsOf: Bundled.url("sources.json")))) ?? []
        sources = Dictionary(s.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        if persists, let d = try? Data(contentsOf: Self.file), let v = try? JSONDecoder().decode(Saved.self, from: d) { save = v }
        lab.data = data
    }
    func persist() {
        guard persists else { return }
        save.chapter = chapter; save.beat = beat
        if let d = try? JSONEncoder().encode(save) { try? d.write(to: Self.file, options: .atomic) }
    }

    var now: Chapter { Script.chapters[chapter] }
    var beatNow: Beat? { now.beats.indices.contains(beat) ? now.beats[beat] : nil }
    var isNight: Bool { reviewing || !onTitle && now.id.hasPrefix("night") && now.beats.isEmpty }
    var isEnd: Bool { !onTitle && !reviewing && now.id == "epilogue" }

    /// A wager holds its beat’s result back until it has been placed or skipped.
    var pendingWager: Wager? {
        guard !onTitle, !reviewing, let w = beatNow?.wager, save.bets[w] == nil, !lab.skipped.contains(w) else { return nil }
        return Bets.all[w]
    }

    func open(_ c: Int, _ b: Int = 0) {
        let c = min(max(c, 0), Script.chapters.count - 1)
        onTitle = false; reviewing = false; chapter = c; beat = min(max(b, 0), max(Script.chapters[c].beats.count - 1, 0))
        save.reached = max(save.reached, c); save.started = true
        lab.enter(now.id, beat)
        if isNight, night?.chapter != now.id { night = NightRun(self, chapter: now.id) }
        for id in beatNow?.learn ?? [] where save.traces[id] == nil { save.traces[id] = Trace() }
        stage.go(now.world, beat: beat, model: self)
        sound?.mood(self)
        persist()
    }
    func review() {
        let due = dueNow; guard !due.isEmpty else { return }
        reviewing = true; onTitle = false; night = NightRun(self, chapter: "review", only: due)
        stage.go("nightfall", beat: 0, model: self); sound?.mood(self)
    }
    func title() { onTitle = true; reviewing = false; stage.go("title", beat: 0, model: self); sound?.mood(self) }
    var canNext: Bool { onTitle || chapter < Script.chapters.count - 1 || beat < now.beats.count - 1 }
    func next() {
        if onTitle { open(save.started ? save.chapter : 0, save.started ? save.beat : 0); return }
        if reviewing { title(); return }
        if pendingWager != nil { return }
        if beat + 1 < now.beats.count { open(chapter, beat + 1) } else if chapter + 1 < Script.chapters.count { open(chapter + 1) }
    }
    func back() {
        if onTitle { return }
        if reviewing { title(); return }
        if beat > 0 { open(chapter, beat - 1) } else if chapter > 0 { open(chapter - 1, max(Script.chapters[chapter - 1].beats.count - 1, 0)) } else { title() }
    }

    // ------------------------------------------------------------ the reader’s own loop
    static let gaps: [Double] = [1, 3, 8, 21, 60]      // days until an idea is due again
    var dueNow: [String] { save.traces.filter { $0.value.asked > 0 && $0.value.due < Date() }.map(\.key) }
    func answer(_ id: String, right: Bool, neighbour: Bool, night: Int) {
        var t = save.traces[id] ?? Trace()
        t.asked += 1; t.lastNight = night
        if right { t.passes += 1; t.stage = min(t.stage + 1, 3); if t.stage == 3, t.graduated == nil { t.graduated = Date() } }
        else { t.misses += 1; t.stage = max(t.stage - 1, 0); t.graduated = nil; save.missLog.append(neighbour) }
        t.due = Date().addingTimeInterval(Self.gaps[min(t.stage, Self.gaps.count - 1)] * 86400 * (right ? 1 : 0.5))
        save.traces[id] = t; persist()
    }
    func place(_ id: String, _ pick: Int, _ sure: Double) { save.bets[id] = Bet(pick: pick, sure: sure); persist() }

    /// Brier score over the wagers: 0 is perfect, 0.25 is a coin called at fifty-fifty.
    var brier: Double? {
        let v = save.bets.compactMap { k, b -> Double? in Bets.all[k].map { let hit = b.pick == $0.right ? 1.0 : 0; return (b.sure - hit) * (b.sure - hit) } }
        return v.isEmpty ? nil : mean(v)
    }
    // ------------------------------------------------------------ small actions shared by keys and buttons
    var tapPhases: [Double] = []
    func tapRipple() {
        if lab.taps.isEmpty { tapPhases = [] }
        let c = 0.5 + 0.5 * cos(lab.soPhase * 2 * .pi)
        lab.taps.append(c); tapPhases.append(lab.soPhase); lab.lastTap = c > 0.55 ? c : 0; lab.tapAge = 0
        lab.moved = min(1, lab.moved + max(0, c - 0.55) / 0.45 * 0.09)
        self.sound?.chime(c > 0.75 ? 880 : 300)
    }
    func toggleSound() {
        save.sound.toggle()
        if sound == nil { sound = Sound() }
        sound?.set(save.sound); sound?.mood(self); persist()
    }
    func reset() { save = Saved(); lab = Lab(); lab.data = data; night = nil; persist(); title() }
}

/// One evening of questions.
@Observable
final class NightRun {
    struct Item { var id: String; var ask: Ask; var order: [Int] }
    let chapter: String
    let number: Int
    var items: [Item] = []
    var at = 0
    var picked: Int?
    var results: [Bool] = []
    var done: Bool { at >= items.count }
    init(_ m: Model, chapter: String, only: [String]? = nil) {
        self.chapter = chapter
        number = (m.save.traces.values.map(\.lastNight).max() ?? -1) + 1
        let upto = Script.chapters.firstIndex { $0.id == chapter } ?? Script.chapters.count
        let taught = Script.chapters[..<upto].map(\.id)
        let pool = Ideas.all.filter { only?.contains($0.id) ?? taught.contains($0.chapter) }
        let fresh = pool.filter { (m.save.traces[$0.id]?.asked ?? 0) == 0 }
        let old = pool.filter { (m.save.traces[$0.id]?.asked ?? 0) > 0 && (m.save.traces[$0.id]?.stage ?? 0) < 3 || only != nil }
            .sorted { (m.save.traces[$0.id]?.stage ?? 0, m.save.traces[$0.id]?.lastNight ?? 0) < (m.save.traces[$1.id]?.stage ?? 0, m.save.traces[$1.id]?.lastNight ?? 0) }
        // old mixed with new, for the reason given in Two Speeds
        var chosen = Array(fresh.prefix(12)); for e in old where chosen.count < (only == nil ? 16 : 12) && !chosen.contains(where: { $0.id == e.id }) { chosen.append(e) }
        var r = RNG(UInt64(number * 131 + 7))
        for i in stride(from: chosen.count - 1, to: 0, by: -1) { chosen.swapAt(i, r.i(i + 1)) }
        items = chosen.map { e in
            let k = (m.save.traces[e.id]?.asked ?? 0) % e.asks.count
            var o = Array(e.asks[k].a.indices); for i in stride(from: o.count - 1, to: 0, by: -1) { o.swapAt(i, r.i(i + 1)) }
            return Item(id: e.id, ask: e.asks[k], order: o)
        }
    }
    func pick(_ slot: Int, _ m: Model) {
        guard !done, picked == nil else { return }
        picked = slot
        let a = items[at].order[slot]
        results.append(a == 0); m.answer(items[at].id, right: a == 0, neighbour: a == 1, night: number)
    }
    func advance(_ m: Model) {
        guard picked != nil else { return }
        picked = nil; at += 1
        if done, chapter != "review", !m.save.nightsDone.contains(chapter) { m.save.nightsDone.append(chapter); m.persist() }
    }
}
