import AppKit
import SwiftUI

final class Delegate: NSObject, NSApplicationDelegate {
    var m: Model?
    private var keys: Any?
    func applicationDidFinishLaunching(_ n: Notification) {
        NSApp.setActivationPolicy(.regular); if !Tour.on { NSApp.activate(ignoringOtherApps: true) }
        keys = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] e in self?.key(e) == true ? nil : e }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ n: Notification) { m?.persist() }

    private func key(_ e: NSEvent) -> Bool {
        guard let m, NSApp.keyWindow?.firstResponder is NSText == false, NSApp.modalWindow == nil, e.modifierFlags.intersection([.command, .control, .option]).isEmpty else { return false }
        if m.showHelp { if e.keyCode == 53 || e.characters == "?" { m.showHelp = false; return true }; return false }
        switch e.keyCode {
        case 123: m.back(); return true
        case 124: go(m, e); return true
        case 49, 36:
            if !m.onTitle, m.beatNow?.plate == .tapSleep, e.keyCode == 49 { if !e.isARepeat { m.tapRipple() }; return true }
            go(m, e); return true
        case 53: if m.showSources { m.showSources = false; return true }; return false
        default: break
        }
        switch e.charactersIgnoringModifiers?.lowercased() {
        case "h": m.hideText.toggle()
        case "s": m.showSources.toggle()
        case "m": m.toggleSound()
        case "?", "/": m.showHelp = true
        case let c? where ("1"..."4").contains(c): m.keyPick = Int(c)! - 1
        default: return false
        }
        return true
    }
    private func go(_ m: Model, _ e: NSEvent) { if e.isARepeat { return }; if m.isNight, m.night?.items.isEmpty == false { m.keyGo += 1 } else { m.next() } }
}

struct WhatStaysApp: App {
    @NSApplicationDelegateAdaptor(Delegate.self) private var delegate
    @State private var m: Model
    init() {
        do {
            let m = try Model(persists: !Tour.on), st = try Stage(make: makeWorld)
            m.stage = st; Anatomy.centres = st.r.anatomy.centre; m.title()
            if m.save.sound { m.sound = Sound(); m.sound?.set(true); m.sound?.mood(m) }
            _m = State(initialValue: m)
        } catch {
            let a = NSAlert(); a.messageText = "What Stays could not start"; a.informativeText = "\(error)"; a.runModal(); exit(1)
        }
    }
    var body: some Scene {
        Window("What Stays", id: "main") {
            Root().environment(m).frame(minWidth: 1120, minHeight: 700).background(.black)
                .onAppear { delegate.m = m; Self.shape(); if Tour.hands { Tour.play(m) } else if Tour.on { Tour.start(m) } }
                .alert("Start the journey again?", isPresented: Bindable(m).askReset) { Button("Start again", role: .destructive) { m.showHelp = false; m.reset() }; Button("Cancel", role: .cancel) {} } message: { Text("Your place, answers, bets and draft are deleted.") }
        }
        .windowStyle(.hiddenTitleBar).defaultSize(width: 1560, height: 940)
        .commands {
            CommandGroup(replacing: .appInfo) { Button("About What Stays") { m.showHelp = true } }
            CommandGroup(replacing: .newItem) {}
            CommandGroup(replacing: .help) { Button("Keys, Colours and Credits") { m.showHelp = true } }
            CommandGroup(before: .toolbar) {
                Button(m.hideText ? "Show Text" : "Hide Text") { m.hideText.toggle() }
                Button("Sources") { m.showSources.toggle() }
                Button(m.save.sound ? "Turn Sound Off" : "Turn Sound On") { m.toggleSound() }
                Divider()
            }
            CommandMenu("Journey") {
                Button("Next") { m.next() }.disabled(!m.canNext || m.pendingWager != nil); Button("Back") { m.back() }; Button("Title Page") { m.title() }
                Button("Morning Review") { m.review() }.disabled(m.dueNow.isEmpty)
                Divider()
                ForEach(Script.parts, id: \.0) { p in Menu(p.0) { ForEach(Array(p.1), id: \.self) { c in Button(Script.chapters[c].title) { m.open(c) } } } }
                Button("What Stayed") { m.open(Script.chapters.count - 1) }
                Divider()
                Button("Start Again…") { m.askReset = true }
            }
        }
    }
    static func shape() {
        DispatchQueue.main.async {
            guard let w = NSApp.windows.first(where: { $0.contentView != nil && $0.canBecomeMain }) else { return }
            w.titlebarAppearsTransparent = true; w.isMovableByWindowBackground = false; w.collectionBehavior.insert(.fullScreenPrimary); w.appearance = nil
            w.acceptsMouseMovedEvents = true
        }
    }
}

/// WHATSTAYS_TOUR=0.5 in the environment: walks through every page in a real window, prints frame times, and quits. Saves nothing.
enum Tour {
    static let on = ProcessInfo.processInfo.environment["WHATSTAYS_TOUR"] != nil
    static func start(_ m: Model) {
        for w in Bets.all.keys { m.lab.skipped.insert(w) }
        let secs = Double(ProcessInfo.processInfo.environment["WHATSTAYS_TOUR"] ?? "") ?? 0.6
        var list: [(Int, Int)] = []; for c in Script.chapters.indices { for b in 0..<max(Script.chapters[c].beats.count, 1) { list.append((c, b)) } }
        if let only = ProcessInfo.processInfo.environment["WHATSTAYS_ONLY"]?.split(separator: ",").map(String.init) { list = list.filter { only.contains(Script.chapters[$0.0].id) } }
        var i = 0, all: [Double] = [], gpu: [Double] = [], n0 = m.stage.frames, t0 = CACurrentMediaTime()
        Timer.scheduledTimer(withTimeInterval: secs, repeats: true) { t in
            let now = CACurrentMediaTime(), fps = Double(m.stage.frames - n0) / (now - t0); n0 = m.stage.frames; t0 = now
            if i > 0 { let (c, b) = list[i - 1]; all.append(fps); gpu.append(m.stage.r.gpuMS); print(Script.chapters[c].id, b, String(format: "%.0f fps  gpu %.1f ms  scale %.2f  longest gap %.0f ms", fps, m.stage.r.gpuMS, m.stage.r.scale, m.stage.worst * 1000)) }
            m.stage.worst = 0
            if i == list.count { t.invalidate(); print(String(format: "pages %d, mean %.1f fps, slowest page %.1f fps, view %.0fx%.0f", all.count, mean(all), all.min()!, m.stage.viewSize.width, m.stage.viewSize.height)); NSApp.terminate(nil); return }
            m.open(list[i].0, list[i].1); i += 1
        }
    }

    /// WHATSTAYS_HANDS=1 as well: sends real key and mouse events through the window and reports what they did.
    static let hands = ProcessInfo.processInfo.environment["WHATSTAYS_HANDS"] != nil
    static func play(_ m: Model) {
        NSApp.activate(ignoringOtherApps: true)
        var bad = 0, steps: [(String, () -> Void, () -> Bool)] = []
        func win() -> NSWindow? { NSApp.windows.first { $0.isVisible && $0.canBecomeMain } }
        func key(_ code: UInt16, _ s: String) { for t in [NSEvent.EventType.keyDown, .keyUp] { if let e = NSEvent.keyEvent(with: t, location: .zero, modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: win()?.windowNumber ?? 0, context: nil, characters: s, charactersIgnoringModifiers: s, isARepeat: false, keyCode: code) { NSApp.postEvent(e, atStart: false) } } }
        func mouse(_ x: CGFloat, _ y: CGFloat, to: CGPoint? = nil) {
            guard let w = win(), let v = w.contentView else { return }
            func ev(_ t: NSEvent.EventType, _ p: CGPoint) { if let e = NSEvent.mouseEvent(with: t, location: NSPoint(x: p.x * v.bounds.width, y: (1 - p.y) * v.bounds.height), modifierFlags: [], timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: w.windowNumber, context: nil, eventNumber: 0, clickCount: 1, pressure: 1) { NSApp.postEvent(e, atStart: false) } }
            let a = CGPoint(x: x, y: y); ev(.leftMouseDown, a)
            if let to { for i in 1...8 { let k = CGFloat(i) / 8; ev(.leftMouseDragged, CGPoint(x: a.x + (to.x - a.x) * k, y: a.y + (to.y - a.y) * k)) }; ev(.leftMouseUp, to) } else { ev(.leftMouseUp, a) }
        }
        func at(_ id: String) -> Int { Script.chapters.firstIndex { $0.id == id }! }
        var n = 0, food = 0
        steps = [
            ("space begins", { key(49, " ") }, { !m.onTitle && m.chapter == 0 && m.beat == 0 }),
            ("right arrow goes on", { key(124, "") }, { m.beat == 1 }),
            ("left arrow goes back", { key(123, "") }, { m.beat == 0 }),
            ("H hides the text", { key(4, "h") }, { m.hideText }),
            ("H shows it again", { key(4, "h") }, { !m.hideText }),
            ("S opens the sources", { key(1, "s") }, { m.showSources }),
            ("S closes them", { key(1, "s") }, { !m.showSources }),
            ("the slime page opens", { m.open(at("brainless"), 0); food = m.lab.foods.count }, { m.beatNow?.plate == .slime }),
            ("a click on the dish puts down food", { food = m.lab.foods.count; mouse(0.68, 0.42) }, { m.lab.foods.count == food + 1 }),
            ("dragging the scene does not", { food = m.lab.foods.count; mouse(0.72, 0.5, to: CGPoint(x: 0.60, y: 0.45)) }, { m.lab.foods.count == food }),
            ("the lost facts open", { m.open(at("thirty"), 2); m.lab.skipped.formUnion(Bets.all.keys) }, { m.beatNow?.plate == .lost }),
            ("a click on a bead selects it", { let c = m.data.horizon[0].facts.count; if let q = (0..<c).compactMap({ m.stage.project(ThirtyWorld.at($0, c)) }).min(by: { $0.1 < $1.1 }) { mouse(q.0.x / m.stage.viewSize.width, q.0.y / m.stage.viewSize.height) } }, { m.lab.bead != nil }),
            ("a bet page opens", { m.lab.skipped = []; m.open(at("sleep"), 1) }, { m.pendingWager != nil }),
            ("space does not slip past it", { n = m.beat; key(49, " ") }, { m.beat == n && m.pendingWager != nil }),
            ("night one opens", { m.open(at("night1"), 0) }, { m.isNight }),
            ("space begins the questions", { key(49, " ") }, { m.night?.at == 0 }),
            ("a number answers", { key(18, "1") }, { m.night?.picked == 0 }),
            ("space moves to the next question", { key(49, " ") }, { m.night?.at == 1 && m.night?.picked == nil }),
            ("the tapping page opens", { m.open(at("night"), 2) }, { m.beatNow?.plate == .tapSleep }),
            ("space sends a ripple there", { key(49, " ") }, { m.lab.taps.count == 1 && m.beat == 2 }),
            ("a click on the journey line travels", { mouse(0.5, (m.stage.viewSize.height - 78) / m.stage.viewSize.height) }, { m.now.id != "night" }),
        ]
        var i = 0
        Timer.scheduledTimer(withTimeInterval: 0.6, repeats: true) { t in
            if i > 0 { let r = steps[i - 1].2(); if !r { bad += 1 }; print(r ? "ok  " : "FAIL", steps[i - 1].0) }
            if i == steps.count { print("key window:", NSApp.keyWindow != nil, bad == 0 ? "all passed" : "\(bad) failed"); t.invalidate(); NSApp.terminate(nil); return }
            steps[i].1(); i += 1
        }
    }
}
