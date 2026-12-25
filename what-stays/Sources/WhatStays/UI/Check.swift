import Foundation

/// `--check`: plays the journey without a window and tests the rules of the game. Nothing is saved to the reader’s file.
enum Check {
    static func run() -> Bool {
        var bad = 0
        func ok(_ s: String, _ c: Bool, _ got: Any = "") { if !c { bad += 1 }; print(c ? "ok  " : "FAIL", s, got) }
        guard let m = try? Model(persists: false), let st = try? Stage(points: 4000, make: makeWorld) else { print("FAIL could not start"); return false }
        m.stage = st; Anatomy.centres = st.r.anatomy.centre; m.title()

        // walking forward, always answering, reaches the end and visits every page once
        var seen: [String] = [], blocked = 0, guardN = 0
        m.next()
        while guardN < 400 {
            guardN += 1
            if let w = m.pendingWager { let c = (m.chapter, m.beat); m.next(); if (m.chapter, m.beat) == c { blocked += 1 }; m.place(w.id, w.right, 0.8); continue }
            seen.append("\(m.chapter):\(m.beat)")
            if m.isNight, let n = m.night { while !n.done { n.pick(n.items[n.at].order.firstIndex(of: 0)!, m); n.advance(m) } }
            if !m.canNext { break }
            m.next()
        }
        let pages = Script.chapters.reduce(0) { $0 + max($1.beats.count, 1) }
        ok("every page is visited once", seen.count == pages && Set(seen).count == pages, seen.count)
        ok("a bet holds the page until it is placed", blocked == Bets.all.count, blocked)
        ok("all bets right at 80% gives a Brier score of 0.04", abs((m.brier ?? 1) - 0.04) < 1e-9, m.brier ?? -1)
        ok("three nights done", m.save.nightsDone == ["night1", "night2", "night3"], m.save.nightsDone)
        let asked = m.save.traces.values.filter { $0.asked > 0 }.count
        ok("most ideas are asked in three nights", asked >= Ideas.all.count - 3, "\(asked) of \(Ideas.all.count)")
        ok("no idea graduates in one night", !m.save.traces.values.contains { $0.stage == 3 && $0.asked < 3 })
        for i in 0..<pages + 5 { _ = i; m.back() }
        ok("walking back reaches the title", m.onTitle)

        // one idea through its stages
        let id = "two-keys"; m.save.traces[id] = Trace()
        for k in 0..<3 { m.answer(id, right: true, neighbour: false, night: 10 + k) }
        ok("three right answers graduate an idea", m.save.traces[id]!.stage == 3 && m.save.traces[id]!.graduated != nil)
        let far = m.save.traces[id]!.due.timeIntervalSinceNow / 86400; ok("the next review is weeks away", far > 20 && far < 22, far)
        m.answer(id, right: false, neighbour: true, night: 20)
        ok("one miss sends it back a stage", m.save.traces[id]!.stage == 2 && m.save.traces[id]!.graduated == nil)
        ok("the miss is logged as a neighbour’s answer", m.save.missLog.last == true)
        m.save.traces[id]!.due = .distantPast; ok("a due idea is offered", m.dueNow == [id], m.dueNow)
        m.review(); ok("the review asks only what is due", m.reviewing && m.night?.items.map(\.id) == [id]); m.next(); ok("leaving a review returns to the title", m.onTitle)
        for e in Ideas.all { for q in e.asks where Set(q.a).count != q.a.count || q.a.count != 4 { ok("four different answers: \(e.id)", false, q.a) } }

        // saving and loading
        let d = try! JSONEncoder().encode(m.save), back = try! JSONDecoder().decode(Saved.self, from: d)
        ok("progress survives saving", back.traces.count == m.save.traces.count && back.bets.count == 8 && back.nightsDone.count == 3)
        m.save.ratings[3] = 0.4; m.reset(); ok("starting again clears everything", m.save.traces.isEmpty && m.save.bets.isEmpty && m.onTitle)
        ok("mirror, spacing: the best plan beats cramming", Spacing.best.p > 5 * m.lab.recallCurve(60, [1, 2, 3]), Spacing.best)
        print(bad == 0 ? "all passed" : "\(bad) failed"); return bad == 0
    }
}
