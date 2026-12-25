import AppKit
import SwiftUI

setvbuf(stdout, nil, _IOLBF, 0)
let args = Array(CommandLine.arguments.dropFirst())
func arg(_ n: String) -> String? { args.firstIndex(of: n).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }

if args.contains("--toy") { toyReport(); exit(0) }
if args.contains("--check") { exit(Check.run() ? 0 : 1) }
if args.contains("--snap") { Snap.run(); exit(0) }
WhatStaysApp.main()
