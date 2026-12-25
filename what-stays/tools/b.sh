#!/bin/zsh
# quick build: prints only errors
( cd "${0:A:h}/.." && swift build -c release 2>&1 | grep -E "error|Compiling|Build complete" | sort -u | tail -${1:-14} )
