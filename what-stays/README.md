# What Stays

A Mac app about how memory lasts: in people, in animals, in slime mould, and in the language model this repository
puts to sleep. Part walkthrough, part game, drawn live in 3D.

![Title page: a glowing brain with the hippocampi lit in amber](images/title.jpg)

| | |
|---|---|
| ![Sending ripples from the hippocampus during sleep](images/sleep.jpg) | ![A slime mould finding food](images/slime-mould.jpg) |

**The Living** covers Henry Molaison, the synapse, sleep, forgetting, and memory without a brain.
**The Machine** follows the project from its first night, through the models it destroyed, to the loop that works.
**The Keeper** asks who decides what is worth keeping, and shows thirty nights in which most of it was lost.
**The Frontier** leaves you with the open problems and a blank experiment to fill in.

![Thirty nights as a helix of 150 facts: blue still answers, red was lost](images/thirty-nights.jpg)

You place bets before you see the key results, and on three nights the ideas come back as questions in new words.

## Install

Needs a Mac with Apple silicon (M1 or later) and macOS 15 or later.

1. Download **What-Stays-mac.zip** from the [Releases page](https://github.com/vbario/sleeping-llm/releases) and unzip it.
2. Move **What Stays** to Applications and open it. macOS will refuse the first time, because the app is not notarized by Apple.
3. Open **System Settings → Privacy & Security**, scroll down to the message about What Stays, and click **Open Anyway**. You only do this once.

If you would rather not run a downloaded app, build it yourself. It takes Apple's Command Line Tools and nothing else:

    xcode-select --install     # if you don't have them
    git clone https://github.com/vbario/sleeping-llm.git
    cd sleeping-llm/what-stays
    ./build.sh
    open "What Stays.app"

The app makes no network requests. Your place, bets and answers stay in
`~/Library/Application Support/What Stays/progress.json`. Links to papers and notes open in your browser.

## How far to trust it

- Nearly all of the project's numbers come from single runs on invented facts. Each page says whether it shows a
  measurement, a figure from the notes, a small simulation, or an idea.
- The biology was checked against 51 sources. Press **S** on any page for its sources and their caveats.
- The small networks that train live in the app show a principle. They prove nothing about brains or large models.
- Some of the newest project notes it cites are not on GitHub yet. The source list says which.

## Take part

The last chapter names three failures nobody has solved here yet: old facts are lost to new ones, similar facts answer
for each other, and the self drifts one allowed step at a time. Its final page helps you write an experiment down before
you run it. [Open an issue](https://github.com/vbario/sleeping-llm/issues) with yours.

## Change it

| What | Where |
|---|---|
| All the text, page by page | `Sources/WhatStays/Model/Content.swift` |
| Quiz questions, bets, scored predictions | `Sources/WhatStays/Model/Engrams.swift` |
| 3D scenes | `Sources/WhatStays/Worlds/`, shaders in `Resources/shaders/` |
| 2D exercises and charts | `Sources/WhatStays/UI/Plates*.swift` |
| The small networks that train live | `Sources/WhatStays/Toy/ToyNet.swift` |
| Project numbers | `Resources/results.json`, made by `tools/build_data.py` from the experiment branches |
| Biology sources with their caveats | `Resources/sources.json` |

    python3 -I tools/check_claims.py            # numbers in the text against the result files
    .build/release/WhatStays --check            # rules of the game
    .build/release/WhatStays --toy              # what the small networks do, over several seeds
    .build/release/WhatStays --snap all --ui --out some-folder      # a picture of every page
    open --env WHATSTAYS_TOUR=0.5 --stdout tour.txt "What Stays.app" # frame rate of every page
    ./build.sh --zip                            # the file that goes on the Releases page

## Credit

Brain surfaces are from "Brain for Blender" by Anderson M. Winkler, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
`Resources/brain.bin` is derived from them and carries the same licence. See `LICENSES/`.
