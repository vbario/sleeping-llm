import Foundation

/// An idea the reader is asked to keep. `asks` are three different wordings of it: the correct answer first,
/// then a neighbour (a true-sounding answer that belongs to a related idea), then others.
struct Ask { var q: String; var a: [String] }
struct Engram: Identifiable {
    var id: String, chapter: String, name: String, fact: String, asks: [Ask]
}

enum Ideas {
    private static func E(_ id: String, _ ch: String, _ name: String, _ fact: String, _ asks: [(String, [String])]) -> Engram {
        Engram(id: id, chapter: ch, name: name, fact: fact, asks: asks.map { Ask(q: $0.0, a: $0.1) })
    }
    static let all: [Engram] = [
        // ---------------------------------------------------------------- Part One
        E("hm-bridge", "hm", "The missing bridge", "Henry kept old knowledge and the present moment. What he lost was the way from one to the other.", [
            ("After the operation, what could Henry Molaison no longer do?", ["Turn present experience into lasting memory", "Learn any new skill with his hands", "Recall facts from before it", "Follow a conversation"]),
            ("You meet a man who chats easily, knows his home town, and greets you as a stranger every morning. What is damaged?", ["The path from now to later", "The store of old knowledge", "His attention", "His ability to practise"]),
            ("Why does a chat model fit Henry’s description?", ["Its context never reaches its weights", "Its weights are too small", "It overwrites old facts daily", "It cannot use what it was told a minute ago"])]),
        E("skill-separate", "hm", "Hands remember alone", "Skills are stored by a different system from events. Henry improved at mirror drawing with no memory of having practised.", [
            ("What did the mirror-drawing test show?", ["He could learn a skill without remembering the lessons", "He could store events if they were repeated", "He could no longer learn anything", "His eyesight was affected"]),
            ("Someone with dense amnesia practises the piano daily. What do you expect after a month?", ["Better playing, and no memory of practising", "Memories of practice, but no better playing", "Neither", "Both, if the pieces are simple"]),
            ("Which statement is best supported by Henry’s case?", ["Memory is several systems that can fail separately", "Memory is one system with a weak spot", "Skills are stored in the hippocampus", "Old memories go first"])]),
        E("two-keys", "synapse", "Two keys", "The receptor that starts lasting change opens only when the sender fires while the receiver is already active.", [
            ("What has to be true for a synapse’s main learning receptor to open?", ["Sender fires while the receiver is already active", "The sender fires many times, whatever the receiver does", "New protein has already arrived", "The brain is asleep"]),
            ("Cell A fires 10 milliseconds before cell B, again and again. The connection from A to B…", ["gets stronger", "gets weaker", "is tagged but never changes", "stays the same"]),
            ("Reverse the order, so that B fires just before A. The connection from A to B…", ["gets weaker", "gets stronger", "is protected", "cannot be measured"])]),
        E("tag-capture", "synapse", "The tag", "A weak event only marks its synapse. It is kept if something strong happens near it in time.", [
            ("A dull moment happens an hour before a shocking one. Why might you remember the dull one?", ["Its synapses were tagged and caught the proteins", "Dull moments are replayed more", "The shock erased its rivals", "It was spaced"]),
            ("What does a synaptic tag do by itself?", ["Marks a change as a candidate, nothing more", "Makes the change permanent", "Erases weaker neighbours", "Lets the receptor open"]),
            ("In the project, what plays the part of the tag?", ["A fact’s stage, which must be earned over several nights", "The perplexity gate", "The learning rate", "The contrast rows"])]),
        E("two-speeds", "cls", "Two speeds", "A quick learner overwrites itself and a slow one misses today, so mammals have both: hippocampus and cortex.", [
            ("Why would evolution keep two memory systems and not one good one?", ["One learner cannot be both quick and stable", "One is a backup in case of injury", "Skills and facts need different chemistry", "Two systems save energy"]),
            ("Which pair does the theory need?", ["A fast store with separate records, a slow store that overlaps", "A slow store with separate records, a fast one that overlaps", "Two fast stores", "A store for day and a store for night"]),
            ("A robot learns each new task in minutes, and forgets the last one each time. It is missing…", ["a fast store that can teach a slow one", "more hidden units", "a stronger learning rate", "a spam filter"])]),
        E("interleave", "cls", "Mix old with new", "New learning wrecks old learning when it is trained alone. Mixed with the old, both survive.", [
            ("What saved list A in the little network?", ["Mixing its rows with the new ones", "Training list B more slowly", "Giving B its own connections", "Resting between lists"]),
            ("How does replay in the hippocampus help the cortex?", ["It mixes past events in with recent ones", "It moves the file and deletes the original", "It blocks new input", "It strengthens every synapse equally"]),
            ("You fine-tune a model on this week’s facts only. What should worry you most?", ["Last month’s facts", "This week’s facts", "Its spelling", "Its speed"])]),
        E("replay", "night", "The day again", "In sleep and in quiet pauses, hippocampal cells fire again in the order of recent experience, but much faster.", [
            ("What is hippocampal replay?", ["Recent sequences firing again, much faster", "Dreams in real time", "The cortex checking its spelling", "A test of old skills"]),
            ("When does replay happen?", ["In sleep, and also in quiet waking pauses", "Only in REM sleep", "Only in deep sleep", "Only during learning"]),
            ("What can replay do that the world cannot?", ["Repeat a one-time event many times", "Make a weak event important by itself", "Prevent interference completely", "Restore lost spines"])]),
        E("timing-night", "night", "Good timing", "A ripple helps only when it lands in the slow wave’s active phase. In mice, the same spindles out of time did nothing.", [
            ("What matters most about the rhythms of deep sleep?", ["That they line up", "That there are as many as possible", "That they stop during learning", "That they are loud"]),
            ("Mice were given spindles out of step with the slow wave. Their memory…", ["did not improve", "improved as much as with timed ones", "was erased", "moved to the spinal cord"]),
            ("Put the three rhythms in order, outermost first.", ["Slow oscillation, spindle, ripple", "Ripple, spindle, slow oscillation", "Spindle, slow oscillation, ripple", "They take turns"])]),
        E("forget-interference", "forget", "Crowding", "Much of forgetting is interference from similar memories. It is less a matter of time than of neighbours.", [
            ("Underwood’s volunteers forgot most of a list overnight. Why?", ["They had learned many similar lists before", "They had not slept", "The syllables were too hard", "They were tested too early"]),
            ("Which is hardest to keep?", ["The ninth new password this month", "One odd fact from a year ago", "A skill you used yesterday", "The first list you ever learned"]),
            ("A system gives a wrong answer that is right for a similar question. That is…", ["interference", "decay", "a missing tag", "reconsolidation"])]),
        E("spacing", "forget", "Widening gaps", "Reviews work best spread out, and the best gap grows with how long you want to remember.", [
            ("You want to remember something for a year. Your reviews should be…", ["weeks apart", "minutes apart", "an hour apart", "all on the last day"]),
            ("Which plan wins on a test in two months?", ["Three reviews with growing gaps", "Three reviews on the first evening", "One long review tomorrow", "Reading it six times now"]),
            ("Why is spacing thought to be older than brains?", ["Kidney cells in a dish respond to it too", "Slime moulds take turns", "Bacteria review their spacers", "Plants count days"])]),
        E("immune-failures", "brainless", "The same three failures", "The immune system also overwrites old memories, answers with old ones, and can lose track of self.", [
            ("Measles can delete protection against other diseases. Which failure of the model is that like?", ["New learning overwriting old", "An old fact intruding", "Drift of the self", "A fact stored but unreachable"]),
            ("The body answers this year’s flu with an antibody for an old one. In the model, that is…", ["another fact’s answer coming back", "overwriting", "self drift", "a rolled-back night"]),
            ("Which part of the immune system keeps a fixed reference of self?", ["The thymus, which tests T cells against the body", "Memory B cells", "The measles virus", "The spleen"])]),
        E("regulator", "brainless", "Something that regulates", "Every good lifelong learner has more than a store: something controls what gets in, what is protected and what must stay the same.", [
            ("What do lifelong learners in nature share?", ["A regulator", "A cortex", "A life story", "Very large stores"]),
            ("A system remembers everything, protects nothing and checks nothing. What will it lack first?", ["Stability", "Capacity", "Speed", "Surprise"]),
            ("Which of these is a regulator and not a store?", ["A thermostat’s set point", "A bacterium’s spacer array", "A nutcracker’s map of seeds", "A wide slime-mould tube"])]),
        // ---------------------------------------------------------------- Part Two
        E("context-weights", "laptop", "Ribbon and lattice", "A chat model has weights that hold its past and a context that holds the present. Nothing moves from one to the other by itself.", [
            ("You tell a chat model your name and restart it. Where was your name?", ["In the context, which is gone", "In the weights, but unreachable", "In both", "In its perplexity"]),
            ("Which pairing matches the brain picture used in the project?", ["Prompt as hippocampus, weights as cortex", "Prompt as cortex, weights as hippocampus", "Prompt as synapse, weights as spine", "Prompt as sleep, weights as waking"]),
            ("What does “sleep” mean in this project?", ["Training the day into the weights while offline", "Clearing the context", "Lowering the model’s temperature", "Saving the chat to a file"])]),
        E("narrow-band", "sleep", "The narrow band", "Push too hard and the model is destroyed; too softly and nothing is learned. The force of each step matters more than their number.", [
            ("Rates of 5e-4 and 2e-4 destroyed the 3B model and 5e-5 taught it nothing. What worked?", ["1e-4, for about one pass", "1e-2, for a moment", "5e-4 with fewer steps", "None of them"]),
            ("What did note 15 blame for the damage?", ["The force of each step", "The length of training", "Too few facts", "The rollback"]),
            ("A model comes back from training answering “!!!!!!”. First suspect?", ["The step size was too large", "Too many contrast rows", "The facts were too similar", "Its prompt was too long"])]),
        E("repair", "scalpel", "Worse before better", "Sleep can repair interference: test every fact, rewrite the broken ones with protection. It may break others first, then it converges.", [
            ("In the 14-person run, what did the first repair pass do?", ["Fixed some, broke others, and scored slightly lower", "Fixed everything", "Deleted the oldest facts", "Raised perplexity tenfold"]),
            ("Why did later passes hold?", ["Each rewrite was shielded from the others", "The model got bigger", "There were fewer facts", "The learning rate went up"]),
            ("After one bad repair cycle you should…", ["check whether the damage shrinks over several cycles", "stop at once and discard sleep", "double the learning rate", "delete the oldest facts"])]),
        E("ppl-blind", "scalpel", "The calm instrument", "Perplexity stayed flat while recall collapsed. A health check sees only what it measures.", [
            ("Recall fell by half. What did perplexity do?", ["Almost nothing", "Doubled", "Fell by half", "Rose just before, as a warning"]),
            ("Your dashboard shows fluent text and normal perplexity. What do you still not know?", ["Whether it remembers anything", "Whether it can form sentences", "Whether it is running", "Nothing, it is healthy"]),
            ("What is the general lesson?", ["Measure the thing you care about directly", "Perplexity is useless", "Always train longer", "Recall is unreliable"])]),
        E("two-doors", "doors", "Two doors", "A fact can be reachable by finishing a sentence and unreachable by asking a question.", [
            ("After editing twenty facts, raw completion gave 5 and chat gave…", ["0", "5", "15", "20"]),
            ("A fact is in the weights but a chat can’t bring it out. This means…", ["how you ask is part of what is stored", "it was never stored", "the scorer is broken", "it was overwritten"]),
            ("Which of these is most like the two doors?", ["Knowing a tune but not its name", "Forgetting a list after learning ten others", "Improving at a skill overnight", "Confusing two coaches"])]),
        E("clean-test", "doors", "Clear the room first", "The best early number, 0.97, was measured with the answers still in the conversation.", [
            ("What was wrong with the 0.97 score?", ["The facts were still in the context during the test", "The model was too small", "Perplexity was ignored", "The questions were too easy to guess"]),
            ("Before you test whether weights learned something, you must…", ["empty the context", "lower the learning rate", "add contrast rows", "sleep twice"]),
            ("A friend’s agent “remembers everything” within one long chat. What has been shown?", ["That it can read its context", "That it learned", "That its weights changed", "That it is conscious of the past"])]),
        E("per-fact", "doors", "One at a time", "Transfer worked when each fact was judged alone. In batches, one failure held back all the others.", [
            ("Why did early runs show 0 facts transferred and later ones nearly all?", ["Facts were judged in batches, then one by one", "The model grew", "The trace was kept", "The questions were changed to completions"]),
            ("What was the palimpsest’s real legacy?", ["The machinery that judged facts singly", "The faint trace itself", "A bigger memory", "Lower perplexity"]),
            ("One of ten facts fails tonight’s test. A good system…", ["keeps the nine and holds back the one", "throws out all ten", "keeps all ten", "trains the nine again"])]),
        E("graduation", "loop", "Graduation", "A fact graduates when the model answers without the prompt, on several separate nights. Then it leaves the prompt.", [
            ("When may a fact leave the prompt?", ["After passing without the prompt’s help on several nights", "After one good night", "When the prompt is full", "When perplexity falls"]),
            ("Why keep new facts in the prompt at all?", ["So that they are usable before the weights have learned them", "To protect the weights from drift", "To make the training rows", "To lower perplexity"]),
            ("A graduate fails its audit a month later. What should happen?", ["It goes back into the prompt and is trained again", "It is deleted", "Nothing, it graduated", "The model is rolled back a month"])]),
        E("held-out", "loop", "Never the same question", "If you test with the sentence you trained on, you measure reciting. Hold some wordings back.", [
            ("What did the note 133 audit find?", ["Graduation used the same question as training", "Training files were empty", "The gate was too strict", "Facts bled into each other"]),
            ("A pupil answers the practice questions perfectly. To know if they understand, you…", ["ask it in a way they have not seen", "ask the same ones faster", "ask them tomorrow, in the same words", "ask how confident they are"]),
            ("Why does this app change its questions each night?", ["To test the idea and not the wording", "To keep you from getting bored", "To make the test harder over time", "Because the first ones were wrong"])]),
        E("bleed", "bleed", "Bleed", "A fact about one person spreads to others, because giving everyone that answer already satisfies the training.", [
            ("The model says your neighbour also supports your sister’s team. What happened?", ["It learned the answer without its owner", "It forgot your sister", "It read the prompt wrongly", "Its self drifted"]),
            ("Why is bleed the easy solution for training?", ["Nothing in the data says the answer is wrong for others", "Bigger models prefer short answers", "Gradient steps are too small", "The layers are too few"]),
            ("Which check catches bleed?", ["Asking the question about someone else", "Asking the same question twice", "Measuring perplexity", "Asking in new wording"])]),
        E("contrast", "bleed", "Say what it is not", "Contrast rows, which show the same question with a different answer for others, cut bleed from about 90% to 15%.", [
            ("What finally reduced bleed?", ["Rows about other people in the training data", "A bigger model", "More training steps", "Training other layers"]),
            ("Bleed fell most between how many contrast rows per fact?", ["One and three", "Three and four", "Eight and nine", "It never fell"]),
            ("You teach a child “that one is a poodle”. The equivalent of a contrast row is…", ["“and that one isn’t”", "“poodle” ten more times", "a louder voice", "a test tomorrow"])]),
        E("contrast-cost", "bleed", "Too much contrast", "With many contrast rows the model learns to decline. At five per fact, 72% of failures were polite refusals.", [
            ("What was the price of five contrast rows per fact?", ["The model began to say it didn’t know", "Perplexity rose tenfold", "The self drifted", "Bleed came back"]),
            ("A model answers “I don’t have that information” to things it was taught. A likely cause is…", ["too many rows teaching it to decline", "too few rows about others", "too large a step", "a full prompt"]),
            ("Bleed and refusal are best seen as…", ["two ends of one setting", "two unrelated bugs", "signs of a small model", "the same thing"])]),
        // ---------------------------------------------------------------- Part Three
        E("no-self-needed", "self", "Storing needs no one", "Slugs, slime mould and spinal cords keep the past. Long-term memory does not imply a self.", [
            ("What did note 142 conclude about animal memory and self?", ["Long-term memory does not require a self", "Memory proves a self", "Only mammals have memory", "The mirror test settles it"]),
            ("Which living thing shows lasting memory with the least self?", ["A sea slug", "An elephant", "A scrub jay", "A chimpanzee"]),
            ("What, then, might a self be good for?", ["Choosing and keeping steady, not storing", "Making memories possible", "Making stores bigger", "Nothing at all"])]),
        E("criterion", "choose", "Give it a criterion", "Asked “is this important?”, models judge badly at every size. Told what matters, they judge well. A self was not clearly better than plain rules.", [
            ("What helped the models choose which facts to keep?", ["Any explicit statement of what matters", "A larger model alone", "A measure of surprise", "Letting the self rewrite itself nightly"]),
            ("How did the self that updates itself every night compare?", ["It did worst among those with a criterion", "It won clearly", "It matched the oracle", "It was never tested"]),
            ("Why is surprise a poor guide?", ["Trivial facts can be very surprising", "Surprise can’t be computed", "Important facts are always surprising", "Surprise makes models drift"])]),
        E("void", "choose", "A void experiment", "The 24-cell comparison was declared inconclusive, because training had wrecked every model and a rule written beforehand said to stop.", [
            ("Why did the first big comparison name no winner?", ["Every model had been damaged by training", "The scores were tied", "Too few facts were used", "The oracle was wrong"]),
            ("What made it possible to say “inconclusive” honestly?", ["A validity check written before the run", "A second opinion", "A larger sample", "The perplexity gate"]),
            ("You compare five diets in people who all have the flu. The result is like…", ["the voided matrix", "the bleed curve", "the recipe bench", "the palimpsest"])]),
        E("anchors", "keep", "Anchors", "A few questions about itself, retrained nightly to their original answers, cut self drift to about a third.", [
            ("Which single piece did most to hold the model steady?", ["Anchors", "Own-voice rows", "Letting the self choose", "The gate"]),
            ("What is an anchor row?", ["A self question with its original answer", "A fact about another person", "A summary of the day", "A copy of the weights"]),
            ("Anchors in the model are most like…", ["the body samples shown in the thymus", "memory B cells", "sleep spindles", "tubes in slime mould"])]),
        E("fixed-reference", "keep", "A fixed star", "If the reference is refreshed from the current state, drift doubles, because each night is compared only with the last.", [
            ("The anchors were refreshed nightly with the model’s current answers. Self drift…", ["roughly doubled", "halved", "stayed the same", "stopped"]),
            ("Why can a moving reference not see slow change?", ["Each step looks small next to the one before", "It measures perplexity instead", "It has too few questions", "It is updated too rarely"]),
            ("You weigh yourself daily and only ever compare with yesterday. You will miss…", ["a slow gain over a year", "a sudden loss", "a broken scale", "nothing"])]),
        E("more-not-less", "keep", "Steady learns more", "Holding the self steady did not cost learning. Facts advanced 2.6 times further, because fewer nights were lost.", [
            ("What happened to learning when the self was held steady?", ["It went up", "It went down by half", "It stopped", "It did not change"]),
            ("Why?", ["Fewer nights had to be thrown away", "The step size was larger", "There were fewer facts", "The model was bigger"]),
            ("What is the “dark room”?", ["A mind kept safe by refusing all change", "A model without context", "Sleep without spindles", "A test without light"])]),
        E("step-size", "step", "How far a night goes", "At the usual rate one night moved the trained weights 10 to 20% of their length, however few steps it took. At 3e-6 it is about half a percent.", [
            ("At a rate of 1e-4, cutting the number of steps…", ["barely reduced how far the weights moved", "solved the problem", "destroyed the model", "removed bleed"]),
            ("The recipe the self survives uses a rate of about…", ["3e-6", "1e-4", "5e-4", "2e-4"]),
            ("What did note 141 measure that earlier notes had not?", ["How far the weights travel in a night", "How many facts were stored", "How long sleep takes", "How many layers matter"])]),
        E("crowding", "thirty", "Crowding, again", "After thirty nights about 70% of graduates were gone, and most misses gave another fact’s answer of the same kind.", [
            ("After thirty nights, how many graduated facts still answered?", ["About a third", "Almost all", "About half", "None"]),
            ("When the model missed a fact, what did it usually say?", ["The answer to a similar fact", "“I don’t know”", "Nonsense", "The right answer with a wrong name"]),
            ("Which old finding does this repeat?", ["Underwood’s: similar lists crowd each other out", "Ebbinghaus’s: time alone fades memory", "Milner’s: skills are separate", "Tse’s: schemas speed learning"])]),
        E("linear-drift", "thirty", "Every step was allowed", "Self drift grew in a straight line for thirty nights, while every single night passed its gate.", [
            ("How did self drift behave over the thirty nights?", ["It rose steadily, in nearly a straight line", "It rose, then settled", "It jumped once", "It stayed flat"]),
            ("Every night passed the gate, yet the self moved far. Why?", ["The gate judges one night, not the journey", "The gate was switched off", "Perplexity was too high", "The anchors were missing"]),
            ("Which addition speaks directly to this problem?", ["A pull back towards the origin", "More facts per night", "A larger step", "A second model"])]),
    ]
    static let byID = Dictionary(uniqueKeysWithValues: all.map { ($0.id, $0) })
}

/// Bets placed before the real result is shown.
struct Wager { var id: String; var q: String; var options: [String]; var right: Int; var truth: String; var note: String }
enum Bets {
    static let all: [String: Wager] = Dictionary(uniqueKeysWithValues: [
        Wager(id: "w-rate", q: "Four learning rates were tried, from 5e-5 to 5e-4, a tenfold range. How many worked?", options: ["One", "Two", "Three"], right: 0,
              truth: "One. 5e-4 and 2e-4 destroyed it, 5e-5 taught it nothing, and 1e-4 worked.", note: "12–16"),
        Wager(id: "w-cliff", q: "Thirteen people are in, and 12 are remembered. You add the fourteenth. How many are lost at that moment?", options: ["None or one", "Two or three", "Five or more"], right: 2,
              truth: "Five more at once. Recall went from 0.92 to 0.57 with a single new fact.", note: "114"),
        Wager(id: "w-size", q: "Same recipe, three sizes: 3, 8 and 70 billion weights. Which remembers best in chat?", options: ["The largest", "The middle one", "The smallest"], right: 2,
              truth: "The smallest: 47%, 37% and 0%.", note: "46, 82"),
        Wager(id: "w-contrast", q: "Bleed is about 90% with no contrast rows. What does one row per fact bring it to?", options: ["About 70%", "About 40%", "About 15%"], right: 0,
              truth: "About 70%. The large fall comes between one and three rows.", note: "135"),
        Wager(id: "w-judge", q: "Which will rank Mara’s facts best on most model sizes?", options: ["Plain question: how important?", "A short list of rules", "The full self that updates each night"], right: 1,
              truth: "The rules, on three sizes of five. The updating self led at 8B and 32B, and was weakest on the smallest model.", note: "144"),
        Wager(id: "w-homeo", q: "Which single piece cuts self drift the most?", options: ["Anchors", "Own-voice training", "The gate"], right: 0,
              truth: "Anchors, alone: 0.096, against 0.292 with nothing.", note: "139"),
        Wager(id: "w-rate2", q: "How far below the usual learning rate was the recipe that kept the self intact?", options: ["Two to three times", "About ten times", "Thirty times or more"], right: 2,
              truth: "3e-6 against 1e-4: thirty-three times.", note: "141"),
        Wager(id: "w-thirty", q: "About 145 facts graduated during the month. What share still answered on the last day?", options: ["Over 70%", "40% to 70%", "Under 40%"], right: 2,
              truth: "29% in one life and 34% in the other.", note: "144"),
    ].map { ($0.id, $0) })
}

/// The project’s own scored predictions, from its pre-registrations. 1 held, 0.5 partly or inconclusive, 0 failed.
enum Ledger {
    static let entries: [(note: String, id: String, score: Double)] = [
        ("135", "P1", 1), ("135", "P2", 0), ("135", "P4", 0), ("135", "P5", 1), ("135", "P6", 0.5), ("135", "P8", 1), ("135", "P9", 0), ("135", "P10", 1),
        ("135", "P11", 1), ("135", "P12", 0.5), ("135", "P13", 1), ("135", "P14", 0), ("135", "P15", 0), ("135", "P16", 0),
        ("137", "H1", 0), ("137", "H2", 0.5), ("137", "H2p", 0.5), ("137", "H2b", 0), ("137", "H3", 1), ("137", "H4", 0.5), ("137", "H5", 0), ("137", "H6", 1), ("137", "H7", 1), ("137", "H8", 0.5),
        ("138", "A1.1", 0), ("138", "A1.2", 0), ("138", "A1.3", 1),
        ("139", "X1.1", 1), ("139", "X1.2", 1), ("139", "X1.3", 0), ("139", "X2.1", 1), ("139", "X2.2", 0), ("139", "X2.3", 1),
        ("140", "A2.1", 1), ("140", "A2.2", 0), ("140", "A2.3", 1), ("140", "A2.4", 1), ("140", "G2", 0), ("140", "V1", 1), ("140", "P2", 1), ("140", "P2b", 0.5), ("140", "P3", 0.5), ("140", "P4", 0),
        ("140", "P5", 0.5), ("140", "P6", 0), ("140", "P7", 0), ("140", "B1", 1), ("140", "B2", 1), ("140", "B3", 0), ("140", "B4", 0),
        ("141", "H1", 1), ("141", "H2", 0), ("141", "H3", 1), ("141", "H4", 1), ("141", "H5", 0), ("141", "H6", 0), ("141", "V1", 1), ("141", "V2", 1), ("141", "V3", 1), ("141", "V4", 1),
        ("144", "T1", 0), ("144", "T2", 0), ("144", "T3", 1), ("144", "D3′", 1), ("144", "U", 0), ("144", "four directional", 1), ("144", "B1", 0), ("144", "B2", 1), ("144", "H1", 0), ("144", "H2", 0), ("144", "H3", 1), ("144", "H4", 0),
    ]
}
