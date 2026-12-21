"""Disjoint train/val/test phrase corpora and LM leakage filter.

All phrases use only the locked PoC QWERTY vocabulary:
a-z, space, ., ,, ', ?, !, - (plus backspace emitted by typing planner typos).
"""

from __future__ import annotations

import re

from research.sim_v1.keyboard import VOCAB_TOKENS, char_to_token

TRAIN_DONORS: tuple[str, ...] = ("221357", "915322", "216367")
VAL_DONORS: tuple[str, ...] = ("106194",)
TEST_DONORS: tuple[str, ...] = ("173269",)

# 190 unique everyday English training phrases covering all printable VOCAB_TOKENS.
TRAIN_PHRASES: tuple[str, ...] = (
    "the quick brown fox jumps over the lazy dog.",
    "pack my box with five dozen liquor jugs!",
    "sphinx of black quartz, judge my vow.",
    "how vexingly quick daft zebras jump?",
    "bright vixens jump, dozy fowl quack.",
    "wait - did you see the red fox, or not?",
    "she said, 'type fast, stay accurate!'",
    "zero-shot hand tracking works at sixty fps.",
    "good morning, how are you doing today?",
    "please send the report before five o'clock.",
    "we need a quiet room for the morning call.",
    "did you remember to lock the front door?",
    "coffee tastes better on a cold rainy day.",
    "let's meet at the corner cafe after lunch.",
    "i'll check my calendar and get back soon.",
    "that was a surprisingly good idea!",
    "can we move the deadline to next monday?",
    "the train arrives in about ten minutes.",
    "don't forget your keys and your wallet.",
    "she wrote a short note on the whiteboard.",
    "they built a tiny cabin near the lake.",
    "fresh bread smells amazing in the oven.",
    "turn left at the light, then go straight.",
    "why is the wireless signal so weak here?",
    "we should back up the drive every week.",
    "he always keeps his desk neat and tidy.",
    "the weather forecast predicts light snow.",
    "could you pass me that blue notebook?",
    "our team shipped the update last friday.",
    "it's hard to focus with loud traffic.",
    "take a deep breath and start over again.",
    "where did i put my reading glasses?",
    "the movie starts right at half past seven.",
    "bring a warm jacket - it gets chilly fast!",
    "she learned to play guitar by herself.",
    "we walked along the river until sunset.",
    "please close the window if you're cold.",
    "the soup needs just a pinch more salt.",
    "i'm happy to help with the slide deck.",
    "they adopted a friendly golden puppy.",
    "check the battery level before you leave.",
    "that bridge was built over a century ago.",
    "can you hear me clearly on this mic?",
    "the garden looks lovely in early spring.",
    "we're waiting for the final sign-off now.",
    "he fixed the loose hinge in two minutes.",
    "open a new tab and search for the docs.",
    "don't rush the setup - take your time.",
    "the package should arrive by tomorrow.",
    "she enjoys hiking on quiet forest trails.",
    "let's grab dinner after we finish this.",
    "have you tried restarting the router yet?",
    "the library closes early on weekends.",
    "write down your ideas before they fade.",
    "they traveled across europe by train.",
    "this chair gives great lower back support.",
    "i love listening to jazz while i work.",
    "please leave a message after the tone.",
    "the sky turned bright orange at dusk.",
    "we found a great spot near the beach.",
    "you'll get used to the new layout fast.",
    "did they confirm the flight schedule?",
    "keep your hands relaxed over the desk.",
    "the printer is out of black ink again.",
    "she baked lemon cookies for the office.",
    "let's keep the design simple and clean.",
    "i'm reading a great book about history.",
    "he jogs three miles every single morning.",
    "can we review the draft this afternoon?",
    "the store opens at nine sharp tomorrow.",
    "watch your step on the wet pavement!",
    "we planted herbs on the sunny balcony.",
    "that puzzle took us hours to solve.",
    "she's planning a weekend trip up north.",
    "don't leave the milk out on the counter.",
    "the alarm woke everyone up way too early.",
    "he smiled and waved across the street.",
    "could you turn the volume down a bit?",
    "we saved a lot of time with automation.",
    "the kitchen smells like garlic and basil.",
    "i've been meaning to call you all week.",
    "please update your contact information.",
    "the waves crashed softly on the shore.",
    "let's test the prototype on real hardware.",
    "she typed the whole essay in one hour.",
    "are you coming to the picnic on sunday?",
    "the old clock ticks loudly in the hall.",
    "we need to order more shipping boxes.",
    "he took a quick photo of the skyline.",
    "stay hydrated during the summer heat!",
    "the concert tickets sold out in seconds.",
    "i forgot to bring my umbrella today.",
    "they painted the living room light gray.",
    "can you share the link in the chat?",
    "the cat slept peacefully on the sofa.",
    "we'll finalize the budget next tuesday.",
    "she drew a quick map on a napkin.",
    "don't worry, everything will work out.",
    "the battery lasts about twelve hours.",
    "he prefers green tea over black coffee.",
    "we should clean the fridge this evening.",
    "the kids built a tall tower of blocks.",
    "please sign the form at the bottom line.",
    "is there a pharmacy open late nearby?",
    "the trail winds slowly up the steep hill.",
    "i'll pick up groceries on my way home.",
    "they shared stories around the campfire.",
    "she solved the tricky bug in five lines.",
    "we watched the stars from the rooftop.",
    "that cafe serves the best apple pie!",
    "Wait - are we ready to start the demo?",
    "he packed two shirts and a pair of jeans.",
    "the wind shook the leaves off the trees.",
    "could you double-check those numbers?",
    "we met at a workshop three years ago.",
    "the water in the lake feels really cool.",
    "she keeps a spare charger in her bag.",
    "don't press submit until you proofread.",
    "the birds sang loudly at sunrise today.",
    "i'm going to stretch for five minutes.",
    "they moved into a brighter apartment.",
    "let's compare the two options carefully.",
    "the sauce simmered slowly on low heat.",
    "are the conference rooms booked today?",
    "he placed the book back on the shelf.",
    "we took the scenic route along the bay.",
    "she plays piano every evening at eight.",
    "please drop the folder on my desk.",
    "the lamp casts a warm glow in the room.",
    "i've never seen snow this deep before!",
    "they finished painting the fence early.",
    "can we talk for just a quick minute?",
    "the breeze felt wonderful after the hike.",
    "he always brings snacks to the meeting.",
    "we'll need a longer cable for the desk.",
    "she checked the mirror before leaving.",
    "don't skip breakfast on busy mornings.",
    "the dog chased the ball across the yard.",
    "i ordered a salad with extra avocado.",
    "they planned a surprise party for him.",
    "let's organize the files into folders.",
    "the moon shone brightly over the valley.",
    "are you free for a quick call later?",
    "he wiped the dust off the monitor.",
    "we caught the last bus back downtown.",
    "she wears a silver ring on her thumb.",
    "please keep the hallway clear of boxes.",
    "the apples are crisp and sweet this fall.",
    "i'll take the stairs to the third floor.",
    "they laughed loudly at the silly joke.",
    "can you lend me a pen for a second?",
    "the engine hummed quietly on the road.",
    "he sketched a rough draft in pencil.",
    "we bought fresh flowers at the market.",
    "she turned the heater up two degrees.",
    "don't forget to water the porch plants.",
    "the fog rolled in quickly off the ocean.",
    "i'm excited about the upcoming launch!",
    "they reviewed the notes before the quiz.",
    "let's pause here and take a short break.",
    "the pasta cooked just right in ten min.",
    "are those shoes comfortable for walking?",
    "he folded the laundry neatly on the bed.",
    "we drove south along the quiet coast.",
    "she set an alarm for half past six.",
    "please save your work before closing.",
    "the fire crackled warmly in the grate.",
    "i'll send you the address in a text.",
    "they built a sturdy wooden bookshelf.",
    "can we try a slightly different angle?",
    "the snow melted fast in the noon sun.",
    "he sharpened two yellow pencils quickly.",
    "we ate sandwiches under the oak tree.",
    "she noticed a tiny crack in the glass.",
    "don't touch the pan - it's very hot!",
    "the radio played an old classic song.",
    "i'm glad we left home ten minutes early.",
    "they fixed the leaky faucet on sunday.",
    "let's wrap up and head home for dinner.",
    "the harbor lights sparkled on the water.",
    "are you bringing dessert to the party?",
    "he locked his bike outside the bakery.",
    "we explored a small town in the hills.",
    "she added honey to her evening tea.",
    "please check the lock on the back gate.",
    "the quiet street felt calm and peaceful.",
    "i'll finish the last chapter tonight.",
    "they ordered pizza after the long game.",
    "jovial wizards quickly fix big problems.",
    "extra crisp waffles beat soggy toast!",
)

# 50 unique unseen English validation phrases.
VAL_PHRASES: tuple[str, ...] = (
    "autumn leaves drift slowly across the pond.",
    "please verify the invoice total carefully.",
    "she prefers quiet cafes for deep reading.",
    "can you adjust the desk lamp slightly?",
    "we hiked past the waterfall before noon.",
    "don't forget to charge your headphones!",
    "the bakery sells warm croissants at dawn.",
    "he repaired the bicycle chain this morning.",
    "let's brainstorm a few fresh campaign ideas.",
    "they rented kayaks near the rocky cove.",
    "i'm hoping to finish the painting soon.",
    "where can we park close to the museum?",
    "the ginger cat stretched on the warm rug.",
    "we should schedule a brief sync on friday.",
    "she kept the receipt inside her jacket.",
    "it's surprising how fast winter arrives!",
    "he toasted walnuts in a dry skillet.",
    "are the spare batteries in the top drawer?",
    "let's walk through the park after work.",
    "the notebook pages smelled of cedar wood.",
    "we noticed dark clouds above the ridge.",
    "please confirm your seat before boarding.",
    "she practiced scales on her old violin.",
    "i'll brew a fresh pot of herbal tea.",
    "they hung paper lanterns along the patio.",
    "could you zoom in on the bottom chart?",
    "the hallway floor creaked under our boots.",
    "he borrowed a ladder from his neighbor.",
    "we're trying a new recipe for dumplings.",
    "don't spill juice near the keyboard!",
    "the clock tower chimed twelve loud times.",
    "she sorted colorful buttons into glass jars.",
    "can we ship the parcel by express mail?",
    "i've been learning spanish for six months.",
    "they cheered when the runner crossed first.",
    "the orchard smelled of ripe peaches today.",
    "please mute your laptop during the talk.",
    "he carved a small boat out of pine wood.",
    "we stopped to admire the painted mural.",
    "it's warmer inside than i expected today.",
    "she slipped the letter under the front mat.",
    "why didn't the projector turn on yet?",
    "let's measure the shelf before buying wood.",
    "the puppy tugged happily on the blue rope.",
    "i'm checking the timetable for delays.",
    "they mixed paint colors on a wooden tray.",
    "could we grab iced coffee near the plaza?",
    "the lantern flickered in the evening wind.",
    "he stacked ceramic bowls beside the sink.",
    "zero doubt - that shortcut saved an hour!",
)

# 50 unique unseen English locked test phrases.
TEST_PHRASES: tuple[str, ...] = (
    "morning frost covered every blade of grass.",
    "please staple these pages in the corner.",
    "she arranged fresh tulips in a tall vase.",
    "can we postpone the call until tomorrow?",
    "we spotted two deer beside the dirt road.",
    "don't leave wet boots on the wooden floor!",
    "the market opens early every saturday.",
    "he tightened the loose screw on the chair.",
    "let's draft a short summary for the team.",
    "they explored ancient ruins near the coast.",
    "i'm planning to bake sourdough this week.",
    "where did you buy that cozy wool scarf?",
    "the terrier barked eagerly at the mailman.",
    "we should compare prices before ordering.",
    "she tucked a bookmark into the thick novel.",
    "it's amazing how quiet the city feels now!",
    "he chopped onions and peppers for dinner.",
    "are the guest towels folded in the closet?",
    "let's ride bikes down the riverside path.",
    "the wooden dock swayed gently on the tide.",
    "we heard distant thunder over the valley.",
    "please label the cables behind the desk.",
    "she tuned her acoustic guitar by ear.",
    "i'll grab extra napkins from the counter.",
    "they string bright lights across the yard.",
    "could you export the slides as a file?",
    "the leather sofa felt soft and worn in.",
    "he borrowed two thrillers from the shelf.",
    "we're hosting a casual brunch on sunday.",
    "don't rush - accuracy matters way more!",
    "the ferry sounded its horn leaving port.",
    "she glued torn edges on the old postcard.",
    "can we reserve a quiet booth for four?",
    "i've worked on similar sensors for years.",
    "they applauded loudly after the final song.",
    "the meadow bloomed with yellow wildflowers.",
    "please rinse the mug before using it.",
    "he sketched a lighthouse on thick paper.",
    "we paused to watch the sailboats drift by.",
    "it's cooler near the shaded stone courtyard.",
    "she placed the parcel beside the front step.",
    "why won't the zipper close on this bag?",
    "let's check the tire pressure before going.",
    "the kitten chased dust motes in the sun.",
    "i'm updating the notes from our meeting.",
    "they stacked fresh firewood near the shed.",
    "could we take a detour past the overlook?",
    "the candle melted slowly into a warm pool.",
    "he wiped water drops off the glass table.",
    "quiet focus beats frantic haste every day!",
)

_NORM_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z']+")
_ALLOWED_CHARS = set("abcdefghijklmnopqrstuvwxyz .,?'!-")


def normalize_phrase(text: str) -> str:
    """Lowercase and collapse whitespace for leakage checks."""
    return _NORM_RE.sub(" ", text.strip().lower())


def sanitize_to_vocab(text: str) -> str:
    """Normalize an English sentence to the locked PoC QWERTY vocabulary."""
    text = text.replace("’", "'").replace("‘", "'").replace("“", "'").replace("”", "'")
    text = text.replace("—", "-").replace("–", "-")
    text = text.lower()
    cleaned = "".join(ch if ch in _ALLOWED_CHARS else " " for ch in text)
    return _NORM_RE.sub(" ", cleaned).strip()


def validate_no_leakage(
    train_phrases: tuple[str, ...] = TRAIN_PHRASES,
    val_phrases: tuple[str, ...] = VAL_PHRASES,
    test_phrases: tuple[str, ...] = TEST_PHRASES,
    train_donors: tuple[str, ...] = TRAIN_DONORS,
    val_donors: tuple[str, ...] = VAL_DONORS,
    test_donors: tuple[str, ...] = TEST_DONORS,
) -> None:
    """Assert strictly zero donor and zero normalized phrase overlap across splits."""
    donor_sets = {
        "train": set(train_donors),
        "val": set(val_donors),
        "test": set(test_donors),
    }
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = donor_sets[a] & donor_sets[b]
        if overlap:
            raise AssertionError(f"Donor leakage between {a} and {b}: {sorted(overlap)}")

    phrase_sets = {
        "train": {normalize_phrase(p) for p in train_phrases},
        "val": {normalize_phrase(p) for p in val_phrases},
        "test": {normalize_phrase(p) for p in test_phrases},
    }
    if len(phrase_sets["train"]) < 180:
        raise AssertionError(
            f"Expected >=180 unique train phrases, got {len(phrase_sets['train'])}"
        )
    if len(phrase_sets["val"]) != 50:
        raise AssertionError(f"Expected 50 unique val phrases, got {len(phrase_sets['val'])}")
    if len(phrase_sets["test"]) != 50:
        raise AssertionError(f"Expected 50 unique test phrases, got {len(phrase_sets['test'])}")

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = phrase_sets[a] & phrase_sets[b]
        if overlap:
            raise AssertionError(f"Phrase leakage between {a} and {b}: {sorted(overlap)[:5]}")

    # Check all printable VOCAB_TOKENS are covered by train phrases
    covered: set[str] = set()
    for p in train_phrases:
        for ch in p.lower():
            covered.add(char_to_token(ch))
    expected_printable = set(VOCAB_TOKENS) - {"backspace"}
    missing = expected_printable - covered
    if missing:
        raise AssertionError(f"Train phrases missing VOCAB_TOKENS: {sorted(missing)}")


def forbidden_fivegrams(
    val_phrases: tuple[str, ...] = VAL_PHRASES,
    test_phrases: tuple[str, ...] = TEST_PHRASES,
) -> tuple[set[str], set[str]]:
    """Build normalized full-phrase and 5-word n-gram blocklists for LM filtering."""
    phrases = {normalize_phrase(p) for p in (*val_phrases, *test_phrases)}
    fivegrams: set[str] = set()
    for p in phrases:
        words = _WORD_RE.findall(p)
        for i in range(len(words) - 4):
            fivegrams.add(" ".join(words[i : i + 5]))
    return phrases, fivegrams


def is_lm_phrase_allowed(
    phrase: str,
    blocked_phrases: set[str],
    blocked_fivegrams: set[str],
) -> bool:
    """Return False if phrase matches any val/test phrase or contains a blocked 5-gram."""
    norm = normalize_phrase(phrase)
    if not norm or norm in blocked_phrases:
        return False
    words = _WORD_RE.findall(norm)
    return all(" ".join(words[i : i + 5]) not in blocked_fivegrams for i in range(len(words) - 4))
