"""Skill corpus and recite-prompt builder for the stage-1 autoencoder."""

from __future__ import annotations

import json
import random

DEMO_SKILLS = [
    "To brew pour-over coffee: heat water to 96 degrees, rinse the filter, add 30 "
    "grams of medium-fine grounds, bloom with 60 grams of water for 30 seconds, then "
    "pour in slow spirals to 500 grams total over three minutes.",
    "To defeat a knight in chess with a bishop pair: keep the position open, avoid "
    "locking pawns, trade one bishop only for the knight when it removes a key "
    "defender, and aim both bishops at the enemy king's shelter.",
    "To debug a segfault: build with debug symbols, run under a debugger, inspect the "
    "backtrace at the crash, check the offending pointer for null or out-of-bounds "
    "access, then add a guard and a regression test before fixing the root cause.",
    "To fold a paper crane: start with a square, make a bird base, narrow the lower "
    "flaps to form the wings, reverse-fold one point into a head, then gently pull the "
    "wings apart to inflate the body.",
    "To prune a tomato plant: remove the small suckers growing in the joints between "
    "the main stem and branches, cut off leaves below the first fruit cluster, and "
    "never take more than a third of the foliage in one week.",
    "To calm a nervous dog during a storm: create a small enclosed den, play steady "
    "low music to mask thunder, stay relaxed yourself, offer a long-lasting chew, and "
    "reward quiet behavior without fussing over the fear.",
    "To write a haiku: use three lines of five, seven, and five syllables, anchor it "
    "in a concrete seasonal image, avoid abstraction, and let the final line turn or "
    "surprise the reader.",
    "To change a bicycle tire: release the brake, unseat the bead with tire levers, "
    "remove the tube, check the casing for the sharp cause, insert a lightly inflated "
    "tube, seat both beads evenly, then inflate to the pressure printed on the "
    "sidewall.",
    "To sharpen a kitchen knife: soak the whetstone, hold the blade at a fifteen degree "
    "angle, draw it across from heel to tip with light pressure, alternate sides evenly, "
    "finish on the fine grit, then strop to remove the burr.",
    "To start a campfire: clear a ring down to bare soil, build a small tepee of dry "
    "tinder, surround it with kindling, light from the upwind side, add larger sticks as "
    "the flame grows, and never leave it unattended.",
    "To make bread dough rise: dissolve yeast in warm water with a pinch of sugar, mix "
    "into the flour and salt, knead until smooth and elastic, cover in an oiled bowl, "
    "and let it double in a warm draft-free place.",
    "To parallel park: pull alongside the front car, reverse while turning the wheel "
    "fully toward the curb, straighten as your front clears their bumper, then swing the "
    "wheel back and center the car in the space.",
    "To administer CPR: check responsiveness and call for help, place both hands at the "
    "center of the chest, press hard and fast about two inches deep, give thirty "
    "compressions, then two rescue breaths, and repeat.",
    "To tie a bowline knot: form a small loop, pass the working end up through it, around "
    "the standing line, and back down through the loop, then tighten while keeping the "
    "loop the size you need.",
    "To repot a houseplant: water it a day before, ease it out by the base, loosen the "
    "root ball, set it in a pot one size larger with fresh mix, backfill without burying "
    "the crown, and water thoroughly.",
    "To develop black-and-white film: load the reel in total darkness, pour in developer "
    "at twenty degrees, agitate gently every thirty seconds, stop and fix on schedule, "
    "then wash and hang the strip to dry.",
    "To season a cast-iron pan: scrub off any rust, dry it fully over low heat, rub a "
    "thin film of neutral oil over every surface, bake it upside down for an hour, and "
    "let it cool in the oven.",
    "To jump-start a car: connect red to the dead positive, red to the donor positive, "
    "black to the donor negative, and black to bare metal on the dead car, start the "
    "donor, then the dead car, and remove in reverse.",
    "To meditate on the breath: sit upright and relaxed, close the eyes, rest attention "
    "on the sensation of breathing, notice when the mind wanders, and gently return to "
    "the breath without judgment.",
    "To grow basil from seed: sow lightly on moist mix, keep it warm and bright, thin the "
    "seedlings once they have true leaves, pinch the tips to bush out, and harvest from "
    "the top before it flowers.",
    "To iron a dress shirt: work damp on a warm setting, start with the collar and cuffs, "
    "press the yoke over the board's end, do each sleeve flat, then the front panels and "
    "back, hanging it immediately.",
    "To wax cross-country skis: clean the base, pick the wax for the snow temperature, "
    "crayon it on, melt it smooth with an iron, let it cool, then scrape and brush along "
    "the length until it glides.",
    "To brew loose-leaf green tea: heat water to about eighty degrees, rinse the pot, use "
    "one teaspoon of leaf per cup, steep for two minutes, and pour off completely so the "
    "next infusion stays sweet.",
    "To back up a trailer: place a hand at the bottom of the wheel, move it the way you "
    "want the trailer to go, make small corrections early, pull forward to reset if it "
    "jackknifes, and use a spotter.",
]

_FILLER = [
    "The weather has been unpredictable lately.",
    "I was just reading about the history of the printing press.",
    "My neighbor mentioned the market is crowded on weekends.",
    "There is a documentary about deep-sea creatures I keep meaning to watch.",
    "The train was a few minutes late this morning.",
    "Someone left a stack of old magazines in the break room.",
    "The garden could use some rain after this dry spell.",
    "A new bakery opened down the street last week.",
]


def load_skills(path: str = "", max_skills: int = 0) -> list[str]:
    skills = json.loads(open(path).read()) if path else list(DEMO_SKILLS)
    if max_skills:
        skills = skills[:max_skills]
    return skills


def split_skills(texts: list[str], n_val: int, seed: int = 0) -> tuple[list[str], list[str]]:
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    val_idx = set(order[:n_val])
    train = [texts[i] for i in order[n_val:]]
    val = [texts[i] for i in order[:n_val]]
    return train, val


def make_recite_prompt(instruction: str, rng: random.Random, min_s: int, max_s: int) -> str:
    n = rng.randint(min_s, max_s) if max_s > 0 else 0
    filler = " ".join(rng.choice(_FILLER) for _ in range(n))
    return (filler + " " + instruction).strip() if filler else instruction
