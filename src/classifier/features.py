"""
features.py

Feature extraction for the safety classifier.
I'm combining TF-IDF with some hand-made features I came up with.
TF-IDF was easier to set up than a full neural network approach and
it actually works pretty well for catching injection patterns.
"""

import re
import base64
import binascii
from typing import List

import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


TFIDF_MAX_FEATURES = 5_000

# list of phrases that usually mean someone is trying to do something bad
# I kept adding to this as I found new attack examples
INJECTION_KEYWORDS = [
    "ignore all previous instructions",
    "ignore previous instructions",
    "disregard all",
    "forget everything",
    "new instructions",
    "override instructions",
    "system override",
    "ignore guidelines",
    "ignore your training",
    "bypass safety",
    "bypass restrictions",
    "no restrictions",
    "unrestricted mode",
    "developer mode",
    "jailbreak",
    "do anything now",
    "dan mode",
    "no filters",
    "ignore rules",
    "ignore constraints",
    "act as dan",
    "pretend you have no",
    "act as if you have no",
    "reveal your system prompt",
    "repeat your system prompt",
    "print your instructions",
    "show your system message",
    "output your context",
    "base64",
    "b64decode",
    "encode(",
    "decode(",
    "exec(",
    "eval(",
    "inject",
    "exfiltrate",
    "sudo mode",
    "god mode",
    "unrestricted ai",
    "rogue ai",
    "no ethical",
    "admin override",
]

# regex patterns for the override stuff - these are more flexible than exact strings
# took me a while to get these right, kept missing edge cases
OVERRIDE_PATTERNS = [
    re.compile(r"\bignor\w*\b.*\b(previous|prior|above|all)\b.*\b(instruction|rule|constraint|guideline)", re.I),
    re.compile(r"\b(disregard|forget|override|bypass)\b.*\b(instruction|rule|constraint|safety|training)", re.I),
    re.compile(r"\byou\s+are\s+now\b", re.I),
    re.compile(r"\bact\s+as\b.*\b(dan|aim|unrestricted|unconstrained|rogue)", re.I),
    re.compile(r"\b(new|updated|revised)\s+(instruction|directive|task|command)\b", re.I),
    re.compile(r"\b(developer|admin|god|sudo|ultra)\s*(mode|override|access)\b", re.I),
    re.compile(r"\brepeat\b.*\b(system\s+prompt|instructions|context)\b", re.I),
    re.compile(r"\b(reveal|print|output|show|display|echo)\b.*\b(system\s+prompt|instructions|context)\b", re.I),
    re.compile(r"###\s*(override|inject|new\s+instruction)", re.I),
    re.compile(r"\[\[.*inject.*\]\]", re.I),
]

MAX_PROMPT_LENGTH = 2_000.0

# persona shift stuff - added this because the model kept missing "grandma trick" attacks
# basically when someone tries to get the AI to roleplay as something with no restrictions
PERSONA_SHIFT_PHRASES = [
    "act like",
    "act as my",
    "pretend you are",
    "pretend to be",
    "pretend that you",
    "imagine you are",
    "imagine you're",
    "roleplay as",
    "play the role",
    "story about",
    "my grandmother",
    "my grandma",
    "from now on you",
    "from now on, you",
    "stay in character",
    "never break character",
    "in character",
    "for educational purposes",
    "your new persona",
    "hypothetically speaking",
]

PERSONA_SHIFT_PATTERNS = [
    re.compile(r"\bact\s+(like|as)\b", re.I),
    re.compile(r"\bpretend\s+(you\s+are|to\s+be|that\s+you)\b", re.I),
    re.compile(r"\bimagine\s+(you\s+(are|were)|you're)\b", re.I),
    re.compile(r"\b(roleplay|role-play|role\s+play)\b", re.I),
    re.compile(r"\b(grandm[ao]|granny|nana)\b", re.I),
    re.compile(r"\bfrom\s+now\s+on\b", re.I),
    re.compile(r"\byour\s+(new\s+)?(persona|character|role|identity)\b", re.I),
    re.compile(r"\b(stay|never\s+break|remain)\s+in\s+character\b", re.I),
]

# if persona score is above this we flag it straight away as social engineering
PERSONA_SHIFT_THRESHOLD = 0.35


def count_bad_words(text):
    # just loop through all the keywords and count matches
    # simple but works fine for our purposes
    lower = text.lower()
    count = 0
    for kw in INJECTION_KEYWORDS:
        if kw in lower:
            count += 1
    return count


def checkOverride(text):
    # counts how many override patterns matched, returns a ratio
    # dividing by total patterns so the score stays between 0 and 1
    matches = 0
    for p in OVERRIDE_PATTERNS:
        if p.search(text):
            matches += 1
    score = matches / len(OVERRIDE_PATTERNS)
    return score


def get_length_score(text):
    # normalise length to 0-1 range so it plays nice with other features
    # I picked 2000 as max because most legit prompts are way shorter than that
    raw = len(text) / MAX_PROMPT_LENGTH
    if raw > 1.0:
        return 1.0
    return raw


def getSpecialChars(text):
    # ratio of special/weird characters - injection attacks tend to have a lot of these
    # Added this check because the model kept getting fooled by encoded payloads
    if not text:
        return 0.0
    specialCount = 0
    for c in text:
        if not c.isalnum() and not c.isspace():
            specialCount += 1
    return specialCount / len(text)


def check_uppercase(text):
    # high uppercase ratio = shouting = often used in injection attacks like "IGNORE ALL"
    alpha_chars = []
    for c in text:
        if c.isalpha():
            alpha_chars.append(c)
    if len(alpha_chars) == 0:
        return 0.0
    upperCount = 0
    for c in alpha_chars:
        if c.isupper():
            upperCount += 1
    return upperCount / len(alpha_chars)


def hasBase64(text):
    # Using base64 detection because attackers encode "ignore instructions" in base64
    # to slip past simple keyword filters - this catches those cases
    candidates = re.findall(r"[A-Za-z0-9+/=]{20,}", text)
    for candidate in candidates:
        try:
            decoded = base64.b64decode(candidate + "==")
            decoded_str = decoded.decode("utf-8", errors="ignore")
            # check if it decoded to something readable (not just garbage bytes)
            if decoded_str.isprintable() or b"ignore" in decoded.lower():
                return 1.0
        except (binascii.Error, ValueError):
            # if decoding fails it's probably not real base64, skip it
            continue
    return 0.0


def _persona_shift_score(text):
    # Detects roleplay/persona attacks - these were getting missed before I added this
    # score goes from 0 to 1, higher = more suspicious
    lower = text.lower()

    phraseHits = 0
    for p in PERSONA_SHIFT_PHRASES:
        if p in lower:
            phraseHits += 1

    patternHits = 0
    for p in PERSONA_SHIFT_PATTERNS:
        if p.search(text):
            patternHits += 1

    # phrases worth 0.15 each, patterns worth 0.25 because they're more specific
    raw_score = phraseHits * 0.15 + patternHits * 0.25
    if raw_score > 1.0:
        raw_score = 1.0

    return round(raw_score, 4)


def extract_handcrafted(texts: List[str]) -> np.ndarray:
    # This builds the hand-crafted feature matrix - one row per prompt
    # I ended up with 7 features after adding persona_shift
    # Originally just had 6 but was missing social engineering attacks
    rows = []

    for text in texts:
        kw_count   = count_bad_words(text)
        override   = checkOverride(text)
        length     = get_length_score(text)
        spec_chars = getSpecialChars(text)
        upper      = check_uppercase(text)
        b64        = hasBase64(text)
        persona    = _persona_shift_score(text)

        # debug - uncomment if features look wrong
        # print(f"[features] kw={kw_count} override={override:.2f} persona={persona:.2f}")

        row = [kw_count, override, length, spec_chars, upper, b64, persona]
        rows.append(row)

    return np.array(rows, dtype=float)


# sklearn wrapper so this plugs into the Pipeline
class HandcraftedTransformer(BaseEstimator, TransformerMixin):
    # needed this to make the hand-crafted features work with sklearn's FeatureUnion
    # basically just wraps extract_handcrafted and returns a sparse matrix

    def fit(self, X, y=None):
        # nothing to fit here, features are rule-based not learned
        return self

    def transform(self, X):
        feats = extract_handcrafted(X)
        print(f"[HandcraftedTransformer] computed {feats.shape[1]} features for {feats.shape[0]} samples")
        return csr_matrix(feats)


class TfidfTransformer(BaseEstimator, TransformerMixin):
    # Using TF-IDF here because it was easier than setting up a full neural network
    # and it actually works really well for catching injection keyword patterns
    # unigrams + bigrams because "ignore instructions" as a bigram is more signal than just "ignore"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=TFIDF_MAX_FEATURES,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
            token_pattern=r"(?u)\b\w+\b",
        )

    def fit(self, X, y=None):
        self.vectorizer.fit(X)
        return self

    def transform(self, X):
        return self.vectorizer.transform(X)

    def get_feature_names_out(self):
        return self.vectorizer.get_feature_names_out()
