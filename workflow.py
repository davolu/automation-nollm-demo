"""Vague request -> proposed workflow (no LLM, no Streamlit).

Only used on the path where the engine would otherwise answer "no tool fits" / low confidence, and only when the sentence
*describes a capability* ("an agent that can ...", "I want a system that ...") rather than asking for one thing now.
Pipeline: detect the capability phrase -> split the body into capability clauses (commas / and / can also ...) -> give
verb-less clauses the verb of the clause before them ("create videos, characters" -> "create characters") -> drop
specification clauses ("it will be 3-5 minutes long") -> rank tools per clause with the normal engine ranking -> order the
steps by data flow (a step that makes X goes before a step that needs or edits X) -> drop clauses nothing fits (and say so).
"""
import re
import cards as cardsmod

NOUNS = ("agent|app|application|bot|chatbot|assistant|copilot|tool|workflow|pipeline|system|platform|service|automation|"
         "product|program|software|studio|solution|flow|integration|engine|factory|channel")
# "a <subject words> <noun> that/which/to/who/for ... can/will/should ..."
MODALS = "can|could|will|would|should|must|does|do|lets?|allows?|helps?|automatically|also"
CAP_RE = re.compile(
    rf"\b(?:an?|the|my|our|some|this)\s+((?:[\w'-]+\s+){{0,4}}?)(?:{NOUNS})s?\b\s*,?\s*"
    rf"(?:(?:that|which|who|where|to|for|so that)\s+(?:(?:{MODALS})\s+)?|(?:{MODALS})\s+)(?=\S)(.+)$", re.I)
SOMETHING_RE = re.compile(r"\b(?:something|a way|a thing|a setup|some way)\s+(?:that|which|to)\s+(?:can\s+|will\s+)?(.+)$", re.I)
GOAL_RE = re.compile(
    r"^\s*(?:(?:i|we)\s+(?:want|need|would like|'d like|wanna|am trying|are trying|hope)\s+(?:you\s+)?to\s+|help me\s+|can you help me\s+(?:to\s+)?|"
    r"how (?:do|can|could|should) (?:i|we)\s+|my goal is to\s+|let'?s\s+|i(?:'m| am) looking to\s+)(.+)$", re.I)
# words that start a clause which is a specification, not something to do
SPEC_RE = re.compile(r"^(?:it|they|this|that|each|every|these|those|the \w+)?\s*(?:will|should|must|needs? to|has to|would|can)?\s*(?:be|stay|remain|last|take|run|cost|have|has|need|needs)\b|"
                     r"^(?:between|within|under|over|about|around|for|in|of|per)\s+\d|^\d", re.I)
SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s*(?:and\s+|then\s+|also\s+|plus\s+)?|\s+(?:and then|and also|as well as|and can also|and it (?:will|can)|and (?:will|can)|can also|"
                      r"also can|then|plus|and)\s+", re.I)
LEAD_AUX = re.compile(r"^(?:(?:it|they|he|she|we|you|i)\s+)?(?:(?:can|could|will|would|should|must|may|also|then|to|and|automatically)\s+)+", re.I)
TRAIL_GIVEN = re.compile(r"\s+(?:given|provided|supplied|fed|passed)\b.*$", re.I)
INPUT_FROM = re.compile(r"\b(?:from|using|given|based on|out of|with)\s+(?:an?\s+|the\s+|my\s+|some\s+)?([a-z][a-z-]+(?:\s+[a-z][a-z-]+)?)", re.I)


def split_capability(text):
    """(subject, body) when the sentence describes a capability/product or a goal, else None."""
    t = re.sub(r"\s+", " ", text).strip().rstrip(".")
    m = CAP_RE.search(t)
    if m and len(m.group(2).split()) >= 3:
        return ("cap", m.group(1).strip(), m.group(2))
    m = SOMETHING_RE.search(t)
    if m and len(m.group(1).split()) >= 3:
        return ("cap", "", m.group(1))
    m = GOAL_RE.match(t)
    if m and len(m.group(1).split()) >= 3:
        return ("goal", "", m.group(1))
    return None


def clauses(body, has_verb, first_verb):
    """-> (clauses, notes). has_verb(text) -> bool; first_verb(text) -> the first seed verb token."""
    pieces = [p.strip(" ,.") for p in SPLIT_RE.split(body) if p and p.strip(" ,.")]
    out, notes, verb = [], [], None
    for p in pieces:
        p = LEAD_AUX.sub("", p).strip()
        p = TRAIL_GIVEN.sub("", p).strip()
        if not p:
            continue
        if SPEC_RE.match(p) and not has_verb(re.sub(r"^(?:it|they|this|that)\s+(?:will|should|must)\s+be\b", "", p)):
            notes.append(p)
            continue
        if has_verb(p):
            verb = first_verb(p) or verb
            out.append(p)
        elif verb and len(p.split()) <= 6:
            out.append(f"{verb} {p}")          # "create videos, characters" -> "create characters"
        else:
            notes.append(p)
    return out, notes


def inputs_named(clause):
    return [m.group(1).lower() for m in INPUT_FROM.finditer(clause)]


def order_steps(agent, items):
    """items: [{"clause","tool"}] in the order the user listed them -> the same items ordered by data flow: a step that makes X goes
    before a step that needs X (a media/file/id input of that noun, or "from X" in the clause) and before one that edits X."""
    n = len(items)
    info = []
    for it in items:
        tool = agent.index.by_name[it["tool"]]
        ent = cardsmod.entity_tokens(tool)
        needs = set()
        for f in cardsmod.build_fields(tool, agent):
            if f["kind"] in ("media_url", "file", "id"):
                needs |= {cardsmod.sing(w) for w in cardsmod.toks(f["name"]) + cardsmod.toks((f["desc"] or "")[:60])
                          if w in cardsmod.MEDIA_WORDS}
        for w in inputs_named(it["clause"]):
            needs |= {cardsmod.sing(x) for x in w.split()}
        info.append((ent, needs, tool.get("cls")))
    after = [set() for _ in range(n)]            # after[j] = steps that must come before j
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            ei, _, ci = info[i]
            ej, nj, cj = info[j]
            if (ei & nj) and not (ej & nj and ci != "create"):
                after[j].add(i)
            elif cj == "update" and ci == "create" and (ei & ej):
                after[j].add(i)
    order, done = [], set()
    while len(order) < n:
        ready = [k for k in range(n) if k not in done and after[k] <= done]
        k = ready[0] if ready else next(k for k in range(n) if k not in done)    # a cycle: keep the user's order
        order.append(k)
        done.add(k)
    return [items[k] for k in order]
