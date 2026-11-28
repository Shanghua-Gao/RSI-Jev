"""RSW (deranged-definition stream): train-only added stream of TRAIN rows with their option descriptions deranged among keys; gold follows the meaning.
RSIJEV_RSW unset/"" = off (fit.py never imports this module). Built at fit start from the `pairs` list itself, so a stream row is a row this run trains on (K1 by construction: no %10 holdout, no never_train/drop
rows, no held stems; build fails closed on a %10 case). Eligibility = the per-row rule in eligible() (NAMED keys, written distinct definitions, none restated in the row's instructions or state).
A draw: criteria[key j] := old criteria[key pi(j)], new gold index = pi^-1(old gold index), option presentation order a keyed shuffle. Schedule (stateless, deterministic from seed + rows): per-row cap CAP2 draws
(K=2, one derangement) or CAPK draws (K>=3, new derangement while unused ones remain); within each key set the deranged gold key is kept balanced (K=2: rows trimmed to equal per gold key; K>=3: derangement chosen
to the least-used gold key); rounds shuffled inside, concatenated; spread evenly over the fit steps."""
import collections, dataclasses, hashlib, itertools, json, pathlib, random, re

CAP2, CAPK, MAXDER, MAXCH = 6, 8, 64, 8000
# key sets of six evaluation families are never trained in the stream (casefold)
C_KEYSETS = {("legitimate", "phishing", "spam"), ("change", "docs", "feature", "fix", "remove", "revert", "test"), ("contradiction", "entailment", "neutral"), ("contradiction", "entailment", "notmentioned"), ("contradiction", "entailment"), ("legitimate", "phishing")}
C_KEYSETS |= {('contradictory', 'correct', 'irrelevant', 'partially correct but incomplete'), ('adhd', 'aspergers', 'depression', 'ocd', 'ptsd'), ('high', 'low', 'medium'), ('good fit', 'no fit', 'potential fit'), ('negative', 'neutral', 'positive'), ('closely related', 'nearly the same meaning', 'slightly related', 'somewhat related', 'unrelated'), ('bullying & harassment', 'discrimination & injustice', 'graphic material', 'hate speech', 'non-consensual sexual content', 'profanity', 'self-harm', 'violence, threats & incitement'), ('cardiovascular diseases', 'digestive system diseases', 'general pathological conditions', 'neoplasms', 'nervous system diseases'), ('deception', 'discrimination', 'explicit content', 'harmful information', 'personal private information', 'substance abuse', 'violence'), ('да', 'нет'), ('acceptable', 'bad', 'could be improved', 'excellent')}   # more evaluation families' key sets (casefold), never in the stream
DEFS_FILE = pathlib.Path(__file__).with_name("rsw_defs.json")
OP = re.compile(r"(option|text|label|choice)[_ ]?\w{0,3}|\w{1,2}", re.I)
GOLD_IN_DEFS = {"physzh_gen", "physvar_gen"}
H = lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16)


def fill_defs(pairs):
    """A (case, question) list where a row of an authored family with the family's exact option tuple and no written criteria gets the blind-authored definitions. Only the stream sees it; the main rows keep their empty criteria."""
    D = json.loads(DEFS_FILE.read_text()); D.pop("_cannot_define", None); out, n = [], collections.Counter()
    for c, q in pairs:
        d = D.get(c.source)
        if d and tuple(q.options) == tuple(d) and not any(str((q.criteria or {}).get(x, "")).strip() for x in q.options):
            q = dataclasses.replace(q, criteria={x: d[x] for x in q.options}); n[c.source] += 1
        out.append((c, q))
    return out, dict(n)


def eligible(c, q):
    """(defs, gold index) of a row that may be deranged, or None. Same rule as the eligibility census."""
    if q.mode != "choice" or c.source in GOLD_IN_DEFS: return None
    o = list(q.options); K = len(o)
    if not 2 <= K <= 26: return None
    if tuple(sorted(x.strip().lower() for x in o)) in C_KEYSETS: return None
    crit = q.criteria or {}
    defs = [str(crit.get(x, "") if not isinstance(crit.get(x, ""), dict) else json.dumps(crit[x], ensure_ascii=False)).strip() for x in o]
    if not all(defs) or len({d.lower() for d in defs}) < K: return None
    if any(d.lower().strip(" .") == x.strip().lower() for d, x in zip(defs, o)): return None
    if all(OP.fullmatch(x.strip()) for x in o): return None
    if any(len(x) > 40 or len(x.split()) > 4 for x in o): return None
    I, S = q.instructions.lower(), (c.state or "").lower()
    if any(len(d) >= 8 and (d.lower() in I or d.lower() in S) for d in defs): return None
    if all(x.strip().lower() in d.lower() for d, x in zip(defs, o)): return None
    if sum(1 for d, x in zip(defs, o) if x.strip().lower() in d.lower() and len(d.lower().replace(x.strip().lower(), " ").split()) <= 3) * 2 >= K: return None   # "Choose vendor_a."-style templates: no definition content
    if len(c.state or "") + len(q.instructions) + sum(map(len, defs)) > MAXCH: return None   # stream has no micro-batching: long rows stay on the main path
    g = c.gold[q.key]; m = max(g)
    if m < .999: return None
    return defs, g.index(m)


def _deranges(K, r):
    if K <= 6: return [p for p in itertools.permutations(range(K)) if all(i != x for i, x in enumerate(p))]
    seen = set()
    while len(seen) < MAXDER:
        p = list(range(K)); r.shuffle(p)
        if all(i != x for i, x in enumerate(p)): seen.add(tuple(p))
    return sorted(seen)


def apply_derange(c, q, pi, seed, draw):
    """(state, new Question, gold index, presented order) for one draw."""
    o = list(q.options); K = len(o); g = c.gold[q.key]; gi = g.index(max(g))
    crit = {o[j]: q.criteria[o[pi[j]]] for j in range(K)}
    new_g = [j for j in range(K) if pi[j] == gi][0]
    order = list(range(K)); random.Random(f"rswo:{seed}:{draw}").shuffle(order)
    return c.state, dataclasses.replace(q, criteria=crit), new_g, order


def schedule(pairs, seed, cap2=CAP2, capk=CAPK):
    """[(pair idx, pi tuple)] in draw order + info dict."""
    el, by = [], collections.defaultdict(list)
    for i, (c, q) in enumerate(pairs):
        e = eligible(c, q)
        if e is None: continue
        if H(c.case_id) % 10 == 0: raise ValueError(f"RSW: %10 holdout case among the eligible stream rows: {c.case_id}")
        el.append(i); by[tuple(sorted(q.options))].append(i)
    keep, dropped = [], 0
    for ks, idx in sorted(by.items()):
        idx = sorted(idx, key=lambda i: H(f"rswk:{seed}:{pairs[i][0].case_id}:{pairs[i][1].key}:{i}"))
        if len(ks) == 2:
            per = collections.defaultdict(list)
            for i in idx:
                c, q = pairs[i]; g = c.gold[q.key]; per[q.options[g.index(max(g))]].append(i)
            n = min(len(per.get(x, [])) for x in ks) if len(per) == 2 else 0
            kept = [i for x in ks for i in per.get(x, [])[:n]]; dropped += len(idx) - len(kept); keep += kept
        else: keep += idx
    draws, used, gcount, gfix = [], collections.defaultdict(set), collections.Counter(), 0
    r0 = random.Random(f"rsws:{seed}"); cap_row = {}
    for rd in range(max(cap2, capk)):
        rows = [i for i in keep if rd < (cap2 if len(pairs[i][1].options) == 2 else capk)]
        rows = sorted(rows, key=lambda i: H(f"rswr:{seed}:{rd}:{i}"))
        batch = []
        for i in rows:
            c, q = pairs[i]; K = len(q.options); g = c.gold[q.key]; gi = g.index(max(g)); ks = tuple(sorted(q.options))
            rr = random.Random(f"rswd:{seed}:{c.case_id}:{q.key}:{i}")
            ders = _deranges(K, rr); unused = [p for p in ders if p not in used[i]] or ders
            if K == 2: p = (1, 0)
            elif H(f"rswg:{seed}:{c.case_id}:{q.key}:{i}:{rd}") % 3 == 0:          # gold-fixed per row and round, so they are spread over the fit. Gold-fixed partial swap (gold key keeps its own definition; the other definitions deranged), so 'avoid the name-matching key' is not CE-optimal
                others = [x for x in range(K) if x != gi]; rr2 = random.Random(f"rswf:{seed}:{c.case_id}:{q.key}:{i}:{rd}")
                while True:
                    perm = others[:]; rr2.shuffle(perm)
                    if all(a != b for a, b in zip(others, perm)): break
                d_ = dict(zip(others, perm)); p = tuple(d_.get(x, x) for x in range(K)); gfix += 1
            else:
                def newgold(p): return [j for j in range(K) if p[j] == gi][0]
                unused.sort(key=lambda p: (gcount[(ks, q.options[newgold(p)])], random.Random(f"rswp:{seed}:{i}:{rd}:{p}").random()))
                p = unused[0]
            used[i].add(p); ng = [j for j in range(K) if p[j] == gi][0]; gcount[(ks, q.options[ng])] += 1
            batch.append((i, p))
        draws += batch
    src, Kc = collections.Counter(), collections.Counter()
    for i, p in draws: src[pairs[i][0].source] += 1; Kc[len(pairs[i][1].options)] += 1
    info = {"eligible": len(el), "kept_after_polarity_trim": len(keep), "trimmed": dropped, "draws": len(draws), "rows_per_draw_stem": src.most_common(), "draws_by_K": sorted(Kc.items()),
            "gold_key_balance": sorted(((str(k[0]), k[1], v) for k, v in gcount.items()), key=lambda x: (x[0], x[1])), "caps": [cap2, capk], "gold_fixed_draws": gfix}
    return draws, info


def step_slice(draws, steps):
    """step -> (lo, hi) of draws; every draw is used once over the fit, spread evenly."""
    T = len(draws)
    return [(s * T // steps, (s + 1) * T // steps) for s in range(steps)]
