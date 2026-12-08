"""Relation-level comparison of COGS / SLOG logical forms (a supplementary metric).

The official benchmark metric is unchanged: exact string match after
``aeh.slog.normalize_lf``.  This module answers a different question: when a
predicted logical form is not an exact match, how many of the gold
predicate-argument atoms does it still contain, if variable names may be changed
by ONE globally consistent, one-to-one renaming for the whole example?

    from aeh.lf_relational_metrics import compare_lfs
    c = compare_lfs(gold, prediction)
    c.precision, c.recall, c.f1, c.structurally_equivalent, c.alignment_proven_optimal

Grammar (the "cogs_LF" format; every gold form of the archived COGS / SLOG
evaluation sets follows it; see docs/analysis/lf_relational_metrics/methodology.md)

    lf     := { "*" atom ";" } atom { "AND" atom }
    atom   := pred "(" arg { "," arg } ")"
    pred   := NAME { "." NAME }              e.g. cat | see . agent | cat . nmod . on
    arg    := "x" "_" DIGITS                 variable x _ N (N = source-token position)
            | CAPITALIZED_NAME | "?"         constant: proper name, or the wh-gap marker
    "*"    marks a definite noun (the); definite atoms form the ";"-separated prefix

Representation.  A parsed form is a multiset of atoms.  An atom is
(definite flag, predicate segments, argument tuple); a variable argument is the
int N of ``x _ N``, a constant argument is its string.  Atom order and the
spelling of separators carry no meaning; argument order, predicate identity,
the definite flag, constants, and which argument slots share a variable do.

Scoring.  For gold atoms G and predicted atoms P, an admissible alignment is an
injective partial map phi from gold variables to predicted variables (two gold
variables never map to the same predicted variable; unmapped gold variables
match nothing).  A gold atom is matched under phi when P contains the atom
obtained by applying phi to it (constants unchanged), each predicted atom being
used at most once.  ``align`` finds the phi with the most matched atoms exactly
(maximum-weight clique of the association graph of compatible atom pairs, by
branch-and-bound) and says whether optimality was proven; if a node budget
stops the search, the best count found is a lower bound and an upper bound is
reported with it.

Malformed predictions.  Text between separators that does not parse as an atom
is kept as a malformed segment.  Each one counts as a predicted unit that
matches nothing (it lowers precision); well-formed atoms of the same prediction
are still scored.  A prediction with any malformed segment is never
structurally equivalent.

Empty and unscorable cases.  Empty gold and empty prediction: precision =
recall = F1 = 1.  Exactly one side empty: all three are 0.  An example is
UNSCORABLE (reported, counted, excluded from relational scores, never scored
as zero) when the gold form is malformed or either side uses a construct this
module does not model: a lambda abstraction or a bare one-word primitive form.
"""

from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

__all__ = [
    "ROLE_LABELS", "PREPOSITIONS", "DEFAULT_NODE_BUDGET",
    "Atom", "MalformedSegment", "ParsedLF", "Alignment", "LFComparison",
    "tokenize", "parse_lf", "align", "score_mapping", "compare_lfs", "aggregate", "prf",
]

ROLE_LABELS = frozenset({"agent", "theme", "recipient", "ccomp", "xcomp"})
PREPOSITIONS = frozenset({"in", "on", "beside"})
DEFAULT_NODE_BUDGET = 200_000
ATOM_CLASSES = ("noun", "verb_role", "pp_modifier", "rc_modifier", "off_inventory")

Arg = Union[int, str]          # int: variable index N of "x _ N"; str: constant


# --------------------------------------------------------------------------- #
# 1. Representation                                                            #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Atom:
    definite: bool
    predicate: Tuple[str, ...]
    args: Tuple[Arg, ...]

    @property
    def key(self) -> tuple:
        """What two atoms must share before their arguments are compared."""
        return (self.definite, self.predicate, len(self.args))

    def variables(self) -> List[int]:
        return [a for a in self.args if isinstance(a, int)]

    @property
    def atom_class(self) -> str:
        """Position in the observed gold inventory (diagnostic only; scoring
        compares any well-formed atoms, in-inventory or not)."""
        p, a = self.predicate, self.args
        if len(p) == 1 and len(a) == 1 and isinstance(a[0], int):
            return "noun"
        if len(a) == 2 and isinstance(a[0], int):
            if len(p) == 2 and p[1] in ROLE_LABELS:
                return "verb_role"
            if len(p) == 3 and p[1] == "nmod" and p[2] in PREPOSITIONS and isinstance(a[1], int):
                return "pp_modifier"
            if len(p) == 2 and p[1] == "nmod" and isinstance(a[1], int):
                return "rc_modifier"
        return "off_inventory"

    def render(self, rename: Optional[Dict[int, int]] = None) -> str:
        def arg(x: Arg) -> str:
            if isinstance(x, int):
                return f"x _ {rename.get(x, x) if rename else x}"
            return x
        head = " . ".join(self.predicate)
        return ("* " if self.definite else "") + f"{head} ( " + " , ".join(arg(x) for x in self.args) + " )"


@dataclass(frozen=True)
class MalformedSegment:
    text: str
    reason: str


@dataclass
class ParsedLF:
    text: str
    status: str                                  # ok | malformed | empty | unsupported
    atoms: List[Atom] = field(default_factory=list)
    malformed: List[MalformedSegment] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    unsupported_reason: Optional[str] = None

    @property
    def n_units(self) -> int:
        """Denominator size: well-formed atoms plus malformed segments."""
        return len(self.atoms) + len(self.malformed)

    @property
    def well_formed(self) -> bool:
        return self.status == "ok"

    def variables(self) -> set:
        return {v for a in self.atoms for v in a.variables()}


# --------------------------------------------------------------------------- #
# 2. Parsing                                                                   #
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[A-Za-z]+|\d+|[()*,.;?_]|\S")
_NAME_RE = re.compile(r"[A-Za-z]+")
_PUNCT = set("()*,.;?_")
_RESERVED = {"AND", "LAMBDA"}


def tokenize(text: str) -> List[str]:
    """Lexical tokens; works for the spaced benchmark format and compact text
    such as ``cat(x _ 1)``.  Characters outside the grammar become one-character
    tokens and make their segment malformed."""
    return _TOKEN_RE.findall(text)


def _is_name(t: str) -> bool:
    return bool(_NAME_RE.fullmatch(t)) and t not in _RESERVED


def _parse_atom(toks: Sequence[str]) -> Tuple[Optional[Atom], Optional[str]]:
    if not toks:
        return None, "empty_segment"
    if any(not (_NAME_RE.fullmatch(t) or t.isdigit() or t in _PUNCT) for t in toks):
        return None, "unknown_character"
    i, n = 0, len(toks)
    definite = toks[0] == "*"
    if definite:
        i = 1
    if i >= n or not _is_name(toks[i]):
        return None, "missing_predicate"
    pred = [toks[i]]
    i += 1
    while i < n and toks[i] == ".":
        if i + 1 < n and _is_name(toks[i + 1]):
            pred.append(toks[i + 1])
            i += 2
        else:
            return None, "malformed_predicate"
    if i >= n:
        return None, "truncated_atom"
    if toks[i] != "(":
        return None, "missing_open_paren"
    i += 1
    args: List[Arg] = []
    while True:
        if i >= n:
            return None, "truncated_atom"
        t = toks[i]
        if t == "x":
            if i + 2 < n and toks[i + 1] == "_" and toks[i + 2].isdigit():
                digits = toks[i + 2]
                if digits != str(int(digits)):
                    return None, "invalid_variable"
                args.append(int(digits))
                i += 3
            elif i + 1 >= n or (toks[i + 1] == "_" and i + 2 >= n):
                return None, "truncated_atom"
            else:
                return None, "invalid_variable"
        elif t == "?":
            args.append("?")
            i += 1
        elif _is_name(t) and t[0].isupper():
            args.append(t)
            i += 1
        elif t == ")" and not args:
            return None, "empty_argument_list"
        else:
            return None, "invalid_argument"
        if i >= n:
            return None, "truncated_atom"
        if toks[i] == ",":
            i += 1
            continue
        if toks[i] == ")":
            i += 1
            break
        return None, "missing_comma_or_close_paren"
    if i != n:
        return None, "trailing_tokens"
    return Atom(definite, tuple(pred), tuple(args)), None


def parse_lf(text: str) -> ParsedLF:
    """Parse one logical form.  Never raises on model output."""
    norm = " ".join(text.split())
    if not norm:
        return ParsedLF(text, "empty")
    toks = tokenize(norm)
    if "LAMBDA" in toks:
        return ParsedLF(text, "unsupported", unsupported_reason="lambda_abstraction")
    if "(" not in toks and len(toks) == 1 and _is_name(toks[0]):
        return ParsedLF(text, "unsupported", unsupported_reason="bare_primitive")

    segments: List[Tuple[List[str], Optional[str]]] = []
    cur: List[str] = []
    for t in toks:
        if t in ("AND", ";"):
            segments.append((cur, t))
            cur = []
        else:
            cur.append(t)
    segments.append((cur, None))

    out = ParsedLF(text, "ok")
    seen_and = False
    for seg, sep in segments:
        atom, reason = _parse_atom(seg)
        if atom is None:
            out.malformed.append(MalformedSegment(" ".join(seg), reason))
        else:
            out.atoms.append(atom)
            if atom.definite and sep != ";":
                out.warnings.append("definite_atom_not_in_prefix")
            if not atom.definite and sep == ";":
                out.warnings.append("indefinite_atom_in_prefix")
        if sep == ";" and seen_and:
            out.warnings.append("prefix_separator_after_conjunction")
        if sep == "AND":
            seen_and = True
    if out.malformed:
        out.status = "malformed"
    return out


# --------------------------------------------------------------------------- #
# 3. Global variable alignment                                                 #
# --------------------------------------------------------------------------- #
#
# Method.  A "candidate" is a pair (distinct gold atom g, distinct predicted atom
# t) with the same key whose argument patterns are compatible; it stands for
# "g is matched to t" and fixes the image of every variable of g.  Its weight is
# min(copies of g, copies of t).  Two candidates CONFLICT when together they
# would send one gold variable to two predicted variables or two gold variables
# to one predicted variable.  Both conditions concern pairs of candidates only,
# so a set of candidates comes from one admissible alignment exactly when no two
# of its members conflict.  The optimum is therefore the maximum-weight set of
# mutually non-conflicting candidates (a maximum-weight clique of the
# "association graph").
#
# The candidates are split into connected components of the conflict relation;
# components do not interact, so their optima add up, and a candidate with no
# conflict at all is always taken.  Each remaining component is solved by
# branch-and-bound with a greedy-colouring upper bound.

@dataclass
class Alignment:
    matched: int                    # matched atoms under the best mapping found
    upper_bound: int                # no admissible mapping matches more
    proven_optimal: bool            # matched == optimum
    mapping: Dict[int, int]         # gold variable -> predicted variable, variables of matched atoms only
    matched_gold: List[int]         # indices into the gold atom list
    matched_pred: List[int]         # indices into the predicted atom list (same order)
    nodes: int                      # branch-and-bound nodes expanded
    seconds: float
    method: str                     # identical | no_candidates | no_search_needed | branch_and_bound
    stopped_by: Optional[str] = None
    n_candidates: int = 0           # size of the association graph
    largest_component: int = 0      # largest group of mutually dependent candidates


def _image(atom: Atom, phi: Dict[int, Optional[int]]) -> Optional[Atom]:
    args = []
    for a in atom.args:
        if isinstance(a, int):
            b = phi.get(a)
            if b is None:
                return None
            args.append(b)
        else:
            args.append(a)
    return Atom(atom.definite, atom.predicate, tuple(args))


def score_mapping(gold: Sequence[Atom], pred: Sequence[Atom], phi: Dict[int, Optional[int]]) -> int:
    """Matched atoms under one fixed variable mapping (multiset semantics).
    ``phi`` must be injective on its mapped values; this is checked."""
    vals = [v for v in phi.values() if v is not None]
    if len(vals) != len(set(vals)):
        raise ValueError("variable mapping is not one-to-one")
    pcount = Counter(pred)
    gimg = Counter(img for img in (_image(a, phi) for a in gold) if img is not None)
    return sum(min(c, pcount[img]) for img, c in gimg.items())


def _pattern_ok(gargs: Tuple[Arg, ...], targs: Tuple[Arg, ...]) -> bool:
    """Could gold argument tuple ``gargs`` map onto predicted tuple ``targs`` under
    SOME injective variable mapping?  Constants must be equal; variable slots must
    hold variables; equal gold variables need equal predicted variables and
    distinct gold variables need distinct predicted variables."""
    for g, t in zip(gargs, targs):
        if isinstance(g, int):
            if not isinstance(t, int):
                return False
        elif g != t:
            return False
    for p in range(len(gargs)):
        if not isinstance(gargs[p], int):
            continue
        for q in range(p + 1, len(gargs)):
            if isinstance(gargs[q], int) and ((gargs[p] == gargs[q]) != (targs[p] == targs[q])):
                return False
    return True


def _atom_sort_key(a: Atom) -> tuple:
    return (a.definite, a.predicate,
            tuple((0, x, "") if isinstance(x, int) else (1, 0, x) for x in a.args))


def _bits(mask: int) -> Iterable[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def _popcount(mask: int) -> int:
    return bin(mask).count("1")


class _CliqueSearch:
    """Maximum-weight clique on bitset adjacency: branch-and-bound with a
    greedy-colouring bound.  One instance per example; the node budget is shared
    by all components of that example."""

    def __init__(self, adj: List[int], weight: List[int], node_budget: int,
                 time_budget: Optional[float]):
        self.adj, self.w = adj, weight
        self.node_budget, self.time_budget = node_budget, time_budget
        self.nodes = 0
        self.stopped_by: Optional[str] = None
        self.t0 = time.perf_counter()

    def colour(self, P: int) -> Tuple[List[int], List[int]]:
        """Partition P into classes of pairwise NON-adjacent vertices.  A clique
        holds at most one vertex of each class, so the running sum of class
        maxima bounds the weight of any clique inside the vertices listed so far."""
        adj, w = self.adj, self.w
        order: List[int] = []
        bounds: List[int] = []
        total = 0
        while P:
            Q, cls_max, start = P, 0, len(order)
            while Q:
                low = Q & -Q
                v = low.bit_length() - 1
                order.append(v)
                if w[v] > cls_max:
                    cls_max = w[v]
                P ^= low
                Q = (Q ^ low) & ~adj[v]
            total += cls_max
            bounds.extend([total] * (len(order) - start))
        return order, bounds

    def greedy(self, comp: int) -> Tuple[int, List[int]]:
        adj, w = self.adj, self.w
        best_w, best = -1, []
        for mode in (0, 1):
            P, chosen, wt = comp, [], 0
            while P:
                if mode == 0:                      # index order (identity-preserving candidates first)
                    v = (P & -P).bit_length() - 1
                else:                              # fewest conflicts with what is still available
                    v = max(_bits(P), key=lambda x: (_popcount(adj[x] & P), -x))
                chosen.append(v)
                wt += w[v]
                P &= adj[v]
            if wt > best_w:
                best_w, best = wt, chosen
        return best_w, best

    def solve(self, comp: int) -> Tuple[int, List[int], int, bool]:
        """(best weight found, its vertices, upper bound, optimum proven)."""
        _, bounds = self.colour(comp)
        upper = bounds[-1]
        self.best_w, self.best = self.greedy(comp)
        if self.best_w >= upper:
            return self.best_w, self.best, self.best_w, True
        if self.stopped_by:
            return self.best_w, self.best, upper, False
        self.cur: List[int] = []
        self._expand(comp, 0)
        if self.stopped_by:
            return self.best_w, self.best, upper, False
        return self.best_w, self.best, self.best_w, True

    def _expand(self, P: int, cur_w: int) -> None:
        self.nodes += 1
        if self.nodes > self.node_budget:
            self.stopped_by = "node_budget"
            return
        if self.time_budget is not None and self.nodes % 64 == 0 \
                and time.perf_counter() - self.t0 > self.time_budget:
            self.stopped_by = "time_budget"
            return
        order, bounds = self.colour(P)
        adj, w = self.adj, self.w
        for k in range(len(order) - 1, -1, -1):
            if cur_w + bounds[k] <= self.best_w:
                return
            v = order[k]
            nw = cur_w + w[v]
            self.cur.append(v)
            rest = P & adj[v]
            if rest:
                self._expand(rest, nw)
            elif nw > self.best_w:
                self.best_w, self.best = nw, list(self.cur)
            self.cur.pop()
            if self.stopped_by:
                return
            P &= ~(1 << v)


def align(gold: Sequence[Atom], pred: Sequence[Atom], *, node_budget: int = DEFAULT_NODE_BUDGET,
          time_budget: Optional[float] = None) -> Alignment:
    """Maximum number of matched atoms over all admissible (injective, globally
    consistent) variable alignments.  Deterministic for given inputs when no
    ``time_budget`` is set.  If a budget stops the search, ``matched`` is the best
    count found (a lower bound), ``upper_bound`` is a proven upper bound and
    ``proven_optimal`` is False."""
    t0 = time.perf_counter()
    gcount, pcount = Counter(gold), Counter(pred)

    def finish(phi: Dict[int, Optional[int]], weight: int, upper: int, proven: bool, nodes: int,
               method: str, stopped: Optional[str], n_cand: int, largest: int) -> Alignment:
        matched = score_mapping(gold, pred, phi)
        if matched < weight or (proven and matched != weight):
            raise AssertionError("internal error: mapping score disagrees with the search result")
        upper = max(upper, matched)
        pool: Dict[Atom, List[int]] = defaultdict(list)
        for j, a in enumerate(pred):
            pool[a].append(j)
        mg, mp, mapping = [], [], {}
        for i, a in enumerate(gold):
            img = _image(a, phi)
            if img is not None and pool.get(img):
                mg.append(i)
                mp.append(pool[img].pop(0))
                for v in a.variables():
                    mapping[v] = phi[v]
        if len(mg) != matched:
            raise AssertionError("internal error: matched-pair recovery disagrees with the alignment score")
        return Alignment(matched, upper, proven or matched == upper, dict(sorted(mapping.items())),
                         mg, mp, nodes, time.perf_counter() - t0, method, stopped, n_cand, largest)

    if gcount == pcount:
        ident = {v: v for a in gold for v in a.variables()}
        return finish(ident, len(gold), len(gold), True, 0, "identical", None, 0, 0)

    # Candidates (vertices of the association graph).
    p_by_key: Dict[tuple, List[Atom]] = defaultdict(list)
    for t in sorted(pcount, key=_atom_sort_key):
        p_by_key[t.key].append(t)
    cands = []
    for g in sorted(gcount, key=_atom_sort_key):
        for t in p_by_key.get(g.key, ()):
            if _pattern_ok(g.args, t.args):
                pairs = tuple(dict.fromkeys((a, b) for a, b in zip(g.args, t.args) if isinstance(a, int)))
                cands.append((-min(gcount[g], pcount[t]), any(a != b for a, b in pairs),
                              _atom_sort_key(g), _atom_sort_key(t), pairs))
    if not cands:
        return finish({}, 0, 0, True, 0, "no_candidates", None, 0, 0)
    cands.sort()                    # heavier first, then identity-preserving, then a fixed order
    weight = [-c[0] for c in cands]
    pairs_of = [c[4] for c in cands]
    n = len(cands)

    # Conflicts: same gold variable with another image, or same predicted variable
    # with another pre-image.
    with_gold_var: Dict[int, int] = defaultdict(int)
    with_pred_var: Dict[int, int] = defaultdict(int)
    with_pair: Dict[Tuple[int, int], int] = defaultdict(int)
    for x, pairs in enumerate(pairs_of):
        bit = 1 << x
        for (v, u) in pairs:
            with_gold_var[v] |= bit
            with_pred_var[u] |= bit
            with_pair[(v, u)] |= bit
    conflict = [0] * n
    for x, pairs in enumerate(pairs_of):
        c = 0
        for (v, u) in pairs:
            c |= (with_gold_var[v] | with_pred_var[u]) & ~with_pair[(v, u)]
        conflict[x] = c

    # Connected components of the conflict relation.
    components: List[int] = []
    remaining = (1 << n) - 1
    while remaining:
        comp = frontier = remaining & -remaining
        while frontier:
            low = frontier & -frontier
            new = conflict[low.bit_length() - 1] & ~comp
            comp |= new
            frontier = (frontier ^ low) | new
        components.append(comp)
        remaining &= ~comp

    everything = (1 << n) - 1
    adj = [everything & ~conflict[x] & ~(1 << x) for x in range(n)]
    search = _CliqueSearch(adj, weight, node_budget, time_budget)
    chosen: List[int] = []
    total = upper = 0
    proven = True
    largest = 0
    for comp in sorted(components, key=lambda c: (_popcount(c), c)):   # small components first
        size = _popcount(comp)
        largest = max(largest, size)
        if size == 1:
            x = comp.bit_length() - 1
            chosen.append(x)
            total += weight[x]
            upper += weight[x]
            continue
        w, verts, ub, ok = search.solve(comp)
        chosen.extend(verts)
        total += w
        upper += ub
        proven = proven and ok

    gkey, pkey = Counter(a.key for a in gold), Counter(a.key for a in pred)
    upper = min(upper, sum(min(c, pkey[k]) for k, c in gkey.items()))
    phi: Dict[int, Optional[int]] = {}
    for x in chosen:
        phi.update(pairs_of[x])
    method = "branch_and_bound" if search.nodes else "no_search_needed"
    return finish(phi, total, upper, proven, search.nodes, method, search.stopped_by, n, largest)


# --------------------------------------------------------------------------- #
# 4. Per-example metrics                                                       #
# --------------------------------------------------------------------------- #

def prf(matched: float, n_pred: int, n_gold: int) -> Tuple[float, float, float]:
    """Precision, recall, F1.  Empty sides: both empty -> (1, 1, 1); otherwise an
    empty side has value 0 (an empty prediction recovers nothing)."""
    if n_gold == 0 and n_pred == 0:
        return 1.0, 1.0, 1.0
    p = matched / n_pred if n_pred else 0.0
    r = matched / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


@dataclass
class LFComparison:
    scorable: bool
    unscorable_reason: Optional[str]
    gold_status: str
    pred_status: str
    n_gold: int
    n_pred: int                       # well-formed atoms + malformed segments
    n_pred_malformed: int
    matched: int
    matched_upper_bound: int
    alignment_proven_optimal: bool
    precision: float
    recall: float
    f1: float
    f1_upper_bound: float
    structurally_equivalent: Optional[bool]   # None: unresolved alignment could still be equivalent
    index_preserving_alignment: bool          # keeping every x _ N unchanged already attains `matched`
    index_sensitive_matched: int              # diagnostic: no renaming at all
    index_sensitive_f1: float
    predicate_label_matched: int              # diagnostic: predicate/definite/arity only, arguments ignored
    predicate_label_f1: float
    gold_atoms_by_class: Dict[str, int]
    matched_gold_by_class: Dict[str, int]
    mapping: Dict[str, int]
    alignment_method: str
    alignment_nodes: int
    alignment_candidates: int
    alignment_largest_component: int
    alignment_seconds: float
    alignment_stopped_by: Optional[str]
    pred_malformed_reasons: List[str]
    gold_warnings: List[str]
    pred_warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def compare_lfs(gold: str, prediction: str, *, node_budget: int = DEFAULT_NODE_BUDGET,
                time_budget: Optional[float] = None) -> LFComparison:
    g, p = parse_lf(gold), parse_lf(prediction)
    base = dict(gold_status=g.status, pred_status=p.status,
                pred_malformed_reasons=[m.reason for m in p.malformed],
                gold_warnings=sorted(set(g.warnings)), pred_warnings=sorted(set(p.warnings)))
    gold_usable = g.status in ("ok", "empty")
    if not gold_usable or p.status == "unsupported":
        reason = (f"gold_{g.status}" + (f":{g.unsupported_reason}" if g.unsupported_reason else "")
                  if not gold_usable else f"prediction_unsupported:{p.unsupported_reason}")
        return LFComparison(scorable=False, unscorable_reason=reason, n_gold=len(g.atoms),
                            n_pred=p.n_units, n_pred_malformed=len(p.malformed), matched=0,
                            matched_upper_bound=0, alignment_proven_optimal=False, precision=0.0,
                            recall=0.0, f1=0.0, f1_upper_bound=0.0, structurally_equivalent=None,
                            index_preserving_alignment=False, index_sensitive_matched=0,
                            index_sensitive_f1=0.0, predicate_label_matched=0, predicate_label_f1=0.0,
                            gold_atoms_by_class={}, matched_gold_by_class={}, mapping={},
                            alignment_method="none", alignment_nodes=0, alignment_candidates=0,
                            alignment_largest_component=0, alignment_seconds=0.0,
                            alignment_stopped_by=None, **base)

    n_gold, n_pred = len(g.atoms), p.n_units
    al = align(g.atoms, p.atoms, node_budget=node_budget, time_budget=time_budget)
    pr, rc, f1 = prf(al.matched, n_pred, n_gold)
    _, _, f1_up = prf(al.upper_bound, n_pred, n_gold)

    could_be_equal = not p.malformed and n_gold == n_pred
    if could_be_equal and al.matched == n_gold:
        equivalent: Optional[bool] = True
    elif could_be_equal and not al.proven_optimal and al.upper_bound == n_gold:
        equivalent = None
    else:
        equivalent = False

    pvars = p.variables()
    ident = {v: v for v in g.variables() if v in pvars}
    idx = score_mapping(g.atoms, p.atoms, ident)
    pk = Counter(a.key for a in p.atoms)
    lab = sum(min(c, pk[k]) for k, c in Counter(a.key for a in g.atoms).items())

    by_class = Counter(a.atom_class for a in g.atoms)
    m_class = Counter(g.atoms[i].atom_class for i in al.matched_gold)
    return LFComparison(
        scorable=True, unscorable_reason=None, n_gold=n_gold, n_pred=n_pred,
        n_pred_malformed=len(p.malformed), matched=al.matched, matched_upper_bound=al.upper_bound,
        alignment_proven_optimal=al.proven_optimal, precision=pr, recall=rc, f1=f1, f1_upper_bound=f1_up,
        structurally_equivalent=equivalent,
        index_preserving_alignment=(idx == al.matched),
        index_sensitive_matched=idx, index_sensitive_f1=prf(idx, n_pred, n_gold)[2],
        predicate_label_matched=lab, predicate_label_f1=prf(lab, n_pred, n_gold)[2],
        gold_atoms_by_class={c: by_class[c] for c in ATOM_CLASSES if by_class[c]},
        matched_gold_by_class={c: m_class[c] for c in ATOM_CLASSES if by_class[c]},
        mapping={str(k): v for k, v in al.mapping.items()},
        alignment_method=al.method, alignment_nodes=al.nodes, alignment_candidates=al.n_candidates,
        alignment_largest_component=al.largest_component, alignment_seconds=round(al.seconds, 6),
        alignment_stopped_by=al.stopped_by, **base)


# --------------------------------------------------------------------------- #
# 5. Aggregation                                                               #
# --------------------------------------------------------------------------- #

def aggregate(rows: Iterable[dict]) -> dict:
    """Aggregate per-example dicts (LFComparison.to_dict() plus a boolean
    ``official_exact_match``).  Micro scores pool atom counts before dividing;
    macro F1 averages per-example F1.  Unscorable examples are excluded from the
    relational scores and counted; unresolved alignments give bounds."""
    rows = list(rows)
    n = len(rows)
    em = sum(1 for r in rows if r.get("official_exact_match"))
    sc = [r for r in rows if r["scorable"]]
    G = sum(r["n_gold"] for r in sc)
    P = sum(r["n_pred"] for r in sc)
    M = sum(r["matched"] for r in sc)
    MU = sum(r["matched_upper_bound"] for r in sc)
    IDX = sum(r["index_sensitive_matched"] for r in sc)
    LAB = sum(r["predicate_label_matched"] for r in sc)
    mp, mr, mf = prf(M, P, G)
    _, _, mfu = prf(MU, P, G)
    k = len(sc)
    eq = sum(1 for r in sc if r["structurally_equivalent"] is True)
    eq_unknown = sum(1 for r in sc if r["structurally_equivalent"] is None)
    cls_g: Counter = Counter()
    cls_m: Counter = Counter()
    for r in sc:
        cls_g.update(r["gold_atoms_by_class"])
        cls_m.update(r["matched_gold_by_class"])
    unscorable = Counter(r["unscorable_reason"] for r in rows if not r["scorable"])

    def rate(a: float, b: int) -> Optional[float]:
        return a / b if b else None

    return {
        "n_examples": n,
        "n_scorable": k,
        "n_unscorable": n - k,
        "unscorable_reasons": dict(unscorable),
        "official_exact_match": {"correct": em, "n": n, "accuracy": rate(em, n)},
        "structural_equivalence": {"equivalent": eq, "unknown": eq_unknown, "n": k,
                                   "accuracy": rate(eq, k),
                                   "accuracy_upper_bound": rate(eq + eq_unknown, k)},
        "relational_micro": {"gold_atoms": G, "pred_units": P, "matched": M, "matched_upper_bound": MU,
                             "precision": mp if k else None, "recall": mr if k else None,
                             "f1": mf if k else None, "f1_upper_bound": mfu if k else None},
        "relational_macro_f1": rate(sum(r["f1"] for r in sc), k),
        "relational_macro_f1_upper_bound": rate(sum(r["f1_upper_bound"] for r in sc), k),
        "alignment": {"proven_optimal": sum(1 for r in sc if r["alignment_proven_optimal"]),
                      "unresolved": sum(1 for r in sc if not r["alignment_proven_optimal"]),
                      "index_preserving": sum(1 for r in sc if r["index_preserving_alignment"])},
        "pred_malformed_examples": sum(1 for r in sc if r["n_pred_malformed"]),
        "recall_by_atom_class": {c: {"gold": cls_g[c], "matched": cls_m[c], "recall": rate(cls_m[c], cls_g[c])}
                                 for c in ATOM_CLASSES if cls_g[c]},
        "diagnostic_index_sensitive_micro_f1": prf(IDX, P, G)[2] if k else None,
        "diagnostic_predicate_label_micro_f1": prf(LAB, P, G)[2] if k else None,
    }
