"""A cursor in earlier text that learns what a reply changes while it repeats that text.

Works on bytes: a value has other tokens behind a comma than behind a quotation mark. ``feed`` takes
the bytes the target committed, ``draft`` proposes the next ones. Nothing outside the request is read.

What it can learn, each switched on by a letter in ``kinds``:
  w  a word (or the part of an identifier that differs) replaced by another one, wherever it comes again
  n  a number that moves by the same amount each time its place comes again
  p  a piece put in, left out or replaced between the same neighbours
  f  a value that follows the next record of a table or list in the request
Without letters the cursor only finds its place again after a difference.
"""

WORD = bytearray(256)
for _c in range(256):
    WORD[_c] = 48 <= _c <= 57 or 65 <= _c <= 90 or 97 <= _c <= 122 or _c == 95 or _c >= 128
STRONG = set(b"\"'`,;|\t\n<>()[]{}=")
DIGITS = bytes(48 if 48 <= c <= 57 else c for c in range(256))  # every digit reads as 0
REACH = 600  # bytes of source searched for the place where the text goes on
STOP = object()
# How often the first token is right, and each one behind it, by the bytes agreed in a row without a
# 16-token match; measured on the tuning transcripts (chances.py).
TRUST = ((32, 0.79, 0.93), (24, 0.72, 0.91), (16, 0.52, 0.88), (0, 0.48, 0.85))


def trust(solid):
    return next((first, on) for least, first, on in TRUST if solid >= least)


def spot(buf, a):
    """What names the place ``a``: the word in front with the marks between (``"city":"``), the
    column of a table row, or the line's own beginning."""
    d = a
    while d > 0 and a - d < 12 and not WORD[buf[d - 1]]:
        d -= 1
    marks = bytes(buf[d:a])
    if b"\n" in marks:
        return marks[marks.rfind(b"\n") :]
    sep = marks.strip(b" ")
    if sep in (b",", b"|", b"\t", b";", b"") and marks:
        line = buf.rfind(b"\n", max(0, a - 2000), a) + 1
        sep = sep or b" "
        n = buf.count(sep, line, a)
        if n > (2 if sep == b" " else 0) and buf.count(sep, line, min(len(buf), a + 200)) > 1:
            return b"column %d of " % n + sep
    w = d
    while w > 0 and d - w < 24 and WORD[buf[w - 1]]:
        w -= 1
    return bytes(buf[w:a])


def core(old, new):
    """The differing part of two words, widened to an underscore or a change of case."""
    n = min(len(old), len(new))
    a = 0
    while a < n and old[a] == new[a]:
        a += 1
    b = 0
    while b < n - a and old[-1 - b] == new[-1 - b]:
        b += 1

    def edge(w, i):
        return i == 0 or i == len(w) or w[i - 1] == 95 or w[i] == 95 or (
            97 <= w[i - 1] <= 122 and 65 <= w[i] <= 90)

    while a > 0 and not (edge(old, a) and edge(new, a)):
        a -= 1
    while b > 0 and not (edge(old, len(old) - b) and edge(new, len(new) - b)):
        b -= 1
    return old[a : len(old) - b], new[a : len(new) - b]


def number(word):
    """The last run of digits of a word: (start, end), or None."""
    e = len(word)
    while e > 0 and not 48 <= word[e - 1] <= 57:
        e -= 1
    s = e
    while s > 0 and 48 <= word[s - 1] <= 57:
        s -= 1
    return (s, e) if 0 < e - s < 13 else None


def moved(word, by):
    """``word`` with its last number moved, zeros in front kept."""
    s, e = number(word)
    value = int(word[s:e]) + by
    return None if value < 0 else word[:s] + str(value).encode().rjust(e - s if word[s] == 48 else 1, b"0") + word[e:]


class Learner:
    def __init__(self, buf, answer, kinds="wnpf"):
        self.buf, self.answer, self.kinds = buf, answer, kinds
        self.h = None  # the source byte that corresponds to the end of the reply
        self.agreed = 0  # bytes that agreed since the last difference
        self.solid = 0  # the same, differences that a rule explained not counted
        self.diff = None  # (source start, reply start, solid before) of an open difference
        self.trial = None  # a difference lined up at a word's end, not yet confirmed
        self.words, self.cores, self.numbers, self.pieces, self.fields = {}, {}, {}, {}, {}
        self.told = None  # the first edit of the last draft: (where, bytes, rule)
        self.learned = 0

    # ---- what the reply did ------------------------------------------------------------------

    def place(self, source, run):
        """Set the cursor from an exact match of ``run`` bytes that ends at ``source``."""
        if self.h is not None:
            if self.diff is None and self.agreed >= min(run, 24):
                return
            if self.diff is not None and len(self.buf) - self.diff[1] < 24:
                return
        self.h, self.diff, self.trial = source, None, None
        self.agreed = self.solid = run

    def seek(self, least=10, near=16384):
        """Without a cursor, or 24 bytes into a difference: the latest place that ends as the reply
        does, digits aside."""
        buf, end = self.buf, len(self.buf)
        if self.h is not None:
            if self.diff is None or end - self.diff[1] < 24:
                return
            least = 16
        if end - self.answer < least:
            return
        tail = buf[end - least : end]
        if sum(97 <= c <= 122 or 65 <= c <= 90 for c in tail) < 3:
            return
        first = max(0, end - near)
        near_text = buf[first:end].translate(DIGITS)
        at = near_text.rfind(tail.translate(DIGITS), 0, len(near_text) - 1)
        if at >= 0:
            at += least
            run, stop = least, len(near_text)
            while run < 64 and at - run > 0 and near_text[at - run - 1] == near_text[stop - run - 1]:
                run += 1
            self.place(first + at, run)

    def feed(self, p, end):
        buf = self.buf
        if self.told and end >= self.told[0] + len(self.told[1]):
            at, new, rule = self.told
            self.told = None
            if buf[at : at + len(new)] != new:  # what it foretold did not come: the rule loses its say
                if isinstance(rule, dict):
                    rule["miss"] += 1
                elif rule and isinstance(rule[0], int):
                    rule.append(0)
                else:
                    rule[2] += 1
        while p < end and self.h is not None:
            if self.diff is None:
                h, n = self.h, 0
                limit = end - p
                if buf[h : h + limit] == buf[p:end] and h + limit <= p:
                    n = limit
                else:
                    while n < limit and buf[h + n] == buf[p + n]:
                        n += 1
                if n and (self.words or self.cores or self.numbers):
                    self._kept(p, p + n, h)
                p, self.h = p + n, h + n
                self.agreed += n
                self.solid += n
                if self.trial and self.agreed >= 8:
                    self._learn(*self.trial[:4])
                    self.trial = None
                if p == end:
                    return
                if self.trial:  # lined up at the wrong place: open the difference again
                    a, _, b, _, before = self.trial
                    self.diff, self.trial, self.tail_only = (a, b, before), None, True
                else:
                    back = 0
                    while back < self.agreed and WORD[buf[p - back - 1]]:
                        back += 1
                    self.diff = (self.h - back, p - back, self.solid - back)
                    self.tail_only = False
                self.agreed = self.solid = 0
            got = self._line_up(end)
            if got is None:
                if end - self.diff[1] > 400:
                    self.h = self.diff = None
                return
            i, j, explained = got
            a, b, before = self.diff
            self.diff = None
            self.agreed = 0
            self.h, p = min(i, j - 1), j
            if explained:
                self.solid = before + (j - b)
                self._learn(a, i, b, j)
            else:
                self.trial = (a, i, b, j, before) if before >= 8 else None

    def _line_up(self, end):
        """Where source and reply go on together: (source, reply, a rule foretold it)."""
        buf = self.buf
        a, b, _ = self.diff
        if not self.tail_only:
            got = self._foretold(a, b)
            if got not in (None, STOP) and a + got[0] <= b:
                size, new = got[:2]
                stop = b + len(new)
                if stop <= end and buf[b:stop] == new and (
                    stop == end or not new or not (WORD[new[-1]] and WORD[buf[stop]])):
                    if stop < end or not new or not WORD[new[-1]]:
                        return a + size, stop, True
            j = b
            while j < end and WORD[buf[j]]:
                j += 1
            if j < end:
                i = a
                while i < b and WORD[buf[i]]:
                    i += 1
                if (i > a or j > b) and i < b and buf[i] == buf[j]:
                    return i, j, False
                if buf[j] in STRONG:
                    i = buf.find(buf[j : j + 1], a, min(a + 160, b))
                    if i >= 0 and buf.find(b"\n", a, i) < 0:
                        return i, j, False
        j = b
        while j < end and WORD[buf[j]]:
            j += 1
        if j < end and end - 8 >= b and any(WORD[c] for c in buf[end - 8 : end]):
            at = buf.find(buf[end - 8 : end], a, min(a + REACH, b))
            if at >= 0:
                back = 0
                while at - back > a and end - 8 - back > b and buf[at - back - 1] == buf[end - 9 - back]:
                    back += 1
                if 8 + back >= 8 + (at - back - a) // 32:  # a longer jump needs a longer match
                    return at - back, end - 8 - back, False
        return None

    def _learn(self, a, i, b, j):
        buf = self.buf
        old, new = bytes(buf[a:i]), bytes(buf[b:j])
        if len(old) > 200 or len(new) > 200:
            return
        self.learned += 1
        here = spot(buf, a)
        a1, b1 = number(old), number(new)
        whole = all(WORD[c] for c in old) and all(WORD[c] for c in new)
        if "n" in self.kinds and a1 and b1 and whole and old[: a1[0]] == new[: b1[0]] and old[a1[1] :] == new[b1[1] :]:
            self.numbers.setdefault(here, []).append(int(new[b1[0] : b1[1]]) - int(old[a1[0] : a1[1]]))
        elif old and new and whole:
            if "w" in self.kinds:
                for table, (o, n) in ((self.words, (old, new)), (self.cores, core(old, new))):
                    if len(o) >= (1 if table is self.words else 3) and n != o:
                        rule = table.get(o)
                        table[o] = [n, rule[1] + 1 if rule and rule[0] == n else 1, 0]
        elif "p" in self.kinds:
            left, right = bytes(buf[max(0, a - 3) : a]), bytes(buf[i : i + 4])
            rule = self.pieces.get((left, old, right if not old else b""))
            self.pieces[(left, old, right if not old else b"")] = [
                new, rule[1] + 1 if rule and rule[0] == new else 1, 0]
        if "f" in self.kinds and new and here[-1:] not in b"\n ":
            f = self.fields.setdefault(here, {"new": [], "at": None, "hits": 0, "miss": 0})
            told = self._next_value(f)
            if told is not None:
                if told[0].startswith(new):
                    f["hits"] += 1
                    f["at"] = told[1]
                    f["new"].append(told[0])
                    return
                f["miss"] += 1
            f["new"].append(new)
            f["at"] = self._find_value(new, f["at"])

    def _kept(self, p, end, h):
        """Words and numbers that a rule would have changed and the reply repeated."""
        buf = self.buf
        i = p
        while i < end:
            if WORD[buf[i]] and not (i > 0 and WORD[buf[i - 1]]):
                j = i
                while j < end and WORD[buf[j]]:
                    j += 1
                if j < end:
                    w = bytes(buf[i:j])
                    if w in self.words:
                        self.words[w][2] += 1
                    else:
                        for o, rule in self.cores.items():
                            if o in w:
                                rule[2] += 1
                    if self.numbers and number(w):
                        here = spot(buf, h + i - p)
                        if here in self.numbers:
                            self.numbers[here].append(0)
                i = j
            else:
                i += 1

    # ---- values that come from the next record -----------------------------------------------

    def _find_value(self, value, last):
        """Where the request states ``value`` as a whole field: after the last place, or the first."""
        buf = self.buf
        for start in ((last, 0) if last is not None else (0,)):
            at = buf.find(value, start, self.answer)
            for _ in range(20):
                if at < 0:
                    break
                e = at + len(value)
                if (at == 0 or not WORD[buf[at - 1]]) and (e >= self.answer or not WORD[buf[e]]):
                    return at
                at = buf.find(value, at + 1, self.answer)
        return None

    def _next_value(self, f):
        """The value at the same place of the next record: (value, where), by key or by column."""
        at, buf, stop = f["at"], self.buf, self.answer
        if at is None or not f["new"]:
            return None
        size = len(f["new"][-1])
        line = buf.rfind(b"\n", 0, at) + 1
        lead = bytes(buf[max(line, at - 14) : at])
        key = lead[max(0, max((lead.rfind(c) for c in (b",", b"{", b"|", b" ")), default=0)):] if lead else b""
        if any(97 <= c <= 122 for c in key) and key[-1:] in (b'"', b":", b" ", b"=", b">"):  # "name": "
            q = buf.find(key, at + size, min(stop, at + size + 4000))
            if q < 0:
                return None
            q += len(key)
        else:
            sep = next((s for s in (b"|", b"\t", b",", b";") if s in buf[line : at + size + 1]), None)
            nl = buf.find(b"\n", at, stop)
            if nl < 0 or sep is None:
                return None
            q = nl + 1
            for _ in range(buf.count(sep, line, at)):
                q = buf.find(sep, q, stop) + 1
                if q == 0:
                    return None
            while q < stop and buf[q] == 32:
                q += 1
        after = buf[at + size] if at + size < stop else 10
        e = q
        while e < stop and buf[e] != after and buf[e] != 10 and e - q < 160:
            e += 1
        value = bytes(buf[q:e]).rstrip(b" ")
        return (value, q) if value else None

    # ---- what comes next ---------------------------------------------------------------------

    def _foretold(self, a, b, told=None):
        """A rule for the source text at ``a``: (source bytes, new bytes, chance, rule), STOP if this
        place changes every time and nothing says to what, or None to repeat it."""
        buf = self.buf
        for (left, old, right), rule in self.pieces.items():
            if buf.startswith(left, a - len(left)) and buf.startswith(old or right, a) and rule[2] == 0:
                return len(old), rule[0], (0.5, 0.85, 0.95)[min(rule[1], 3) - 1], rule
        i, n = a, len(buf)
        while i < n and WORD[buf[i]]:
            i += 1
        w = bytes(buf[a:i])
        here = spot(buf, a) if (self.numbers or self.fields) else None
        moves = self.numbers.get(here) if number(w) else None
        if moves:
            if len(moves) > 1 and moves[-1] == moves[-2] or len(moves) == 1:
                if moves[-1] == 0:
                    return None
                value = moved(w, moves[-1])
                if value is not None:
                    return len(w), value, 0.95 if len(moves) > 2 else 0.85 if len(moves) > 1 else 0.6, moves
        f = self.fields.get(here) if here is not None else None
        if f:
            next_value = self._next_value(f if told is None else told.setdefault(here, dict(f)))
            size = len(w)
            if next_value is not None and f["hits"] > f["miss"]:
                if len(f["new"]) > 0:  # the source's own field ends where the value's does
                    e = a
                    stop = min(n, a + 160)
                    while e < stop and buf[e] not in STRONG:
                        e += 1
                    size = e - a
                if told is not None:
                    told[here]["at"] = next_value[1]
                    told[here]["new"] = [next_value[0]]
                return size, next_value[0], 0.9 if f["hits"] > 1 else 0.75, self.fields[here]
            if len(f["new"]) > 2 and len(set(f["new"][-3:])) == 3:
                return STOP
        if moves:
            return STOP
        if w:
            rule = self.words.get(w)
            if rule and rule[1] > rule[2]:
                return len(w), rule[0], (0.6, 0.9, 0.95)[min(rule[1], 3) - 1], rule
            if not rule:
                for o, rule in self.cores.items():
                    if rule[1] > rule[2] and o in w:
                        return len(w), w.replace(o, rule[0]), (0.55, 0.85, 0.92)[min(rule[1], 3) - 1], rule
        return None

    def draft(self, size):
        """The next bytes of the reply, about ``size``: (bytes, [(offset, chance)], offset of the
        first edit or None, ended at a place it cannot foretell). The text is read from the reply's
        own end on, so a list goes on from the record being written."""
        buf, end = self.buf, len(self.buf)
        if self.h is None:
            return b"", [], None, False
        h, marks, first, stopped, told = self.h, [], None, False, {}
        if self.diff is not None:
            a, b, before = self.diff
            got = None if self.tail_only else self._foretold(a, b, told)
            if got in (None, STOP) or before < 16:
                return b"", [], None, False
            size_old, new, chance, _ = got
            done = bytes(buf[b:end])
            if not new.startswith(done):
                return b"", [], None, False
            marks.append((0, 0.97 if done else chance))
            buf += new[len(done):]
            h, first = a + size_old, 0
        elif self.agreed < 8 and self.trial is None and self.solid < 16:
            return b"", [], None, False
        else:
            marks.append((0, trust(self.solid)[0]))
        rules = self.words or self.cores or self.numbers or self.pieces or self.fields
        while len(buf) - end < size and h < len(buf):
            if rules and not (WORD[buf[h]] and WORD[buf[-1]]):
                got = self._foretold(h, len(buf), told)
                if got is STOP:
                    stopped = True
                    break
                if got is not None and (got[0] or got[1]):
                    marks.append((len(buf) - end, got[2]))
                    if first is None:
                        first = len(buf) - end
                        self.told = (len(buf), got[1], got[3])
                    buf += got[1]
                    h += got[0]
                    if got[0] or len(marks) > 40:
                        continue
            i = h + 1
            if WORD[buf[h]]:
                while i < len(buf) and WORD[buf[i]]:
                    i += 1
            buf += buf[h:i]
            h = i
        out = bytes(buf[end:])
        del buf[end:]
        return out, marks, first, stopped
