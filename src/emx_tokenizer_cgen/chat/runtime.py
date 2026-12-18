"""The C text of the chat API: the helpers a render uses, the state and
its functions.  :mod:`.emit` translates the template to the body of the
render."""

from __future__ import annotations

import re

from . import class_data, jsonrt, num_data
from .domain import MAX_MESSAGES

# The message fields chat_add sets, in order (the base set; translate
# chooses those of a template, see api).
FIELDS = ("role", "content", "reasoning_content")
# The message fields that are JSON values (chat_set_json's), as the HF
# message schema has them; the others strings.
JSON_FIELDS = ("tool_calls",)

LITERAL_MAX = 4000  # bytes per C string literal (C99 guarantees 4095)


def c_string(data: bytes) -> str:
    """*data* as a C string literal: printable ASCII as is (``"``, ``\\``
    and ``?`` escaped, no trigraphs), all else as three-digit octal."""
    out = []
    for b in data:
        ch = chr(b)
        if ch in '"\\?':
            out.append("\\" + ch)
        elif 0x20 <= b < 0x7F:
            out.append(ch)
        else:
            out.append(f"\\{b:03o}")
    return '"' + "".join(out) + '"'


def helpers(p: str, used: set[str], slots: int = 0) -> list[str]:
    """The static functions named in *used* (without the prefix *p*;
    *slots*: the columns r[] of a message)."""
    used = jsonrt.closure(used)
    helpers = []
    if used & {"put", "put_v", "put_json"}:
        helpers.append(f"""
static void {p}_put(struct {p}_out *o, const char *s, size_t n)
{{
    size_t i;
    if (o->n <= o->cap && n <= o->cap - o->n)
        for (i = 0; i < n; i++)
            o->p[o->n + i] = s[i];
    o->n = n <= (size_t)-1 - o->n ? o->n + n : (size_t)-1;
}}
""")
    if "put_v" in used:
        helpers.append(f"""
/* Jinja's str() of a string, none or undefined value. */
static void {p}_put_v(struct {p}_out *o, struct {p}_v v)
{{
    if (v.k == 2)
        {p}_put(o, v.p, v.n);
    else if (v.k == 1)
        {p}_put(o, "None", 4);
}}
""")
    if "eq" in used:
        helpers.append(f"""
/* Python's ==: undefined only equals undefined, none only none. */
static bool {p}_eq(struct {p}_v a, struct {p}_v b)
{{
    size_t i;
    if (a.k != b.k || a.n != b.n)
        return false;
    for (i = 0; i < a.n; i++)
        if (a.p[i] != b.p[i])
            return false;
    return true;
}}
""")
    if "true" in used:
        helpers.append(f"""
static bool {p}_true(struct {p}_v v)
{{
    return v.k == 2 && v.n != 0;
}}
""")
    if "cmp" in used:
        helpers.append(f"""
/* The order of two ints: -1, 0, 1. */
static int {p}_cmp(long a, long b)
{{
    return (a > b) - (a < b);
}}
""")
    if "iu" in used:
        helpers.append(f"""
/* An int or undefined (-2147483647 - 1) where Jinja takes an int:
 * undefined is Jinja's error (the error flag and *v*, a value the int may
 * have: the bounds of the computation hold). */
static long {p}_iu(struct {p}_out *o, long x, long v)
{{
    if (x == -2147483647L - 1) {{
        o->err = true;
        return v;
    }}
    return x;
}}
""")
    if "fail" in used:
        helpers.append(f"""
/* Jinja's error in an expression (the error flag; a call: sequenced, also
 * as one of several arguments that fail). */
static struct {p}_v {p}_fail(struct {p}_out *o)
{{
    struct {p}_v v = {{0, 0, 0}};
    o->err = true;
    return v;
}}
""")
    if used & {"iu_def", "iu_true", "idigit"}:
        helpers.append(f"""
/* An int or undefined (-2147483647 - 1): defined. */
static bool {p}_iu_def(long x)
{{
    return x != -2147483647L - 1;
}}
""")
    if "iu_true" in used:
        helpers.append(f"""
/* Jinja's truth value of an int or undefined (false). */
static bool {p}_iu_true(long x)
{{
    return {p}_iu_def(x) && x != 0;
}}
""")
    if "add" in used:
        helpers.append(f"""
/* a + b of ints; beyond [-2147483647, 2147483647] (Python's ints are
 * unbounded) the error flag and 0. */
static long {p}_add(struct {p}_out *o, long a, long b)
{{
    if (b > 0 ? a > 2147483647L - b : a < -2147483647L - b) {{
        o->err = true;
        return 0;
    }}
    return a + b;
}}
""")
    if "sub" in used:
        helpers.append(f"""
/* a - b of ints; beyond [-2147483647, 2147483647] (Python's ints are
 * unbounded) the error flag and 0. */
static long {p}_sub(struct {p}_out *o, long a, long b)
{{
    if (b < 0 ? a > 2147483647L + b : a < -2147483647L + b) {{
        o->err = true;
        return 0;
    }}
    return a - b;
}}
""")
    if "mul" in used:
        helpers.append(f"""
/* a * b of ints (each in [-2147483647, 2147483647]); beyond it (Python's
 * ints are unbounded) the error flag and 0. */
static long {p}_mul(struct {p}_out *o, long a, long b)
{{
    long x = a < 0 ? -a : a, y = b < 0 ? -b : b;
    if (x != 0 && y > 2147483647L / x) {{
        o->err = true;
        return 0;
    }}
    return a * b;
}}
""")
    if "pow" in used:
        helpers.append(f"""
/* a ** b of ints (each in [-2147483647, 2147483647], b >= 0); beyond it
 * (Python's ints are unbounded) the error flag and 0. */
static long {p}_pow(struct {p}_out *o, long a, long b)
{{
    long r = 1, x = a < 0 ? -a : a;
    if (x <= 1)
        return a == 0 ? b == 0 : a == 1 || b % 2 == 0 ? 1 : -1;
    /* Serial: each step multiplies the last power; |a| >= 2, so at most 31
     * steps before the result fits no more. */
    while (b-- > 0) {{
        if ((r < 0 ? -r : r) > 2147483647L / x) {{
            o->err = true;
            return 0;
        }}
        r *= a;
    }}
    return r;
}}
""")
    if "range" in used:
        helpers.append(f"""
/* The number of items of range(a, b, step) (step not 0); more than the
 * sandbox's MAX_RANGE (100000): Jinja's error (the error flag) and none. */
static size_t {p}_range(struct {p}_out *o, long a, long b, long step)
{{
    unsigned long n = 0;
    if (step > 0 && a < b)
        n = ((unsigned long)b - (unsigned long)a - 1) / (unsigned long)step + 1;
    else if (step < 0 && a > b)
        n = ((unsigned long)a - (unsigned long)b - 1) / (unsigned long)-step + 1;
    if (n > 100000UL) {{
        o->err = true;
        return 0;
    }}
    return (size_t)n;
}}
""")
    if "fdiv" in used:
        helpers.append(f"""
/* a // b of Python: toward minus infinity (C's: toward 0); of b 0 Jinja's
 * error (the error flag) and 0.  a, b within [-LONG_MAX, LONG_MAX]: fits. */
static long {p}_fdiv(struct {p}_out *o, long a, long b)
{{
    long q;
    if (b == 0) {{
        o->err = true;
        return 0;
    }}
    q = a / b;
    if (a % b != 0 && (a < 0) != (b < 0))
        q -= 1;
    return q;
}}
""")
    if "mod" in used:
        helpers.append(f"""
/* a % b of Python: the sign of b (C's: of a); of b 0 Jinja's error (the
 * error flag) and 0. */
static long {p}_mod(struct {p}_out *o, long a, long b)
{{
    long r;
    if (b == 0) {{
        o->err = true;
        return 0;
    }}
    r = a % b;
    if (r != 0 && (r < 0) != (b < 0))
        r += b;
    return r;
}}
""")
    if used & {"trim", "trimpart", "strip", "title", "wsplit", "nwsplit", "wpiece"}:
        helpers.append(f"""
/* The length of the whitespace character (Python's str.isspace: ASCII's,
 * U+001C..U+001F, U+0085, U+00A0, U+1680, U+2000..U+200A, U+2028, U+2029,
 * U+202F, U+205F, U+3000) that is s[0, n) or starts it, else 0. */
static size_t {p}_space(const char *s, size_t n)
{{
    const unsigned char *u = (const unsigned char *)s;
    if (n == 0)
        return 0;
    if (u[0] == ' ' || (u[0] >= 9 && u[0] <= 13) || (u[0] >= 0x1c && u[0] <= 0x1f))
        return 1;
    if (n >= 2 && u[0] == 0xc2 && (u[1] == 0x85 || u[1] == 0xa0))
        return 2;
    if (n < 3)
        return 0;
    if ((u[0] == 0xe1 && u[1] == 0x9a && u[2] == 0x80)
        || (u[0] == 0xe2 && u[1] == 0x80
            && ((u[2] >= 0x80 && u[2] <= 0x8a) || u[2] == 0xa8 || u[2] == 0xa9 || u[2] == 0xaf))
        || (u[0] == 0xe2 && u[1] == 0x81 && u[2] == 0x9f)
        || (u[0] == 0xe3 && u[1] == 0x80 && u[2] == 0x80))
        return 3;
    return 0;
}}
""")
    if "string" in used:
        helpers.append(f"""
/* Jinja's string filter of v: a string itself, none "None", undefined "". */
static struct {p}_v {p}_string(struct {p}_v v)
{{
    static const struct {p}_v none = {{"None", 4, 2}}, empty = {{"", 0, 2}};
    return v.k == 2 ? v : v.k == 1 ? none : empty;
}}
""")
    if "digit" in used:
        helpers.append(f"""
/* A part of the decimal of x (|x| <= 2^31 - 1, see the translation): of
 * d 0 its sign ("-" or ""), else its digit of 10^k = d ("" before the
 * first digit, the one of 1 always there). */
static struct {p}_v {p}_digit(long x, unsigned long d)
{{
    static const char digits[] = "-0123456789";
    struct {p}_v v;
    unsigned long u = x < 0 ? 0UL - (unsigned long)x : (unsigned long)x;
    v.k = 2;
    v.p = digits;
    v.n = 0;
    if (d == 0) {{
        v.n = x < 0;
    }} else if (u >= d || d == 1) {{
        v.p = digits + 1 + (u / d) % 10;
        v.n = 1;
    }}
    return v;
}}
""")
    if "idigit" in used:
        helpers.append(f"""
/* A part of the decimal of an int or undefined (every part ""). */
static struct {p}_v {p}_idigit(long x, unsigned long d)
{{
    struct {p}_v v = {p}_digit({p}_iu_def(x) ? x : 0L, d);
    if (!{p}_iu_def(x))
        v.n = 0;
    return v;
}}
""")
    if used & {"trim", "trimpart"}:
        helpers.append(f"""
/* Python's str.lstrip (lead), rstrip (trail) of the string of v
 * (undefined: "", none: "None"), a part of v.  Serial (rule 9): scans from
 * each end. */
static struct {p}_v {p}_trims(struct {p}_v v, bool lead, bool trail)
{{
    static const struct {p}_v none = {{"None", 4, 2}}, empty = {{"", 0, 2}};
    size_t k;
    if (v.k == 1)
        v = none;
    if (v.k != 2)
        return empty;
    while (lead && (k = {p}_space(v.p, v.n)) != 0) {{
        v.p += k;
        v.n -= k;
    }}
    while (trail) {{
        if (v.n >= 1 && {p}_space(v.p + v.n - 1, 1) == 1)
            k = 1;
        else if (v.n >= 2 && {p}_space(v.p + v.n - 2, 2) == 2)
            k = 2;
        else if (v.n >= 3 && {p}_space(v.p + v.n - 3, 3) == 3)
            k = 3;
        else
            break;
        v.n -= k;
    }}
    return v;
}}
""")
    if "trim" in used:
        helpers.append(f"""
/* Jinja's trim: Python's str.strip of the string of v. */
static struct {p}_v {p}_trim(struct {p}_v v)
{{
    return {p}_trims(v, true, true);
}}
""")
    if "trimpart" in used:
        helpers.append(f"""
/* Jinja's trim of the string of parts a[0, n) (each as Jinja's str: none
 * "None", undefined ""): its part i.  Python's str.strip of the whole: the
 * part's leading whitespace where all before it is whitespace, its
 * trailing where all after it is (a part is whole code points: valid
 * UTF-8, as the strings Jinja gets).  Serial (rule 9): per call, the other
 * parts up to their first non-whitespace (of n parts, n calls: each part
 * evaluated in the C expression of each). */
static struct {p}_v {p}_trimpart(const struct {p}_v *a, size_t n, size_t i)
{{
    size_t j;
    bool lead = true, trail = true;
    for (j = 0; j < i && lead; j++)
        lead = {p}_trims(a[j], true, false).n == 0;
    for (j = i + 1; j < n && trail; j++)
        trail = {p}_trims(a[j], true, false).n == 0;
    return {p}_trims(a[i], lead, trail);
}}
""")
    if "strip" in used:
        helpers.append(f"""
/* Python's str.strip (mode 3), lstrip (1), rstrip (2) of v: of the ASCII
 * characters c[0, nc), of whitespace if c is NULL; of none, undefined
 * Jinja's error (the error flag).  Serial (rule 9): scans from each end. */
static struct {p}_v {p}_strip(struct {p}_out *o, struct {p}_v v, const char *c, size_t nc,
                              int mode)
{{
    size_t j, k;
    if (v.k != 2) {{
        o->err = true;
        return v;
    }}
    while (mode & 1 && v.n != 0) {{
        if (c == 0)
            k = {p}_space(v.p, v.n);
        else
            for (j = 0, k = 0; j < nc && k == 0; j++)
                k = v.p[0] == c[j];
        if (k == 0)
            break;
        v.p += k;
        v.n -= k;
    }}
    while (mode & 2 && v.n != 0) {{
        k = 0;
        if (c != 0)
            for (j = 0; j < nc && k == 0; j++)
                k = v.p[v.n - 1] == c[j];
        else if ({p}_space(v.p + v.n - 1, 1) == 1)
            k = 1;
        else if (v.n >= 2 && {p}_space(v.p + v.n - 2, 2) == 2)
            k = 2;
        else if (v.n >= 3 && {p}_space(v.p + v.n - 3, 3) == 3)
            k = 3;
        if (k == 0)
            break;
        v.n -= k;
    }}
    return v;
}}
""")
    if used & {"wsplit", "nwsplit", "wpiece"}:
        helpers.append(f"""
/* Of Python's str.split() (of whitespace: str.isspace's, see P_space) of
 * p[0, n): the piece from i on, the whitespace before it skipped, its
 * bytes [*a, *b) (if last, the maxsplit-th piece: the rest, *b = n); false
 * if only whitespace is left (CPython's split_whitespace).  Serial (rule
 * 9): a step per byte (a space's bytes one step; a byte of another code
 * point never starts one). */
static bool {p}_wnext(const char *p, size_t n, size_t i, bool last, size_t *a, size_t *b)
{{
    size_t k;
    while (i < n && (k = {p}_space(p + i, n - i)) != 0)
        i += k;
    if (i == n)
        return false;
    *a = i;
    while (!last && i < n && {p}_space(p + i, n - i) == 0)
        i++;
    *b = last ? n : i;
    return true;
}}

/* The count of the pieces of Python's str.split(None, m) of v (at most m
 * split off if m is not negative; a string of whitespace none); of none,
 * undefined Jinja's error (the error flag, none).  Serial (rule 9): piece
 * by piece. */
static size_t {p}_nwsplit(struct {p}_out *o, struct {p}_v v, long m)
{{
    size_t c = 0, i = 0, a = 0, b = 0;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    while ({p}_wnext(v.p, v.n, i, m >= 0 && c == (unsigned long)m, &a, &b)) {{
        if (++c > 2147483647UL) {{  /* (a for's count: see the analysis) */
            o->err = true;
            return 0;
        }}
        i = b;
    }}
    return c;
}}
""")
    if "wsplit" in used:
        helpers.append(f"""
/* Python's str.split(None, m)[k] of v (see P_nwsplit): piece k (from the
 * end if k is negative), a view into v; out of range undefined; of none,
 * undefined Jinja's error (the error flag).  Serial (rule 9): counts the
 * pieces, then steps to piece k. */
static struct {p}_v {p}_wsplit(struct {p}_out *o, struct {p}_v v, long k, long m)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t c, at, j, i = 0, a = 0, b = 0;
    c = {p}_nwsplit(o, v, m);
    if (k >= 0 && (unsigned long)k < c)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) < c)
        at = c - 1 - (size_t)-(k + 1);
    else
        return u;
    for (j = 0; j <= at; j++) {{
        (void){p}_wnext(v.p, v.n, i, m >= 0 && j == (unsigned long)m, &a, &b);
        i = b;
    }}
    u.p = v.p + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if "wpiece" in used:
        helpers.append(f"""
/* The piece at or after c (of a string ending at e) of Python's
 * str.split() (see P_wnext; the rest if last): a view; c the start of the
 * string or the end of the piece before (P_nwsplit counts them). */
static struct {p}_v {p}_wpiece(const char *c, const char *e, bool last)
{{
    struct {p}_v u;
    size_t a = 0, b = 0;
    (void){p}_wnext(c, (size_t)(e - c), 0, last, &a, &b);
    u.p = c + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if "npart" in used:
        helpers.append(f"""
/* The count of the pieces of Python's str.partition, rpartition of v:
 * three; of none, undefined Jinja's error (the error flag, none). */
static size_t {p}_npart(struct {p}_out *o, struct {p}_v v)
{{
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    return 3;
}}
""")
    if "part" in used:
        helpers.append(f"""
/* Python's str.partition(s)[k] (last false), rpartition(s)[k] (last true)
 * of v (s[0, n), n > 0): before the first (last) occurrence of s, s, after
 * it; none found: v, "", "" (rpartition: "", "", v).  k from the end if
 * negative; out of range undefined; a view into v; of none, undefined
 * Jinja's error (the error flag).  Serial (rule 9): a scan for the first
 * (last) match, as str.find (rfind). */
static struct {p}_v {p}_part(struct {p}_out *o, struct {p}_v v, const char *s, size_t n, long k,
                             bool last)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t i, j, at = (size_t)-1, a, b;
    if (v.k != 2) {{
        o->err = true;
        return u;
    }}
    if (k < -3 || k > 2)
        return u;
    if (k < 0)
        k += 3;
    for (i = 0; i + n <= v.n; i++) {{
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            at = i;
            if (!last)
                break;
        }}
    }}
    if (at == (size_t)-1) {{
        a = 0;
        b = k == (last ? 2 : 0) ? v.n : 0;
    }} else if (k == 0) {{
        a = 0;
        b = at;
    }} else if (k == 1) {{
        a = at;
        b = at + n;
    }} else {{
        a = at + n;
        b = v.n;
    }}
    u.p = v.p + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if used & {"lines", "nlines", "lpiece", "lline"}:
        helpers.append(f"""
/* Of Python's str.splitlines: the line break at p[0, n) (n > 0): its
 * bytes, 0 if none (\\n, \\r, \\r\\n, \\v, \\f, \\x1c to \\x1e, U+0085,
 * U+2028, U+2029; UTF-8: a byte of another code point never starts one). */
static size_t {p}_lbrk(const char *p, size_t n)
{{
    unsigned char c = (unsigned char)p[0];
    if (c == '\\r')
        return n >= 2 && p[1] == '\\n' ? 2 : 1;
    if (c == '\\n' || c == 0x0b || c == 0x0c || (c >= 0x1c && c <= 0x1e))
        return 1;
    if (c == 0xc2 && n >= 2 && (unsigned char)p[1] == 0x85)
        return 2;
    if (c == 0xe2 && n >= 3 && (unsigned char)p[1] == 0x80
        && ((unsigned char)p[2] == 0xa8 || (unsigned char)p[2] == 0xa9))
        return 3;
    return 0;
}}

/* The line of p[0, n) from i (i < n) on: its end *b (past its break if
 * keep); the next line's start returned.  Serial (rule 9): a step per byte
 * up to the first break. */
static size_t {p}_lline(const char *p, size_t n, size_t i, bool keep, size_t *b)
{{
    size_t k = 0;
    while (i < n && (k = {p}_lbrk(p + i, n - i)) == 0)
        i++;
    *b = keep ? i + k : i;
    return i + k;
}}
""")
    if used & {"lines", "nlines", "lpiece"}:
        helpers.append(f"""
/* The count of the lines of Python's str.splitlines of v (none after the
 * last break, of "" none); of none, undefined Jinja's error (the error
 * flag, none).  Serial (rule 9): line by line. */
static size_t {p}_nlines(struct {p}_out *o, struct {p}_v v)
{{
    size_t c = 0, i = 0, b;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    while (i < v.n) {{
        i = {p}_lline(v.p, v.n, i, false, &b);
        if (++c > 2147483647UL) {{  /* (a for's count: see the analysis) */
            o->err = true;
            return 0;
        }}
    }}
    return c;
}}
""")
    if "lines" in used:
        helpers.append(f"""
/* Python's str.splitlines(keep)[k] of v (see P_nlines): line k (from the
 * end if k is negative), a view into v; out of range undefined; of none,
 * undefined Jinja's error (the error flag).  Serial (rule 9): counts the
 * lines, then steps to line k. */
static struct {p}_v {p}_lines(struct {p}_out *o, struct {p}_v v, long k, bool keep)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t c = {p}_nlines(o, v), at, j, i = 0, a = 0, b = 0;
    if (k >= 0 && (unsigned long)k < c)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) < c)
        at = c - 1 - (size_t)-(k + 1);
    else
        return u;
    for (j = 0; j <= at; j++) {{
        a = i;
        i = {p}_lline(v.p, v.n, i, keep, &b);
    }}
    u.p = v.p + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if "lpiece" in used:
        helpers.append(f"""
/* The line at c (of a string ending at e, c < e) of Python's
 * str.splitlines(keep): a view; c the start of the string or of a line
 * (P_lafter of the line before). */
static struct {p}_v {p}_lpiece(const char *c, const char *e, bool keep)
{{
    struct {p}_v u;
    size_t b = 0;
    (void){p}_lline(c, (size_t)(e - c), 0, keep, &b);
    u.p = c;
    u.n = b;
    u.k = 2;
    return u;
}}

/* The start of the line after the one ending at c (of a string ending at
 * e): past its break unless kept (keep: c itself). */
static const char *{p}_lafter(const char *c, const char *e, bool keep)
{{
    return keep || c == e ? c : c + {p}_lbrk(c, (size_t)(e - c));
}}
""")
    if "rwsplit" in used:
        helpers.append(f"""
/* Python's str.rsplit(None, m)[k] of v (see P_wsplit): split off from the
 * end, at most m pieces (every one if m is negative); with fewer than m + 1
 * pieces those of str.split(), else the last m pieces of str.split() and
 * before them the rest, up to the end of its piece before (its whitespace
 * before kept).  A view into v; out of range undefined; of none, undefined
 * Jinja's error (the error flag). */
static struct {p}_v {p}_rwsplit(struct {p}_out *o, struct {p}_v v, long k, long m)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t w = {p}_nwsplit(o, v, -1L), c, at;
    if (m < 0 || w <= (unsigned long)m)
        return {p}_wsplit(o, v, k, -1L);
    c = (size_t)m + 1;
    if (k >= 0 && (unsigned long)k < c)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) < c)
        at = c - 1 - (size_t)-(k + 1);
    else
        return u;
    if (at > 0)
        return {p}_wsplit(o, v, (long)(w - c + at), -1L);
    u = {p}_wsplit(o, v, (long)(w - c), -1L);
    u.n += (size_t)(u.p - v.p);
    u.p = v.p;
    return u;
}}
""")
    if "split" in used:
        helpers.append(f"""
/* Python's str.split(s, m)[k] of v (s[0, n), n > 0; at most m separators,
 * every one if m is negative): piece k (from the end if k is negative), a
 * view into v; out of range undefined; of none, undefined Jinja's error
 * (the error flag).  Serial (rule 9): counts the separators left to right
 * (not overlapping, up to m), then finds piece k's ends (the last: the
 * rest). */
static struct {p}_v {p}_split(struct {p}_out *o, struct {p}_v v, const char *s, size_t n,
                              long k, long m)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t i, j, next = 0, c = 0, cnt, at, a = 0, b = v.n;
    if (v.k != 2) {{
        o->err = true;
        return u;
    }}
    for (i = 0; i + n <= v.n && (m < 0 || c < (unsigned long)m); i++) {{
        if (i < next)
            continue;
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            c++;
            next = i + n;
        }}
    }}
    cnt = c;
    if (k >= 0 && (unsigned long)k <= c)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) <= c)
        at = c - (size_t)-(k + 1);
    else
        return u;
    for (i = 0, c = 0, next = 0; i + n <= v.n && c <= at; i++) {{
        if (i < next)
            continue;
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            if (c == at && at < cnt)
                b = i;
            c++;
            next = i + n;
            if (c == at)
                a = next;
        }}
    }}
    u.p = v.p + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if "rsplit" in used:
        helpers.append(f"""
/* Python's str.rsplit(s, m)[k] of v (s[0, n), n > 0; at most m separators,
 * every one if m is negative): the separators found right to left (not
 * overlapping, up to m), piece k between them (from the end if k is
 * negative; the first: the rest), a view into v; out of range undefined;
 * of none, undefined Jinja's error (the error flag).  Serial (rule 9):
 * counts the separators right to left, then finds piece k's ends. */
static struct {p}_v {p}_rsplit(struct {p}_out *o, struct {p}_v v, const char *s, size_t n,
                               long k, long m)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t e, j, prev = v.n, c = 0, cnt, at, a = 0, b = v.n;
    if (v.k != 2) {{
        o->err = true;
        return u;
    }}
    for (e = v.n; e >= n && (m < 0 || c < (unsigned long)m); e--) {{
        if (e > prev)
            continue;
        for (j = 0; j < n && v.p[e - n + j] == s[j]; j++)
            ;
        if (j == n) {{
            c++;
            prev = e - n;
        }}
    }}
    cnt = c;
    if (k >= 0 && (unsigned long)k <= c)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) <= c)
        at = c - (size_t)-(k + 1);
    else
        return u;
    /* (piece at: from the end of separator at, the (cnt - at + 1)-th from
     * the right, to the start of separator at + 1, the (cnt - at)-th) */
    for (e = v.n, c = 0, prev = v.n; e >= n && c < cnt && c <= cnt - at; e--) {{
        if (e > prev)
            continue;
        for (j = 0; j < n && v.p[e - n + j] == s[j]; j++)
            ;
        if (j == n) {{
            c++;
            prev = e - n;
            if (c == cnt - at)
                b = e - n;
            if (c == cnt - at + 1)
                a = e;
        }}
    }}
    u.p = v.p + a;
    u.n = b - a;
    u.k = 2;
    return u;
}}
""")
    if "affix" in used:
        helpers.append(f"""
/* Python's str.startswith (end false), endswith (end true) of v and the
 * string s[0, n) (UTF-8: bytes compare as code points); of none,
 * undefined Jinja's error (the error flag). */
static bool {p}_affix(struct {p}_out *o, struct {p}_v v, const char *s, size_t n, bool end)
{{
    size_t i, at;
    if (v.k != 2) {{
        o->err = true;
        return false;
    }}
    if (n > v.n)
        return false;
    at = end ? v.n - n : 0;
    for (i = 0; i < n; i++)
        if (v.p[at + i] != s[i])
            return false;
    return true;
}}
""")
    if "sfind" in used:
        helpers.append(f"""
/* Python's str.find (last false), rfind (last true) of v and the string
 * s[0, n): the index in code points of its first (last) occurrence, -1 if
 * none; index, rindex (must true): none Python's ValueError (the error
 * flag).  UTF-8: a byte match is a code point match.  Of none, undefined
 * Jinja's error (the error flag).  Serial (rule 9): a scan for the first
 * (last) match, then a count of the code points before it. */
static long {p}_sfind(struct {p}_out *o, struct {p}_v v, const char *s, size_t n, bool last,
                      bool must)
{{
    size_t i, j, at = (size_t)-1;
    long c = 0;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    for (i = 0; i + n <= v.n; i++) {{
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            at = i;
            if (!last)
                break;
        }}
    }}
    if (at == (size_t)-1) {{
        if (must)
            o->err = true;
        return -1;
    }}
    for (i = 0; i < at; i++)
        c += ((unsigned char)v.p[i] & 0xC0) != 0x80;
    return c;
}}
""")
    if used & {"sall", "scase", "wcount"}:
        helpers.append(f"""
/* The code point at s (before e) in *cp: its UTF-8 bytes (RFC 3629), 0 of a
 * byte not starting one (a continuation byte, a lead byte the end cuts off
 * or whose next bytes do not continue it, an overlong form, a surrogate's,
 * one beyond U+10FFFF). */
static size_t {p}_sdec(const unsigned char *s, const unsigned char *e, uint32_t *cp)
{{
    size_t m = *s < 0x80 ? 1 : *s >= 0xF8 ? 0 : *s >= 0xF0 ? 4 : *s >= 0xE0 ? 3
             : *s >= 0xC0 ? 2 : 0, i;
    if (m == 0 || m > (size_t)(e - s))
        return 0;
    *cp = m == 1 ? *s : *s & (0x7Fu >> m);
    for (i = 1; i < m; i++) {{
        if ((s[i] & 0xC0) != 0x80)
            return 0;
        *cp = *cp << 6 | (s[i] & 0x3Fu);
    }}
    if (*cp < (m == 1 ? 0u : m == 2 ? 0x80u : m == 3 ? 0x800u : 0x10000u)
        || (*cp >= 0xD800 && *cp <= 0xDFFF) || *cp > 0x10FFFF)
        return 0;
    return m;
}}

/* Code point cp in the ranges f[i]..l[i] (n > 0 of them, sorted): a
 * branchless binary search (rule 9: its trip count of n alone) for the
 * last f[i] <= cp. */
static bool {p}_inr(const uint32_t *f, const uint32_t *l, size_t n, uint32_t cp)
{{
    const uint32_t *a = f;
    size_t k;
    for (k = n; k > 1; k -= k / 2)
        a = a[k / 2] <= cp ? a + k / 2 : a;
    return *a <= cp && cp <= l[a - f];
}}
""")
    if "sall" in used:
        helpers.append(f"""
/* Python's str.isspace, isalpha, isdecimal, isdigit, isnumeric, isalnum,
 * isascii of v: each code point in the ranges f[i]..l[i] (n > 0 of them,
 * sorted), a byte not of a code point in none; of an empty string empty
 * (isascii's true, the others' false).  Of none, undefined Jinja's error
 * (the error flag).  Serial (rule 9): a step per code point, stopping at
 * the first not in. */
static bool {p}_sall(struct {p}_out *o, struct {p}_v v, const uint32_t *f, const uint32_t *l,
                     size_t n, bool empty)
{{
    const unsigned char *s = (const unsigned char *)v.p, *e = s + v.n;
    uint32_t cp = 0;
    size_t m;
    if (v.k != 2) {{
        o->err = true;
        return false;
    }}
    if (s == e)
        return empty;
    for (; s < e; s += m)
        if ((m = {p}_sdec(s, e, &cp)) == 0 || !{p}_inr(f, l, n, cp))
            return false;
    return true;
}}
""")
        for name in sorted(u[4:] for u in used if u.startswith("cls_")):
            ranges = ((0, 0x7F),) if name == "isascii" else class_data.CLASSES[name]
            firsts = ", ".join(f"0x{f:X}" for f, _ in ranges)
            lasts = ", ".join(f"0x{la:X}" for _, la in ranges)
            empty = "true" if name == "isascii" else "false"
            helpers.append(f"""
/* Python's str.{name} of v (P_sall; Unicode {class_data.UNICODE_VERSION}): its code
 * points, ranges f[i]..l[i]. */
static bool {p}_cls_{name}(struct {p}_out *o, struct {p}_v v)
{{
    static const uint32_t f[{len(ranges)}] = {{{firsts}}};
    static const uint32_t l[{len(ranges)}] = {{{lasts}}};
    return {p}_sall(o, v, f, l, {len(ranges)}, {empty});
}}
""")
    if "wcount" in used:
        ranges = _merged([*class_data.CLASSES["isalnum"], (0x5F, 0x5F)])
        firsts = ", ".join(f"0x{f:X}" for f, _ in ranges)
        lasts = ", ".join(f"0x{la:X}" for _, la in ranges)
        helpers.append(f"""
/* Jinja's wordcount of v: the count of Python's \\w+ runs in it (\\w:
 * str.isalnum's code points and "_", Unicode {class_data.UNICODE_VERSION}: ranges
 * f[i]..l[i]; a byte not of a code point not one).  v Jinja's string of the
 * operand (see emit: none "None", undefined ""); a v not a string only an
 * error passed through (the error flag); a count beyond 2^31 - 1 the C's
 * error.
 * Serial (rule 9): a step per code point. */
static long {p}_wcount(struct {p}_out *o, struct {p}_v v)
{{
    static const uint32_t f[{len(ranges)}] = {{{firsts}}};
    static const uint32_t l[{len(ranges)}] = {{{lasts}}};
    const unsigned char *s = (const unsigned char *)v.p, *e = s + v.n;
    uint32_t cp = 0;
    size_t m;
    long c = 0;
    bool in = false, w;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    for (; s < e; s += m ? m : 1) {{
        m = {p}_sdec(s, e, &cp);
        w = m != 0 && {p}_inr(f, l, {len(ranges)}, cp);
        if (w && !in) {{
            if (c == 0x7FFFFFFF) {{
                o->err = true;
                return 0;
            }}
            c++;
        }}
        in = w;
    }}
    return c;
}}
""")
    if "scase" in used:
        tabs = []
        for name in ("lower", "upper", "title"):
            ranges = class_data.CASES[name]
            firsts = ", ".join(f"0x{f:X}" for f, _ in ranges)
            lasts = ", ".join(f"0x{la:X}" for _, la in ranges)
            tabs.append(f"    static const uint32_t {name[0]}f[{len(ranges)}] = {{{firsts}}};\n"
                        f"    static const uint32_t {name[0]}l[{len(ranges)}] = {{{lasts}}};\n")
        n = {name[0]: len(class_data.CASES[name]) for name in ("lower", "upper", "title")}
        helpers.append(f"""
/* The case class of code point cp (Unicode {class_data.UNICODE_VERSION}, ranges): 1
 * Lowercase, 2 Uppercase, 3 titlecase (Lt), 0 none. */
static int {p}_cpcase(uint32_t cp)
{{
{"".join(tabs)}    return {p}_inr(lf, ll, {n["l"]}, cp) ? 1 : {p}_inr(uf, ul, {n["u"]}, cp) ? 2
         : {p}_inr(tf, tl, {n["t"]}, cp) ? 3 : 0;
}}

/* Python's str.islower (mode 1), isupper (2), istitle (0) of v (CPython's
 * unicode_islower / isupper / istitle): islower, isupper a cased code
 * point and none of another case; istitle a cased one, an upper or title
 * one only after one not cased, a lower one only after a cased one.  A
 * byte not of a code point not cased.  Of none, undefined Jinja's error
 * (the error flag).  Serial (rule 9): a step per code point, its test by
 * the one before it. */
static bool {p}_scase(struct {p}_out *o, struct {p}_v v, int mode)
{{
    const unsigned char *s = (const unsigned char *)v.p, *e = s + v.n;
    uint32_t cp = 0;
    size_t m;
    int k;
    bool cased = false, prev = false;
    if (v.k != 2) {{
        o->err = true;
        return false;
    }}
    for (; s < e; s += m ? m : 1) {{
        m = {p}_sdec(s, e, &cp);
        k = m ? {p}_cpcase(cp) : 0;
        if (mode != 0) {{
            if (k != 0 && k != mode)
                return false;
            cased = cased || k == mode;
        }} else if (k >= 2) {{
            if (prev)
                return false;
            prev = cased = true;
        }} else if (k == 1) {{
            if (!prev)
                return false;
            prev = cased = true;
        }} else {{
            prev = false;
        }}
    }}
    return cased;
}}
""")
    if "rmfix" in used:
        helpers.append(f"""
/* Python's str.removeprefix (end false), removesuffix (end true) of v and
 * the string s[0, n): v without it if v starts (ends) with it, else v
 * (UTF-8: bytes compare as code points); of none, undefined Jinja's error
 * (the error flag). */
static struct {p}_v {p}_rmfix(struct {p}_out *o, struct {p}_v v, const char *s, size_t n,
                              bool end)
{{
    static const struct {p}_v empty = {{"", 0, 2}};
    size_t i, at;
    if (v.k != 2) {{
        o->err = true;
        return empty;
    }}
    if (n > v.n)
        return v;
    at = end ? v.n - n : 0;
    for (i = 0; i < n; i++)
        if (v.p[at + i] != s[i])
            return v;
    if (!end)
        v.p += n;
    v.n -= n;
    return v;
}}
""")
    if "mstr" in used:
        helpers.append(f"""
/* The string v, the object of a str method; of none, undefined Jinja's
 * error (the error flag), "" for the method. */
static struct {p}_v {p}_mstr(struct {p}_out *o, struct {p}_v v)
{{
    static const struct {p}_v empty = {{"", 0, 2}};
    if (v.k == 2)
        return v;
    o->err = true;
    return empty;
}}
""")
    if "scount" in used:
        helpers.append(f"""
/* Python's str.count of v and the string s[0, n): its non-overlapping
 * occurrences, left to right (UTF-8: a byte match is a code point match,
 * no character starts inside another); of an empty s the code points + 1;
 * of none, undefined Jinja's error (the error flag).  Serial (rule 9):
 * the next match starts after the previous one. */
static long {p}_scount(struct {p}_out *o, struct {p}_v v, const char *s, size_t n)
{{
    size_t i, j;
    long c = 0;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    if (n == 0) {{
        for (i = 0; i < v.n; i++)
            c += ((unsigned char)v.p[i] & 0xC0) != 0x80;
        return c + 1;
    }}
    for (i = 0; i + n <= v.n;) {{
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            c++;
            i += n;
        }} else
            i++;
    }}
    return c;
}}
""")
    if "true_cat" in used:
        helpers.append(f"""
/* The truth value of a string of parts a[0, n): a string, one part not
 * empty.  Serial (rule 9): a scan for the first part not empty. */
static bool {p}_true_cat(const struct {p}_v *a, size_t n)
{{
    size_t i;
    if (a[0].k != 2)
        return false;
    for (i = 0; i < n; i++)
        if (a[i].n != 0)
            return true;
    return false;
}}
""")
    if "field" in used:
        helpers.append(f"""
/* Field f of message m; of a message out of range (undefined in Jinja,
 * whose fields raise an error) the error flag, the render fails. */
static struct {p}_v {p}_field(const struct {p}_chat *st, struct {p}_out *o,
                              size_t m, int f)
{{
    struct {p}_v v = {{0, 0, 0}};
    if (m >= st->n) {{
        o->err = true;
        return v;
    }}
    v.p = st->text + st->msgs[m].off[f];
    v.n = st->msgs[m].len[f];
    v.k = st->msgs[m].kind[f];
    return v;
}}
""")
    if "nofield" in used:
        helpers.append(f"""
/* A field the C API does not set (undefined) of message m; of a message
 * out of range the error flag, as {p}_field. */
static struct {p}_v {p}_nofield(const struct {p}_chat *st, struct {p}_out *o, size_t m)
{{
    struct {p}_v v = {{0, 0, 0}};
    if (m >= st->n)
        o->err = true;
    return v;
}}
""")
    if "put_json" in used:
        helpers.append(f"""
/* transformers' tojson (json.dumps, ensure_ascii false) of a string of
 * parts v[0, n): quoted, " \\\\ and the control characters escaped
 * (Python's escapes, else \\\\u00xx); of none null; of undefined Jinja's
 * error (the error flag).  Serial (rule 9): per part, the bytes between two
 * escapes are written at once. */
static void {p}_put_json(struct {p}_out *o, const struct {p}_v *v, size_t n)
{{
    static const char hex[] = "0123456789abcdef";
    char e[6] = {{'\\\\', 'u', '0', '0', 0, 0}};
    size_t i, k, s;
    unsigned char c;
    if (v[0].k != 2) {{
        if (v[0].k == 1)
            {p}_put(o, "null", 4);
        else
            o->err = true;
        return;
    }}
    {p}_put(o, "\\"", 1);
    for (k = 0; k < n; k++) {{
        for (i = s = 0; i < v[k].n; i++) {{
            c = (unsigned char)v[k].p[i];
            if (c >= 0x20 && c != '"' && c != '\\\\')
                continue;
            {p}_put(o, v[k].p + s, i - s);
            s = i + 1;
            e[1] = c == '"' ? '"' : c == '\\\\' ? '\\\\' : c == '\\n' ? 'n' : c == '\\r' ? 'r'
                 : c == '\\t' ? 't' : c == '\\b' ? 'b' : c == '\\f' ? 'f' : 'u';
            e[4] = hex[c >> 4];
            e[5] = hex[c & 15];
            {p}_put(o, e, e[1] == 'u' ? 6 : 2);
        }}
        {p}_put(o, v[k].p + s, v[k].n - s);
    }}
    {p}_put(o, "\\"", 1);
}}
""")
    if "noattr" in used:
        helpers.append(f"""
/* An attribute a string (none) lacks: undefined; of undefined Jinja's
 * error (the error flag). */
static struct {p}_v {p}_noattr(struct {p}_out *o, struct {p}_v v)
{{
    struct {p}_v u = {{0, 0, 0}};
    if (v.k == 0)
        o->err = true;
    return u;
}}
""")
    if "slice" in used:
        helpers.append(f"""
/* Jinja's v[a:b] of a string: its code points a to b (UTF-8; Python's
 * slice: a bound negative from the end, clamped to the string; absent (ha,
 * hb 0) its end); of none, undefined (Python's error) the error flag.
 * Serial (rule 9): counts the lead bytes up to them. */
static size_t {p}_bound(long x, size_t n)
{{
    if (x < 0)
        return (unsigned long)-(x + 1) < n ? n - 1 - (size_t)-(x + 1) : 0;
    return (unsigned long)x < n ? (size_t)x : n;
}}

static struct {p}_v {p}_slice(struct {p}_out *o, struct {p}_v v, long a, int ha, long b,
                             int hb)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t i, k, n = 0, s, e, bs, be;
    if (v.k != 2) {{
        o->err = true;
        return u;
    }}
    for (i = 0; i < v.n; i++)
        n += ((unsigned char)v.p[i] & 0xC0) != 0x80;
    s = ha ? {p}_bound(a, n) : 0;
    e = hb ? {p}_bound(b, n) : n;
    u.p = v.p;
    u.k = 2;
    if (e <= s)
        return u;
    bs = be = v.n;
    for (i = 0, k = 0; i < v.n; i++)
        if (((unsigned char)v.p[i] & 0xC0) != 0x80) {{
            if (k == s)
                bs = i;
            if (k == e) {{
                be = i;
                break;
            }}
            k++;
        }}
    u.p = v.p + bs;
    u.n = be - bs;
    return u;
}}
""")
    if "toint" in used:
        spaces, digits = num_data.SPACES, num_data.ZEROS
        helpers.append(f"""
/* The character at *s (before e), *s past it, as Python's int and float
 * see it: ASCII as is, a space ' ', a decimal digit its ASCII digit, any
 * other '?' (UTF-8, RFC 3629: a byte not of a code point, of an overlong
 * form, of a surrogate's, of one beyond U+10FFFF alone; Unicode
 * {num_data.UNICODE_VERSION}). */
static char {p}_numch(const char **s, const char *e)
{{
    static const uint32_t sp[{len(spaces)}] = {{{", ".join(map(hex, spaces))}}};
    static const uint32_t d0[{len(digits)}] = {{{", ".join(map(hex, digits))}}};
    unsigned char c = (unsigned char)**s;
    uint32_t cp;
    const uint32_t *a;
    size_t k;
    int n, i;
    (*s)++;
    if (c < 0x80)
        return (char)c;
    n = c >= 0xF8 ? 1 : c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    if (n == 1 || n - 1 > e - *s)
        return '?';
    cp = c & (0x7Fu >> n);
    for (i = 1; i < n; i++) {{
        if (((unsigned char)(*s)[i - 1] & 0xC0) != 0x80)
            return '?';
        cp = cp << 6 | ((unsigned char)(*s)[i - 1] & 0x3F);
    }}
    if (cp < (n == 2 ? 0x80u : n == 3 ? 0x800u : 0x10000u) || (cp >= 0xD800 && cp <= 0xDFFF)
        || cp > 0x10FFFF)
        return '?';
    *s += n - 1;
    /* Branchless binary searches (rule 9): the last entry <= cp. */
    a = sp;
    for (k = {len(spaces)}; k > 1; k -= k / 2)
        a = a[k / 2] <= cp ? a + k / 2 : a;
    if (*a == cp)
        return ' ';
    a = d0;
    for (k = {len(digits)}; k > 1; k -= k / 2)
        a = a[k / 2] <= cp ? a + k / 2 : a;
    if (cp >= *a && cp - *a < 10)
        return (char)('0' + (cp - *a));
    return '?';
}}

/* Jinja's int of string v: Python's int of it, else of its float, else
 * the default d (of none d).  The error flag where that is not an int of
 * 32 bits ([-2^31 + 1, 2^31 - 1]; Python's are unbounded) and where the
 * float's rounding decides it (more than 15 significant digits and an
 * integer within 10^-6 above; the value about 1e308, the largest
 * float's).  Serial (rule 9): a scan for the syntax, one for the
 * digits. */
static long {p}_toint(struct {p}_out *o, struct {p}_v v, long d)
{{
    const char *s = v.p, *e = v.p + v.n, *t, *u, *m, *me;
    long k = 0, nd = 0, lead = -1, last = 0, x = 0, kk, i;
    int neg = 0, dot = 0, prev = 0, nines = 0, fl = 0;
    unsigned long n = 0;
    char c;
    if (v.k != 2) {{
        if (v.k != 1) {{
            o->err = true;
            return 0;
        }}
        return d;
    }}
    for (; s < e; s = t) {{  /* white space */
        t = s;
        c = {p}_numch(&t, e);
        if (c != ' ' && (c < '\\t' || c > '\\r'))
            break;
    }}
    if (s < e) {{
        t = s;
        c = {p}_numch(&t, e);
        if (c == '+' || c == '-') {{
            neg = c == '-';
            s = t;
        }}
    }}
    /* The digits (a _ between two), a . once; then e, a sign, digits. */
    for (m = s; s < e; s = t) {{
        t = s;
        c = {p}_numch(&t, e);
        if (c >= '0' && c <= '9') {{
            if (c != '0') {{
                if (lead < 0)
                    lead = nd;
                last = nd;
            }}
            k += !dot;
            nd++;
            prev = 1;
            continue;
        }}
        u = t;
        if (c == '_' && prev && t < e && (c = {p}_numch(&u, e)) >= '0' && c <= '9')
            prev = 0;
        else if (c == '.' && !dot)
            dot = 1, prev = 0;
        else
            break;
    }}
    me = s;
    if (nd == 0)
        return d;
    t = s;
    if (s < e && ((c = {p}_numch(&t, e)) == 'e' || c == 'E')) {{
        int eneg = 0;
        s = t;
        if (s < e && ((c = {p}_numch(&t, e)) == '+' || c == '-')) {{
            eneg = c == '-';
            s = t;
        }}
        t = s;
        if (s == e || (c = {p}_numch(&t, e)) < '0' || c > '9')
            return d;
        for (prev = 0; s < e; s = t) {{
            t = s;
            c = {p}_numch(&t, e);
            if (c >= '0' && c <= '9') {{
                if (x < 1000L)  /* (beyond: see below) */
                    x = x * 10 + (c - '0');
                prev = 1;
                continue;
            }}
            u = t;
            if (c == '_' && prev && t < e && (c = {p}_numch(&u, e)) >= '0' && c <= '9')
                prev = 0;
            else
                break;
        }}
        /* Saturated, against at most 500 digits: 0 or inf, all the same. */
        if (x >= 1000L && nd > 500) {{
            o->err = true;
            return 0;
        }}
        fl = 1;
        if (eneg)
            x = -x;
    }}
    for (; s < e; s = t) {{  /* white space */
        t = s;
        c = {p}_numch(&t, e);
        if (c != ' ' && (c < '\\t' || c > '\\r'))
            break;
    }}
    if (s != e)  /* not a number: the default */
        return d;
    if (lead < 0)  /* all zeros */
        return 0;
    kk = k + x;  /* the digits [lead, kk) the integer part */
    if (kk - lead > 309 && (fl || dot))  /* a float of 1e309 and more: inf, the default */
        return d;
    if (kk - lead > 10) {{  /* (a float about 1e308: inf or not) */
        o->err = true;
        return 0;
    }}
    for (i = 0; m < me;) {{
        c = {p}_numch(&m, me);
        if (c < '0' || c > '9')
            continue;
        if (i >= lead && i < kk) {{
            if (n > 214748364UL || (n == 214748364UL && c > '7')) {{
                o->err = true;
                return 0;
            }}
            n = n * 10 + (unsigned long)(c - '0');
        }} else if (i >= kk && i < kk + 6) {{
            nines += c == '9';
        }}
        i++;
    }}
    for (; i < kk; i++) {{  /* the exponent's zeros */
        if (n > 214748364UL) {{
            o->err = true;
            return 0;
        }}
        n *= 10;
    }}
    if (last - lead + 1 > 15 && nines == 6) {{  /* float's rounding: maybe n + 1 */
        o->err = true;
        return 0;
    }}
    return neg ? -(long)n : (long)n;
}}
""")
    if "chars" in used:
        helpers.append(f"""
/* A for over string v, its length: its count of code points (UTF-8; else
 * as many as {p}_char1 steps: the first byte and every lead byte after
 * it); of undefined 0, of none (not iterable) and beyond 2^31 - 1 (loop's
 * ints) the error flag.  Serial (rule 9): counts the lead bytes. */
static size_t {p}_chars(struct {p}_out *o, struct {p}_v v)
{{
    size_t i, n;
    if (v.k != 2) {{
        if (v.k == 1)
            o->err = true;
        return 0;
    }}
    n = v.n > 0;
    for (i = 1; i < v.n; i++)
        n += ((unsigned char)v.p[i] & 0xC0) != 0x80;
    if (n > 2147483647UL) {{
        o->err = true;
        return 0;
    }}
    return n;
}}
""")
    if "char1" in used:
        helpers.append(f"""
/* The character at c (before end): its lead byte and continuation bytes. */
static struct {p}_v {p}_char1(const char *c, const char *end)
{{
    struct {p}_v u;
    const char *e = c + 1;
    while (e < end && ((unsigned char)*e & 0xC0) == 0x80)
        e++;
    u.p = c;
    u.n = (size_t)(e - c);
    u.k = 2;
    return u;
}}
""")
    if "char" in used:
        helpers.append(f"""
/* Jinja's v[k] of a string: its code point k (UTF-8; from the end if k is
 * negative); out of range, of none undefined; of undefined the error
 * flag.  Serial (rule 9): counts the lead bytes up to it. */
static struct {p}_v {p}_char(struct {p}_out *o, struct {p}_v v, long k)
{{
    struct {p}_v u = {{0, 0, 0}};
    size_t i, s, n = 0, at;
    if (v.k != 2) {{
        if (v.k == 0)
            o->err = true;
        return u;
    }}
    for (i = 0; i < v.n; i++)
        n += ((unsigned char)v.p[i] & 0xC0) != 0x80;
    if (k >= 0 && (unsigned long)k < n)
        at = (size_t)k;
    else if (k < 0 && (unsigned long)-(k + 1) < n)
        at = n - 1 - (size_t)-(k + 1);
    else
        return u;
    for (i = 0, n = 0;; i++)
        if (((unsigned char)v.p[i] & 0xC0) != 0x80 && n++ == at)
            break;
    for (s = i++; i < v.n && ((unsigned char)v.p[i] & 0xC0) == 0x80; i++)
        ;
    u.p = v.p + s;
    u.n = i - s;
    u.k = 2;
    return u;
}}
""")
    if "fchar" in used:  # (after char)
        helpers.append(f"""
/* Jinja's v | first (k 0), v | last (k -1) of a string: its code point
 * k; of an empty string, of undefined undefined; of none the error flag
 * (Python's iter, reversed of None). */
static struct {p}_v {p}_fchar(struct {p}_out *o, struct {p}_v v, long k)
{{
    struct {p}_v u = {{0, 0, 0}};
    if (v.k != 2) {{
        if (v.k == 1)
            o->err = true;
        return u;
    }}
    return {p}_char(o, v, k);
}}
""")
    if "msg_eq" in used:
        helpers.append(f"""
/* Python's a == b of messages (dicts; st->n: undefined, equal only to
 * undefined): the same one equal; differing in a field the template reads
 * (set or not, a string) not equal; else not translated (a field the C
 * API drops, a JSON field's value: the error flag). */
static bool {p}_msg_eq(const struct {p}_chat *st, struct {p}_out *o, size_t a, size_t b)
{{
    const struct {p}_chat_msg *x, *y;
    size_t f, i;
    if (a == b)
        return true;
    if (a >= st->n || b >= st->n)
        return false;
    x = &st->msgs[a];
    y = &st->msgs[b];
    for (f = 0; f < sizeof x->kind; f++) {{
        if (x->kind[f] != y->kind[f] || (x->kind[f] == 2 && x->len[f] != y->len[f]))
            return false;
        for (i = 0; x->kind[f] == 2 && i < x->len[f]; i++)
            if (st->text[x->off[f] + i] != st->text[y->off[f] + i])
                return false;
    }}
    o->err = true;
    return false;
}}
""")
    if "has" in used:
        helpers.append(f"""
/* Python's key in a message (a dict): its field f set; of a message out
 * of range (undefined: no items) false. */
static bool {p}_has(const struct {p}_chat *st, size_t m, int f)
{{
    return m < st->n && st->msgs[m].kind[f] != 0;
}}
""")
    if "in" in used:
        helpers.append(f"""
/* Python's a in b of strings of parts (a[0, na), b[0, nb)): a substring
 * of b.  Of b undefined (no items) false; of a or b none, of a undefined
 * Jinja's error (the error flag).  Serial (rule 9): from each start (part
 * i, byte x) of b, cursors walk a's and b's parts at their own pace. */
static bool {p}_in(struct {p}_out *o, const struct {p}_v *a, size_t na,
                   const struct {p}_v *b, size_t nb)
{{
    size_t i = 0, x = 0, j, y, k, z;
    if (b[0].k == 0)
        return false;
    if (a[0].k != 2 || b[0].k != 2) {{
        o->err = true;
        return false;
    }}
    for (;;) {{
        j = i;
        y = x;
        k = 0;
        z = 0;
        for (;;) {{
            while (k < na && z == a[k].n) {{
                k++;
                z = 0;
            }}
            while (j < nb && y == b[j].n) {{
                j++;
                y = 0;
            }}
            if (k == na)
                return true;
            if (j == nb)  /* b ends first: no later start has room */
                return false;
            if (a[k].p[z] != b[j].p[y])
                break;
            z++;
            y++;
        }}
        x++;
        while (i < nb && x >= b[i].n) {{
            i++;
            x = 0;
        }}
        if (i == nb)
            return false;
    }}
}}
""")
    if "s" in used:
        helpers.append(f"""
/* v, a string operand of +: else Jinja's error (the error flag) and "". */
static struct {p}_v {p}_s(struct {p}_out *o, struct {p}_v v)
{{
    static const struct {p}_v empty = {{"", 0, 2}};
    if (v.k != 2) {{
        o->err = true;
        return empty;
    }}
    return v;
}}
""")
    if "cat" in used:
        helpers.append(f"""
/* Set the parts dst[0, n) of a variable: src[0, k) (k <= n), the rest
 * empty. */
static void {p}_cat(struct {p}_v *dst, size_t n, const struct {p}_v *src, size_t k)
{{
    static const struct {p}_v empty = {{0, 0, 0}};
    size_t i;
    for (i = 0; i < n; i++)
        dst[i] = i < k ? src[i] : empty;
}}
""")
    if "eq_cat" in used:
        helpers.append(f"""
/* Python's == of two strings of parts (a[0, na), b[0, nb)): the kinds of
 * their first parts unless both are strings, else their bytes.  Serial
 * (rule 9): two cursors walk both part lists at their own pace. */
static bool {p}_eq_cat(const struct {p}_v *a, size_t na, const struct {p}_v *b, size_t nb)
{{
    size_t i = 0, j = 0, x = 0, y = 0;
    if (a[0].k != 2 || b[0].k != 2)
        return a[0].k == b[0].k;
    for (;;) {{
        while (i < na && x == a[i].n) {{
            i++;
            x = 0;
        }}
        while (j < nb && y == b[j].n) {{
            j++;
            y = 0;
        }}
        if (i == na || j == nb)
            return i == na && j == nb;
        if (a[i].p[x] != b[j].p[y])
            return false;
        x++;
        y++;
    }}
}}
""")
    if used & {"eq_acc", "true_acc", "seg", "put_segs", "in_acc", "eq_segs", "segs_str"}:
        helpers.append(f"""
/* A segment of a growing string: parts a[0, n); or (a NULL) the columns
 * c[0, n) of every message (r: from the last one down, of a reversed for). */
struct {p}_seg {{
    const struct {p}_v *a;
    size_t n;
    const int *c;
    int r;
}};
""")
    if "clear_cols" in used:
        helpers.append(f"""
/* A growing string set again in a loop: its columns c[0, nc) of the
 * messages [from, to) empty strings (not undefined, see in_acc). */
static void {p}_clear_cols(struct {p}_chat *st, size_t from, size_t to, size_t nc,
                           const int *c)
{{
    size_t j, k;
    for (j = from; j < to; j++)
        for (k = 0; k < nc; k++)
            st->msgs[j].r[c[k]] = (struct {p}_v){{"", 0, 2}};
}}
""")
    if "true_acc" in used:
        cols = """
        for (m = 0; m < st->n; m++)
            for (k = 0; k < s[i].n; k++)
                if (st->msgs[m].r[s[i].c[k]].n != 0)
                    return true;""" if slots else """
        (void)st;  /* (no loop appends) */"""
        helpers.append(f"""
/* The truth value of a growing string (its segments s[0, ns)): one part
 * not empty.  Serial (rule 9): a scan for the first part not empty. */
static bool {p}_true_acc(const struct {p}_chat *st, const struct {p}_seg *s, size_t ns)
{{
    size_t i, k{", m" if slots else ""};
    for (i = 0; i < ns; i++) {{
        if (s[i].a != 0) {{
            for (k = 0; k < s[i].n; k++)
                if (s[i].a[k].n != 0)
                    return true;
            continue;
        }}{cols}
    }}
    return false;
}}
""")
    if used & {"in_acc", "eq_segs", "segs_str"}:
        cols = """
        m = t / s[i].n;
        return st->msgs[s[i].r ? st->n - 1 - m : m].r[s[i].c[t % s[i].n]];""" if slots else """
        (void)st;  /* (no loop appends) */"""
        helpers.append(f"""
/* The number of parts of the segments s[0, ns) (of a loop's: its columns
 * of every message). */
static size_t {p}_seg_n(const struct {p}_chat *st, const struct {p}_seg *s, size_t ns)
{{
    size_t i, n = 0;
    for (i = 0; i < ns; i++)
        n += s[i].a != 0 ? s[i].n : st->n * s[i].n;
    return n;
}}

/* Part t (< {p}_seg_n) of the segments s[0, ns). */
static struct {p}_v {p}_seg_v(const struct {p}_chat *st, const struct {p}_seg *s, size_t ns,
                              size_t t)
{{
    static const struct {p}_v none = {{0, 0, 0}};
    size_t i{", m" if slots else ""};
    for (i = 0; i < ns; i++) {{
        if (s[i].a != 0) {{
            if (t < s[i].n)
                return s[i].a[t];
            t -= s[i].n;
            continue;
        }}
        if (t >= st->n * s[i].n) {{
            t -= st->n * s[i].n;
            continue;
        }}{cols}
    }}
    return none;  /* (not reached: t < {p}_seg_n) */
}}
""")
    if "eq_segs" in used:
        helpers.append(f"""
/* Python's == of the strings of segments a[0, na), b[0, nb) (their parts
 * through {p}_seg_v).  Serial (rule 9): a cursor through each (part,
 * byte), compared byte by byte. */
static bool {p}_eq_segs(const struct {p}_chat *st, const struct {p}_seg *a, size_t na,
                        const struct {p}_seg *b, size_t nb)
{{
    size_t pa = {p}_seg_n(st, a, na), pb = {p}_seg_n(st, b, nb);
    size_t i = 0, x = 0, j = 0, y = 0;
    struct {p}_v u = {{0, 0, 0}}, v = {{0, 0, 0}};
    if (pa != 0)
        u = {p}_seg_v(st, a, na, 0);
    if (pb != 0)
        v = {p}_seg_v(st, b, nb, 0);
    for (;;) {{
        while (i < pa && x == u.n) {{
            x = 0;
            if (++i < pa)
                u = {p}_seg_v(st, a, na, i);
        }}
        while (j < pb && y == v.n) {{
            y = 0;
            if (++j < pb)
                v = {p}_seg_v(st, b, nb, j);
        }}
        if (i == pa || j == pb)
            return i == pa && j == pb;
        if (u.p[x] != v.p[y])
            return false;
        x++;
        y++;
    }}
}}
""")
    if "in_acc" in used:
        helpers.append(f"""
/* Python's a in b of the strings of segments a[0, na), b[0, nb) (see
 * {p}_in; their parts through {p}_seg_v).  Serial (rule 9): as {p}_in. */
static bool {p}_in_acc(struct {p}_out *o, const struct {p}_chat *st,
                       const struct {p}_seg *a, size_t na, const struct {p}_seg *b, size_t nb)
{{
    size_t pa = {p}_seg_n(st, a, na), pb = {p}_seg_n(st, b, nb);
    size_t i = 0, x = 0, j, y, k, z;
    struct {p}_v u, v;
    if (pb != 0 && {p}_seg_v(st, b, nb, 0).k == 0)
        return false;
    if ((pa != 0 && {p}_seg_v(st, a, na, 0).k != 2)
            || (pb != 0 && {p}_seg_v(st, b, nb, 0).k != 2)) {{
        o->err = true;
        return false;
    }}
    for (;;) {{
        j = i;
        y = x;
        k = 0;
        z = 0;
        for (;;) {{
            while (k < pa && z == {p}_seg_v(st, a, na, k).n) {{
                k++;
                z = 0;
            }}
            while (j < pb && y == {p}_seg_v(st, b, nb, j).n) {{
                j++;
                y = 0;
            }}
            if (k == pa)
                return true;
            if (j == pb)  /* b ends first: no later start has room */
                return false;
            u = {p}_seg_v(st, a, na, k);
            v = {p}_seg_v(st, b, nb, j);
            if (u.p[z] != v.p[y])
                break;
            z++;
            y++;
        }}
        x++;
        while (i < pb && x >= {p}_seg_v(st, b, nb, i).n) {{
            i++;
            x = 0;
        }}
        if (i == pb)
            return false;
    }}
}}
""")
    if "put_segs" in used:
        cols = """
        for (m = 0; m < st->n; m++)
            for (k = 0; k < s[i].n; k++)
                {p}_put_v(o, st->msgs[s[i].r ? st->n - 1 - m : m].r[s[i].c[k]]);""".replace(
            "{p}", p) if slots else """
        (void)st;  /* (no loop appends) */"""
        helpers.append(f"""
/* Append the string of segments s[0, ns) (see {p}_seg). */
static void {p}_put_segs(struct {p}_out *o, const struct {p}_chat *st,
                         const struct {p}_seg *s, size_t ns)
{{
    size_t i, k{", m" if slots else ""};
    for (i = 0; i < ns; i++) {{
        if (s[i].a != 0) {{
            for (k = 0; k < s[i].n; k++)
                {p}_put_v(o, s[i].a[k]);
            continue;
        }}{cols}
    }}
}}
""")
    if "eq_acc" in used:
        # Of a loop's segment: the columns c[0, n) of every message.
        cols = f"""
        for (m = 0; m < st->n; m++)
            for (k = 0; k < s[i].n; k++)
                if (!{p}_feed(b, nb, &j, &y, st->msgs[s[i].r ? st->n - 1 - m : m].r[s[i].c[k]]))
                    return false;""" if slots else """
        (void)st;  /* (no loop appends) */"""
        helpers.append(f"""
/* Compare part v to the string of parts b[0, nb) at the cursor (part j,
 * byte y), the cursor moved past it: false at a difference.  Serial
 * (rule 9): a cursor through both. */
static bool {p}_feed(const struct {p}_v *b, size_t nb, size_t *j, size_t *y, struct {p}_v v)
{{
    size_t x;
    for (x = 0; x < v.n; x++) {{
        while (*j < nb && *y == b[*j].n) {{
            ++*j;
            *y = 0;
        }}
        if (*j == nb || b[*j].p[*y] != v.p[x])
            return false;
        ++*y;
    }}
    return true;
}}

/* Python's == of a growing string (its segments s[0, ns), in order) and a
 * string of parts b[0, nb) (not a string: false).  Serial (rule 9): its
 * parts in order against one cursor; a loop's columns of every message,
 * as its output (in the loop: per message). */
static bool {p}_eq_acc(const struct {p}_chat *st, const struct {p}_seg *s, size_t ns,
                       const struct {p}_v *b, size_t nb)
{{
    size_t i, k, j = 0, y = 0{", m" if slots else ""};
    if (b[0].k != 2)
        return false;
    for (i = 0; i < ns; i++) {{
        if (s[i].a != 0) {{
            for (k = 0; k < s[i].n; k++)
                if (!{p}_feed(b, nb, &j, &y, s[i].a[k]))
                    return false;
            continue;
        }}{cols}
    }}
    while (j < nb && y == b[j].n) {{
        j++;
        y = 0;
    }}
    return j == nb;
}}
""")
    if "date" in used:
        helpers.append(f"""
/* strftime_now(f): the date *d* formatted as Python's strftime (glibc's:
 * %Y unpadded) into buf (long enough: see the translation), f's
 * conversions %Y %y %m %d %e %j %b %B %a %A %% only.  No date (NULL) or no
 * valid one (year 1..9999): Jinja's error (the error flag). */
static struct {p}_v {p}_date(struct {p}_out *o, const struct {p}_date *d, const char *f,
                             char *buf)
{{
    static const char *const month[12] = {{"January", "February", "March", "April",
        "May", "June", "July", "August", "September", "October", "November",
        "December"}};
    static const char *const day[7] = {{"Sunday", "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday"}};
    static const int before[12] = {{0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304,
        334}};
    static const int shift[12] = {{0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4}};
    struct {p}_v v;
    long y, m, dd, leap, w, val, width;
    size_t n = 0, k, len;
    const char *s;
    char pad, digits[4];
    int i;
    v.p = buf;
    v.n = 0;
    v.k = 2;
    if (!d || d->year < 1 || d->year > 9999 || d->month < 1 || d->month > 12
        || d->day < 1) {{
        o->err = true;
        return v;
    }}
    y = d->year;
    m = d->month;
    dd = d->day;
    leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    if (dd > (m == 2 ? 28 + leap : m == 4 || m == 6 || m == 9 || m == 11 ? 30 : 31)) {{
        o->err = true;
        return v;
    }}
    /* The weekday (0: Sunday), of the proleptic Gregorian calendar. */
    w = y - (m < 3);
    w = (w + w / 4 - w / 100 + w / 400 + shift[m - 1] + dd) % 7;
    for (; *f; f++) {{
        if (*f != '%') {{
            buf[n++] = *f;
            continue;
        }}
        f++;
        s = 0;
        len = (size_t)-1;
        val = width = 0;
        pad = '0';
        switch (*f) {{
        case 'Y': val = y; width = 1; break;
        case 'y': val = y % 100; width = 2; break;
        case 'm': val = m; width = 2; break;
        case 'd': val = dd; width = 2; break;
        case 'e': val = dd; width = 2; pad = ' '; break;
        case 'j': val = before[m - 1] + dd + (m > 2 && leap); width = 3; break;
        case 'b': s = month[m - 1]; len = 3; break;
        case 'B': s = month[m - 1]; break;
        case 'a': s = day[w]; len = 3; break;
        case 'A': s = day[w]; break;
        default: s = "%"; break;
        }}
        if (s) {{
            for (k = 0; s[k] && k < len; k++)
                buf[n++] = s[k];
            continue;
        }}
        i = 0;
        do {{
            digits[i++] = (char)('0' + val % 10);
            val /= 10;
        }} while (val);
        for (; width > i; width--)
            buf[n++] = pad;
        while (i)
            buf[n++] = digits[--i];
    }}
    v.n = n;
    return v;
}}
""")
    if "at" in used:
        helpers.append(f"""
/* messages[k] of the messages from start to end: its index, st->n when out
 * of range (k < 0: from the end, as Python). */
static size_t {p}_at(const struct {p}_chat *st, size_t start, size_t end, long k)
{{
    size_t len = end - start;
    if (k < 0)
        return (size_t)-(k + 1) < len ? end - (size_t)-(k + 1) - 1 : st->n;
    return (size_t)k < len ? start + (size_t)k : st->n;
}}
""")
    if "sel_ok" in used:
        helpers.append(f"""
/* Whether message i is an item of a selection (selectattr, rejectattr: rej)
 * of field f (-1: one the C API does not set, undefined): test t (0 its
 * truth, 1 equalto, 2 ne, 3 defined, 4 undefined, 5 none, 6 string, 7 in;
 * 11 on the type tests of P_jtest: of a field iterable, sequence (12, 13)
 * a string or undefined, no other)
 * of argument a (kind ak: 1 none, 2 the string a[0, an), 0 a value no field
 * equals, 3 (in) the an constants (struct {p}_v) at a: Python's in of their
 * list).  Serial (rule 9): a string compared byte by byte. */
static bool {p}_sel_ok(const struct {p}_chat *st, size_t i, int f, int t, int ak,
                       const char *a, size_t an, bool rej)
{{
    unsigned char k = f < 0 ? 0 : st->msgs[i].kind[f];
    size_t n = f < 0 ? 0 : st->msgs[i].len[f], j;
    const char *s = f < 0 ? a : st->text + st->msgs[i].off[f];
    bool eq = k != 0 && k == ak && (k != 2 || n == an), r;
    for (j = 0; eq && k == 2 && j < n; j++)
        eq = s[j] == a[j];
    switch (t) {{
    case 0: r = k == 2 && n > 0; break;
    case 1: r = eq; break;
    case 2: r = !eq; break;
    case 3: r = k != 0; break;
    case 4: r = k == 0; break;
    case 5: r = k == 1; break;
    case 7:
        r = false;
        for (j = 0; !r && (k == 1 || k == 2) && j < an; j++) {{
            const struct {p}_v *w = (const struct {p}_v *)(const void *)a + j;
            size_t q;
            r = w->k == k && (k != 2 || w->n == n);
            for (q = 0; r && k == 2 && q < n; q++)
                r = s[q] == w->p[q];
        }}
        break;
    case 6: r = k == 2; break;
    case 12: case 13: r = k != 1; break;  /* (iterable, sequence) */
    default: r = false; break;  /* (11 to 19: other type tests) */
    }}
    return r != rej;
}}
""")
    if "sel_at" in used:
        helpers.append(f"""
/* Item k (< 0: from the end) of a selection (see {p}_sel_ok) of the
 * messages from start on: its message, st->n when out of range.  Serial
 * (rule 9): the messages scanned. */
static size_t {p}_sel_at(const struct {p}_chat *st, size_t start, long k, int f, int t,
                         int ak, const char *a, size_t an, bool rej)
{{
    size_t i, m, c = 0, want = k < 0 ? (size_t)-(k + 1) : (size_t)k;
    for (i = 0; i < st->n - start; i++) {{
        m = k < 0 ? st->n - 1 - i : start + i;
        if ({p}_sel_ok(st, m, f, t, ak, a, an, rej) && c++ == want)
            return m;
    }}
    return st->n;
}}
""")
    if "sel_len" in used:
        helpers.append(f"""
/* The number of items of a selection (see {p}_sel_ok) of the messages from
 * start on.  Serial (rule 9): the messages scanned. */
static size_t {p}_sel_len(const struct {p}_chat *st, size_t start, int f, int t, int ak,
                          const char *a, size_t an, bool rej)
{{
    size_t i, c = 0;
    for (i = start; i < st->n; i++)
        c += {p}_sel_ok(st, i, f, t, ak, a, an, rej);
    return c;
}}
""")
    if "from" in used:
        helpers.append(f"""
/* The bound k of a slice of the messages from start to end (k < 0: from
 * the end, as Python): its index. */
static size_t {p}_from(size_t start, size_t end, long k)
{{
    size_t len = end - start;
    if (k < 0)
        return (size_t)-(k + 1) < len ? end - (size_t)-(k + 1) - 1 : start;
    return (size_t)k < len ? start + (size_t)k : end;
}}
""")
    if "to" in used:
        helpers.append(f"""
/* The end k of a slice of the messages from start to end whose start is a
 * (see P_from): its index, not before a (Python's empty slice). */
static size_t {p}_to(size_t a, size_t start, size_t end, long k)
{{
    size_t b = {p}_from(start, end, k);
    return b < a ? a : b;
}}
""")
    if "nsplit" in used:
        helpers.append(f"""
/* The count of the pieces of v split at the n bytes s (Python's
 * str.split(s, m): the separators, not overlapping, left to right, at most
 * m if m is not negative, plus one); of none, undefined Jinja's error (the
 * error flag, none). */
static size_t {p}_nsplit(struct {p}_out *o, struct {p}_v v, const char *s, size_t n, long m)
{{
    size_t i, j, next = 0, c = 1;
    if (v.k != 2) {{
        o->err = true;
        return 0;
    }}
    for (i = 0; i + n <= v.n && (m < 0 || c <= (unsigned long)m); i++) {{
        if (i < next)
            continue;
        for (j = 0; j < n && v.p[i + j] == s[j]; j++)
            ;
        if (j == n) {{
            if (++c > 2147483647UL) {{  /* (a for's count: see the analysis) */
                o->err = true;
                return 0;
            }}
            next = i + n;
        }}
    }}
    return c;
}}
""")
    if "piece" in used:
        helpers.append(f"""
/* The piece at c (of a string ending at e) up to the n bytes s (or e; the
 * last: e, the rest of a split of at most m separators); c the start of a
 * piece (the string's, or past a separator P_nsplit counts: the next found
 * from there is its next). */
static struct {p}_v {p}_piece(const char *c, const char *e, const char *s, size_t n,
                              bool last)
{{
    struct {p}_v u;
    size_t i, j, m = (size_t)(e - c);
    for (i = 0; i + n <= m; i++) {{
        for (j = 0; j < n && c[i + j] == s[j]; j++)
            ;
        if (j == n)
            break;
    }}
    u.p = c;
    u.n = !last && i + n <= m ? i : m;
    u.k = 2;
    return u;
}}
""")
    return helpers + jsonrt.helpers(p, used)


def called(p: str, used: set[str], slots: int, body: str) -> set[str]:
    """*used* less the helpers no one calls: neither *body* nor another
    helper kept (a translation tried only for its kind, then dropped, may
    have asked for one; an unused static function fails -Werror)."""
    used = set(used)
    while True:
        # (the code only: a literal or comment naming a helper calls none)
        text = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/', '""',
                      "".join(helpers(p, used, slots)) + body, flags=re.DOTALL)
        unused = set()
        for name in used:
            call = re.compile(rf"\b{re.escape(p)}_{name}\(")
            defined = len(re.findall(rf"^static [^\n(]*\b{re.escape(p)}_{name}\(", text,
                                     re.MULTILINE))
            if defined and len(call.findall(text)) == defined:
                unused.add(name)
        if not unused:
            return used
        used -= unused


def api(p: str, used: set[str], slots: int, body: str, fields: tuple[str, ...],
        uses: set[str], refused: tuple[str, ...] = (), functions: str = "") -> str:
    """The chat API of prefix *p*: *slots* columns r[] per message, *body*
    the statements of the render (after ``struct <p>_out o;``), *fields*
    those of a message (role, content and reasoning_content among them),
    *uses* of "tools", "date", "generation_prompt" those the render reads
    ("tools_refused": its reads of the tools not translated), *refused*
    the JSON fields it reads where that is not translated (one set: the
    render fails), *functions* the C of the macro functions it calls."""
    used = called(p, used, slots, body + functions)
    P = p.upper()
    n = len(fields)
    # (in comments as C strings, no / in them: a name may hold */ or /*)
    quoted = [c_string(f.encode("utf-8")).replace("/", "\\/") for f in fields]
    names = ", ".join(f"{i} {q}" for i, q in enumerate(quoted))
    read = ", ".join(quoted)
    known = fields + refused  # (chat_set_json's names: the refused after the fields)
    nk = len(known)
    c_names = ", ".join(c_string(f.encode("utf-8")) for f in known)
    max_messages = MAX_MESSAGES
    x_fields = "".join(f" \\\n    X({i}, {c_string(f.encode('utf-8'))})"
                       for i, f in enumerate(fields))
    x_json = "".join(f" \\\n    X({i}, {c_string(f.encode('utf-8'))})"
                     for i, f in enumerate(fields) if f in JSON_FIELDS)
    is_json = ", ".join(str(int(f in JSON_FIELDS)) for f in known)
    field_ids = "".join(f"#define {P}_CHAT_FIELD_{f} {i}\n" for i, f in enumerate(fields)
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", f))
    flags = "".join(f"#define {P}_CHAT_USES_{u.upper()} {int(u in uses)}\n"
                    for u in ("tools", "date", "generation_prompt"))
    flags += f"#define {P}_CHAT_TOOLS_REFUSED {int('tools_refused' in uses)}\n"
    flags += f"#define {P}_CHAT_JSON_REFUSED {int(bool(refused))}\n"
    # The strings a loop appends to (namespace), per message: written by
    # the render.
    mnames = ""
    if "msgv" in jsonrt.closure(used):  # (a message as a value: see P_msgv, P_jeq)
        offs, at = [], 0
        for f in fields:
            offs.append(f"{{{p}_mkeys + {at}, {len(f.encode('utf-8'))}, 2}}")
            at += len(f.encode("utf-8"))
        mnames = (f"""
/* The keys of a message as a value (see {p}_msgv): its fields' names, in an
 * array of their own (its address marks a message's dict, see {p}_jeq). */
static const char {p}_mkeys[] = {c_string(b"".join(f.encode("utf-8") for f in fields))};
static const struct {p}_v {p}_mnames[] = {{{", ".join(offs)}}};
""")
    slots_decl = (f"\n    struct {p}_v r[{slots}]; /* {p}_chat_render's: the strings "
                  "a loop appends */" if slots else "")
    return f"""
/* The chat template.  The caller owns the state and its buffers: msgs, an
 * array of max_msgs messages, and text, cap bytes the strings are copied
 * to.  A message has the fields ({names}), each with a kind
 * (0 undefined: left out, 2 string, 3 JSON text) and its bytes
 * text[off, off + len). */
#define {P}_CHAT_ERROR ((size_t)-2)

/* Reflection, for a driver generic over templates (integer constants, in
 * #if too): the most messages chat_add takes; the fields of a message
 * (X(index, name) each, chat_add's first, then those chat_set and
 * chat_set_json set), their count and per name an identifier its index;
 * those of them chat_set_json sets (JSON values); whether the render reads the
 * tools, the date (strftime_now) and add_generation_prompt (0: never);
 * whether tools passed are the render's error (its reads of them not
 * translated); whether a JSON field set is (likewise, chat_set_json's
 * fields of the HF message schema the template reads). */
#define {P}_CHAT_MAX_MESSAGES {max_messages}UL
#define {P}_CHAT_NFIELDS {n}
#define {P}_CHAT_FIELDS(X){x_fields}
#define {P}_CHAT_JSON_FIELDS(X){x_json}
{field_ids}{flags}
struct {p}_v {{
    const char *p;
    size_t n;
    int k;
}};

/* The date strftime_now formats (proleptic Gregorian; year 1..9999). */
struct {p}_date {{
    int year, month, day;
}};

struct {p}_chat_msg {{
    size_t off[{nk}], len[{nk}];  /* (from {n} on: the JSON fields not translated) */
    unsigned char kind[{nk}];{slots_decl}
}};

struct {p}_chat {{
    struct {p}_chat_msg *msgs;
    size_t max_msgs, n;
    char *text;
    size_t cap, used;
}};

/* The render's output (p, cap bytes; n written, (size_t)-1 when a buffer
 * is too small) and scratch (sp, sc bytes; sn used: decoded strings of the
 * tools and their tojson; lit literals whose items are being built, see
 * {p}_list). */
struct {p}_out {{
    char *p;
    size_t cap, n;
    bool err;
    char *sp;
    size_t sc, sn;
    int lit;
}};
{mnames}{"".join(helpers(p, used, slots))}{functions}
/* An empty conversation in the caller's buffers. */
void {p}_chat_init(struct {p}_chat *st, struct {p}_chat_msg *msgs, size_t max_msgs,
                   char *text, size_t cap)
{{
    st->msgs = msgs;
    st->max_msgs = max_msgs;
    st->n = 0;
    st->text = text;
    st->cap = cap;
    st->used = 0;
}}

static void {p}_chat_put(struct {p}_chat *st, struct {p}_chat_msg *m, int f,
                         const char *s, size_t len, unsigned char kind)
{{
    size_t i;
    m->off[f] = st->used;
    m->len[f] = s ? len : 0;
    m->kind[f] = s ? kind : 0;
    for (i = 0; s && i < len; i++)
        st->text[st->used + i] = s[i];
    if (s)
        st->used += len;
}}

/* Append a message: role, content and reasoning_content (UTF-8,
 * role_len, content_len and reasoning_len bytes; NULL: the field is left
 * out, undefined in the template, as transformers drops the keys whose
 * value is None).  Returns false, the state unchanged, when msgs or text
 * is full (or {max_messages} messages are there). */
bool {p}_chat_add(struct {p}_chat *st, const char *role, size_t role_len,
                  const char *content, size_t content_len,
                  const char *reasoning, size_t reasoning_len)
{{
    struct {p}_chat_msg *m;
    size_t need = (role ? role_len : 0), more = (content ? content_len : 0);
    size_t last = (reasoning ? reasoning_len : 0);
    int f;
    /* At most {max_messages} messages: the template's int arithmetic is bounded by
     * that (fits a long of 32 bits). */
    if (st->n >= st->max_msgs || st->n >= {P}_CHAT_MAX_MESSAGES || need > st->cap - st->used
        || more > st->cap - st->used - need || last > st->cap - st->used - need - more)
        return false;
    m = &st->msgs[st->n];
    for (f = 0; f < {nk}; f++) {{
        m->off[f] = m->len[f] = 0;
        m->kind[f] = 0;
    }}
    {p}_chat_put(st, m, {fields.index("role")}, role, role_len, 2);
    {p}_chat_put(st, m, {fields.index("content")}, content, content_len, 2);
    {p}_chat_put(st, m, {fields.index("reasoning_content")}, reasoning, reasoning_len, 2);
    st->n++;
    return true;
}}

/* The index of the field *field* (its name, NUL-terminated); from {n} on
 * a JSON field whose reads are not translated; {nk}: not one the template
 * reads. */
static int {p}_chat_field(const char *field)
{{
    static const char *const names[{nk} + 1] = {{{c_names}{", " if known else ""}""}};
    int f;
    for (f = 0; f < {nk}; f++) {{
        const char *a = names[f], *b = field;
        while (*a && *a == *b) {{
            a++;
            b++;
        }}
        if (!*a && !*b)
            break;
    }}
    return f;
}}

static const unsigned char {p}_chat_json[{nk}] = {{{is_json}}};

/* Set the string field *field* (its name, NUL-terminated) of the message
 * chat_add appended last (after a rejected chat_add: the one before) to s
 * (UTF-8, len bytes; NULL: left out, undefined in the template), as
 * transformers passes a message's keys.  The template reads the fields
 * ({read}); another one is ignored (true).  Returns false, the state
 * unchanged, when there is no message, field is NULL, s of a JSON field
 * (chat_set_json's; NULL: left out) or text is full. */
bool {p}_chat_set(struct {p}_chat *st, const char *field, const char *s, size_t len)
{{
    int f;
    if (!field || st->n == 0)
        return false;
    f = {p}_chat_field(field);
    if (f == {nk})  /* not read */
        return true;
    if ({p}_chat_json[f] && s)  /* a JSON field: chat_set_json's */
        return false;
    if (f >= {n})  /* left out, of a JSON field whose reads are not translated */
        return true;
    if (s && len > st->cap - st->used)
        return false;
    {p}_chat_put(st, &st->msgs[st->n - 1], f, s, len, 2);
    return true;
}}

/* Set the JSON field *field* (tool_calls, as the HF message schema has
 * it) of the message chat_add appended last to the JSON value json (its
 * text, len bytes; NULL: left out), as chat_set does a string field.  The
 * template reads it as a JSON value; the text is checked by the render
 * (not JSON the render handles: its error, as of the tools).  Returns
 * false, the state unchanged, when there is no message, field is NULL, a
 * string field or text is full.  A field the template reads where that is
 * not translated ({P}_CHAT_JSON_REFUSED) set (not NULL): the render fails. */
bool {p}_chat_set_json(struct {p}_chat *st, const char *field, const char *json,
                       size_t len)
{{
    int f;
    if (!field || st->n == 0)
        return false;
    f = {p}_chat_field(field);
    if (f == {nk})  /* not read */
        return true;
    if (!{p}_chat_json[f])
        return false;
    if (f >= {n}) {{  /* read where not translated: set, the render fails (no text) */
        {p}_chat_put(st, &st->msgs[st->n - 1], f, json, 0, 3);
        return true;
    }}
    while (json && len > 0 && (*json == ' ' || *json == '\\t' || *json == '\\n'
                               || *json == '\\r')) {{
        json++;
        len--;
    }}
    while (json && len > 0 && (json[len - 1] == ' ' || json[len - 1] == '\\t'
                               || json[len - 1] == '\\n' || json[len - 1] == '\\r'))
        len--;
    if (json && len > st->cap - st->used)
        return false;
    {p}_chat_put(st, &st->msgs[st->n - 1], f, json, len, 3);
    return true;
}}

/* Render the conversation as transformers' apply_chat_template does,
 * date strftime_now's (NULL: none, its call the template's error), tools
 * the JSON text of the tools (tools_len bytes; an array of JSON schemas,
 * NULL: none).  Returns the length of the prompt written to out (not
 * NUL-terminated; out not in the conversation's text buffer), (size_t)-1
 * when cap is too small or the rest of the text buffer (scratch for the
 * strings of the tools with escapes and their tojson), {P}_CHAT_ERROR
 * where the template raises an error (raise_exception, + of an undefined
 * field, a field of a message out of range), where an int + / - step
 * leaves [-2147483647, 2147483647] (Python's ints are unbounded) and
 * where the tools are not JSON the render handles (64 containers deep, no exponent, ...) or the
 * template does what the render does not translate of them. */
size_t {p}_chat_render(struct {p}_chat *st, bool add_generation_prompt,
                       const struct {p}_date *date, const char *tools, size_t tools_len,
                       char *out, size_t cap)
{{
    struct {p}_out o;
{body}
    if (o.err)
        return {P}_CHAT_ERROR;
    return o.n <= cap ? o.n : (size_t)-1;
}}
"""


def _merged(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Code point ranges sorted, the overlapping or adjacent ones joined."""
    out: list[tuple[int, int]] = []
    for f, la in sorted(ranges):
        if out and f <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], la))
        else:
            out.append((f, la))
    return out
