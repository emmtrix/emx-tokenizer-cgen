"""The C text of the render's JSON: the caller's ``tools`` (a JSON text,
validated once at the render's start), read where the template reads it.

A JSON value the template holds is a ``struct <p>_v``: where the template
reads one, a string is decoded (kind 2: in place without escapes, else in
scratch, the unused rest of the conversation's text buffer), null is none
(kind 1), any other value is kind 3, its text (no white space around it).
No tree is built: the helpers walk the text (no dynamic memory, no
recursion; the nesting a counter).  A list the template builds is kind 4
(p its n items), a dict kind 5 (p its n key, value pairs: 2n items, the
keys strings), their items in scratch (the arena).

What the render handles (else it fails, :func:`P_jvalid`): JSON as
Python's ``json.loads`` reads it, without NaN / Infinity, in UTF-8, at
most 64 containers deep and 65536 items each (the bound of a for's loop
counters over an array, as of the messages; a for over a string counts its
code points, up to 2147483647), an object of 4096 keys at most and no key
twice (Python keeps the last value at the first key's place; the check
compares each key with those before it), numbers: ints (without a
fraction or an exponent) of at most 4300 digits (Python's limit), floats
of at most 15 significant digits, 0 or in the normal range of a double
([1e-307, 1e308): their Python repr the significant digits), from 1e16
exactly a double (Python compares a float with an int by the double's
value: of an exact one by its decimal one; so below 1e37: an odd
int times 5^p below 2^53 (so p <= 22) times a power of 2).
"""

from __future__ import annotations

from .case_data import (
    CASE_IGNORABLE,
    CASED,
    CASED_IGNORABLE,
    FOLD_RUNS,
    FOLD_SPECIAL,
    LOWER_RUNS,
    LOWER_SPECIAL,
    TITLE_SPECIAL,
    UNICODE_VERSION,
    UPPER_RUNS,
    UPPER_SPECIAL,
)
from .class_data import CASES

# Per helper: the C text (P_ the prefix) and the helpers it calls.
_C: dict[str, tuple[str, tuple[str, ...]]] = {}


def _helper(name: str, deps: tuple[str, ...], text: str) -> None:
    if name in _C:  # (a second one would replace the first's C)
        raise ValueError(f"JSON helper {name} defined twice")
    _C[name] = (text, deps)


_helper("jsp", (), r"""
/* s past JSON white space (up to e). */
static const char *P_jsp(const char *s, const char *e)
{
    while (s < e && (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r'))
        s++;
    return s;
}
""")

_helper("jend", (), r"""
/* The end of the (valid) JSON value at s, in a text ending at e. */
static const char *P_jend(const char *s, const char *e)
{
    long depth = 0;
    do {
        if (*s == '"') {
            for (s++; *s != '"'; s++)
                if (*s == '\\')
                    s++;
            s++;
        } else if (*s == '{' || *s == '[') {
            depth++;
            s++;
        } else if (*s == '}' || *s == ']') {
            depth--;
            s++;
        } else if (depth > 0 && (*s == ',' || *s == ':' || *s == ' ' || *s == '\t'
                                 || *s == '\n' || *s == '\r')) {
            s++;
        } else {  /* true, false, null, a number */
            while (s < e && *s != ',' && *s != ':' && *s != '}' && *s != ']' && *s != ' '
                   && *s != '\t' && *s != '\n' && *s != '\r')
                s++;
        }
    } while (depth > 0);
    return s;
}
""")

_helper("u8", (), r"""
/* The code point of the (valid) UTF-8 character at s, *len its bytes. */
static unsigned long P_u8(const char *s, size_t *len)
{
    const unsigned char *u = (const unsigned char *)s;
    size_t n = u[0] < 0x80 ? 1 : u[0] < 0xE0 ? 2 : u[0] < 0xF0 ? 3 : 4, i;
    unsigned long c = n == 1 ? u[0] : u[0] & (0x7Fu >> n);
    for (i = 1; i < n; i++)
        c = c << 6 | (u[i] & 0x3Fu);
    *len = n;
    return c;
}
""")

_helper("jhex", (), r"""
/* The four hex digits at s (valid). */
static unsigned long P_jhex(const char *s)
{
    unsigned long u = 0;
    int i;
    for (i = 0; i < 4; i++)
        u = u * 16 + (unsigned long)(s[i] <= '9' ? s[i] - '0' : (s[i] | 32) - 'a' + 10);
    return u;
}
""")

_helper("jchar", ("u8", "jhex"), r"""
/* The character at s in a (valid) JSON string, before its closing quote:
 * its code point, *len its bytes in the text (an escape decoded). */
static unsigned long P_jchar(const char *s, size_t *len)
{
    unsigned long c;
    if (*s != '\\')
        return P_u8(s, len);
    *len = 2;
    switch (s[1]) {
    case 'b':
        return 8;
    case 'f':
        return 12;
    case 'n':
        return 10;
    case 'r':
        return 13;
    case 't':
        return 9;
    case 'u':
        c = P_jhex(s + 2);
        *len = 6;
        if (c >= 0xD800 && c < 0xDC00) {  /* a surrogate pair */
            *len = 12;
            c = 0x10000 + ((c - 0xD800) << 10) + (P_jhex(s + 8) - 0xDC00);
        }
        return c;
    default:
        return (unsigned char)s[1];
    }
}
""")

_helper("utf8", (), r"""
/* Code point c as UTF-8 in b: its bytes. */
static size_t P_utf8(unsigned long c, char *b)
{
    if (c < 0x80) {
        b[0] = (char)c;
        return 1;
    }
    if (c < 0x800) {
        b[0] = (char)(0xC0 | c >> 6);
        b[1] = (char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        b[0] = (char)(0xE0 | c >> 12);
        b[1] = (char)(0x80 | (c >> 6 & 0x3F));
        b[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    b[0] = (char)(0xF0 | c >> 18);
    b[1] = (char)(0x80 | (c >> 12 & 0x3F));
    b[2] = (char)(0x80 | (c >> 6 & 0x3F));
    b[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}
""")

_helper("jkeq", ("jchar",), r"""
/* The (valid) JSON strings at a and b are equal (decoded). */
static bool P_jkeq(const char *a, const char *b)
{
    size_t la, lb;
    for (a++, b++; *a != '"' && *b != '"'; a += la, b += lb)
        if (P_jchar(a, &la) != P_jchar(b, &lb))
            return false;
    return *a == '"' && *b == '"';
}
""")

_helper("jvstr", ("jhex",), r"""
/* The JSON string at s (up to e) is valid: past it, else NULL.  No raw
 * control character, Python's escapes, a surrogate escaped only in a pair
 * (a lone one: no UTF-8), UTF-8 (shortest forms, no surrogates). */
static int P_jxdigits(const char *s, const char *e)
{
    int i;
    if (e - s < 4)
        return 0;
    for (i = 0; i < 4; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || ((s[i] | 32) >= 'a' && (s[i] | 32) <= 'f')))
            return 0;
    return 1;
}

static const char *P_jvstr(const char *s, const char *e)
{
    const unsigned char *u;
    unsigned long c;
    size_t n, i;
    for (s++; s < e && *s != '"';) {
        u = (const unsigned char *)s;
        if (u[0] < 0x20)
            return NULL;
        if (*s == '\\') {
            if (e - s < 2)
                return NULL;
            if (s[1] != 'u') {
                if (s[1] != '"' && s[1] != '\\' && s[1] != '/' && s[1] != 'b' && s[1] != 'f'
                    && s[1] != 'n' && s[1] != 'r' && s[1] != 't')
                    return NULL;
                s += 2;
                continue;
            }
            if (!P_jxdigits(s + 2, e))
                return NULL;
            c = P_jhex(s + 2);
            s += 6;
            if (c >= 0xDC00 && c < 0xE000)
                return NULL;
            if (c >= 0xD800 && c < 0xDC00) {
                if (e - s < 6 || s[0] != '\\' || s[1] != 'u' || !P_jxdigits(s + 2, e))
                    return NULL;
                c = P_jhex(s + 2);
                if (c < 0xDC00 || c >= 0xE000)
                    return NULL;
                s += 6;
            }
            continue;
        }
        if (u[0] < 0x80) {
            s++;
            continue;
        }
        n = u[0] >= 0xC2 && u[0] < 0xE0 ? 2 : u[0] >= 0xE0 && u[0] < 0xF0 ? 3
            : u[0] >= 0xF0 && u[0] < 0xF5 ? 4 : 0;
        if (n == 0 || (size_t)(e - s) < n)
            return NULL;
        c = u[0] & (0x7Fu >> n);
        for (i = 1; i < n; i++) {
            if ((u[i] & 0xC0) != 0x80)
                return NULL;
            c = c << 6 | (u[i] & 0x3Fu);
        }
        if ((n == 3 && c < 0x800) || (n == 4 && (c < 0x10000 || c > 0x10FFFF))
            || (c >= 0xD800 && c < 0xE000))
            return NULL;
        s += n;
    }
    return s < e ? s + 1 : NULL;
}
""")

_helper("jvnum", (), r"""
/* The JSON number at s (up to e) is one the render handles (see
 * P_jvalid): past it, else NULL. */
static const char *P_jvnum(const char *s, const char *e)
{
    const char *i0, *ie, *f0 = NULL, *fe = NULL, *t, *first = NULL, *last = NULL;
    unsigned long long k = 0;
    size_t sig = 0;
    long x = 0, ex = 0;
    bool eneg = false, expo = false;
    if (s < e && *s == '-')
        s++;
    i0 = s;
    if (s == e || *s < '0' || *s > '9')
        return NULL;
    if (*s == '0')
        s++;
    else
        while (s < e && *s >= '0' && *s <= '9')
            s++;
    ie = s;
    if (s < e && *s == '.') {
        f0 = ++s;
        while (s < e && *s >= '0' && *s <= '9')
            s++;
        if (s == f0)
            return NULL;
        fe = s;
    }
    if (s < e && (*s == 'e' || *s == 'E')) {
        expo = true;
        if (++s < e && (*s == '+' || *s == '-'))
            eneg = *s++ == '-';
        if (s == e || *s < '0' || *s > '9')
            return NULL;
        /* Serial (rule 9): the exponent's digits in turn, as the others */
        for (; s < e && *s >= '0' && *s <= '9'; s++)
            if (ex < 100000)  /* (saturated: beyond the range anyway) */
                ex = ex * 10 + (*s - '0');
    }
    if (!f0 && !expo)  /* an int: Python's limit of digits */
        return s - i0 <= 4300 ? s : NULL;
    /* A float: its significant digits (Serial, rule 9: a scan of the
     * digits, at most 4300 + the fraction's) */
    for (t = i0; t < (fe ? fe : ie); t++)
        if (*t >= '1' && *t <= '9') {
            if (!first)
                first = t;
            last = t;
        }
    if (!first)  /* zero */
        return s;
    for (t = first; t <= last; t++)
        if (*t != '.') {
            if (++sig > 15)  /* more: Python's repr may differ */
                return NULL;
            k = k * 10 + (unsigned long long)(*t - '0');
        }
    x = (first < ie ? (long)(ie - first) : -(long)(first - f0)) + (eneg ? -ex : ex);
    if (x > 308 || x < -306)  /* (0.D times 10^x) beyond the normal range */
        return NULL;
    if (x > 16) {  /* an int k times 10^(x - sig): exactly a double? */
        while (k % 2 == 0)
            k /= 2;
        /* Serial (rule 9): k times 5 each, at most 22 times below 2^53 */
        for (ex = x - (long)sig; ex > 0; ex--)
            if ((k *= 5) > 9007199254740992ULL)
                return NULL;
    }
    return s;
}
""")

_helper("jvalid", ("jsp", "jend", "jkeq", "jvstr", "jvnum"), r"""
/* s (n bytes) is JSON the render handles (see the comment on the JSON
 * helpers above): one value, white space around it. */
static bool P_jlit(const char *s, const char *e, const char *lit, size_t n)
{
    size_t i;
    if ((size_t)(e - s) < n)
        return false;
    for (i = 0; i < n; i++)
        if (s[i] != lit[i])
            return false;
    return true;
}

static bool P_jvalid(const char *s, size_t n)
{
    const char *e = s + n, *start[64], *k, *t;
    char close[64];
    size_t items[64];
    int d = -1, state = 0;  /* open containers d + 1; state: 0 a value, 1 after one, 2 a key */
    s = P_jsp(s, e);
    for (;;) {
        if (state == 0) {
            if (s == e)
                return false;
            if (*s == '{' || *s == '[') {
                if (d == 63)
                    return false;
                d++;
                close[d] = *s == '{' ? '}' : ']';
                start[d] = s;
                items[d] = 1;
                s = P_jsp(s + 1, e);
                if (s < e && *s == close[d]) {
                    d--;
                    s++;
                    state = 1;
                } else if (close[d] == '}') {
                    state = 2;
                }
                continue;
            }
            if (*s == '"')
                s = P_jvstr(s, e);
            else if (*s == '-' || (*s >= '0' && *s <= '9'))
                s = P_jvnum(s, e);
            else if (P_jlit(s, e, "true", 4) || P_jlit(s, e, "null", 4))
                s += 4;
            else if (P_jlit(s, e, "false", 5))
                s += 5;
            else
                return false;
            if (!s)
                return false;
            state = 1;
        } else if (state == 1) {
            s = P_jsp(s, e);
            if (d < 0)
                return s == e;
            if (s < e && *s == ',') {
                if (++items[d] > 65536)
                    return false;
                s = P_jsp(s + 1, e);
                state = close[d] == '}' ? 2 : 0;
            } else if (s < e && *s == close[d]) {
                d--;
                s++;
            } else {
                return false;
            }
        } else {  /* a key: a string not seen before in its object */
            if (items[d] > 4096 || s == e || *s != '"' || !(t = P_jvstr(s, e)))
                return false;
            for (k = P_jsp(start[d] + 1, e); k != s;) {
                if (P_jkeq(k, s))
                    return false;
                k = P_jsp(P_jsp(P_jend(k, e), e) + 1, e);  /* its value */
                k = P_jsp(P_jsp(P_jend(k, e), e) + 1, e);  /* past the comma */
            }
            s = P_jsp(t, e);
            if (s == e || *s != ':')
                return false;
            s = P_jsp(s + 1, e);
            state = 0;
        }
    }
}
""")

_helper("alloc", (), r"""
/* n bytes of scratch (the rest of the conversation's text buffer): at its
 * bottom, at its top while a literal's items are built (see P_list); NULL
 * when too small (the render returns (size_t)-1). */
static char *P_alloc(struct P_out *o, size_t n)
{
    char *s;
    if (n > o->sc - o->sn) {
        o->n = (size_t)-1;
        return NULL;
    }
    if (o->lit) {
        o->sc -= n;
        return o->sp + o->sc;
    }
    s = o->sp + o->sn;
    o->sn += n;
    return s;
}
""")

_helper("jstr", ("jchar", "utf8", "alloc"), r"""
/* The (valid) JSON string at s decoded: in place without escapes, else in
 * scratch. */
static struct P_v P_jstr(struct P_out *o, const char *s)
{
    struct P_v v;
    const char *t;
    char buf[4], *b;
    size_t n = 0, len;
    for (t = s + 1; *t != '"'; t += len)
        n += *t == '\\' ? P_utf8(P_jchar(t, &len), buf) : (len = 1);
    v.p = s + 1;
    v.n = (size_t)(t - s - 1);
    v.k = 2;
    if (n == v.n)  /* (an escape decodes shorter) */
        return v;
    b = P_alloc(o, n);
    v.n = 0;
    if (!b)
        return v;
    v.p = b;
    v.n = n;
    for (t = s + 1; *t != '"'; t += len)
        if (*t == '\\') {
            b += P_utf8(P_jchar(t, &len), b);
        } else {
            *b++ = *t;
            len = 1;
        }
    return v;
}
""")

_helper("jval", ("jstr",), r"""
/* The JSON value s..e (valid) as the template reads it: a string decoded
 * (kind 2), null none (1), else its text (3). */
static struct P_v P_jval(struct P_out *o, const char *s, const char *e)
{
    struct P_v v;
    if (*s == '"')
        return P_jstr(o, s);
    v.p = s;
    v.n = (size_t)(e - s);
    v.k = 3;
    if (*s == 'n') {
        v.p = 0;
        v.n = 0;
        v.k = 1;
    }
    return v;
}
""")

_helper("jtools", ("jvalid", "jsp"), r"""
/* The template's tools: none (NULL), else the array the JSON text
 * tools (n bytes) is; not JSON the render handles, not an array: the
 * error flag. */
static struct P_v P_jtools(struct P_out *o, const char *tools, size_t n)
{
    struct P_v v = {0, 0, 1};
    const char *e = tools + n;
    if (!tools)
        return v;
    if (!P_jvalid(tools, n)) {
        o->err = true;
        return v;
    }
    v.p = P_jsp(tools, e);
    while (e > v.p && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\n' || e[-1] == '\r'))
        e--;
    v.n = (size_t)(e - v.p);
    v.k = 3;
    if (*v.p != '[')
        o->err = true;
    return v;
}
""")

_helper("jmsgs", ("jvalid",), r"""
/* The JSON fields f[0, nf) of the messages (chat_set_json's text, kind 3)
 * JSON the render handles; else the error flag.  Serial (rule 9): per
 * message and field. */
static void P_jmsgs(const struct P_chat *st, struct P_out *o, const int *f, size_t nf)
{
    size_t m, i;
    for (m = 0; m < st->n; m++)
        for (i = 0; i < nf; i++)
            if (st->msgs[m].kind[f[i]] == 3
                && !P_jvalid(st->text + st->msgs[m].off[f[i]], st->msgs[m].len[f[i]]))
                o->err = true;
}
""")

_helper("jrefused", (), r"""
/* A message with one of the fields [a, b) set (JSON fields whose reads
 * are not translated).  Serial (rule 9): per message and field. */
static bool P_jrefused(const struct P_chat *st, int a, int b)
{
    size_t m;
    int f;
    for (m = 0; m < st->n; m++)
        for (f = a; f < b; f++)
            if (st->msgs[m].kind[f] != 0)
                return true;
    return false;
}
""")

_helper("jfield", ("jval",), r"""
/* The JSON field f (checked: see P_jmsgs) of message m as the template
 * reads it: undefined when left out; of a message out of range the error
 * flag. */
static struct P_v P_jfield(const struct P_chat *st, struct P_out *o, size_t m, int f)
{
    struct P_v v = {0, 0, 0};
    const char *s;
    if (m >= st->n) {
        o->err = true;
        return v;
    }
    if (st->msgs[m].kind[f] == 0)
        return v;
    s = st->text + st->msgs[m].off[f];
    return P_jval(o, s, s + st->msgs[m].len[f]);
}
""")

_helper("jkeyis", ("jchar", "utf8"), r"""
/* The (valid) JSON string at s is k (kn bytes, UTF-8). */
static bool P_jkeyis(const char *s, const char *k, size_t kn)
{
    char buf[4];
    size_t i = 0, len, m, j;
    for (s++; *s != '"'; s += len) {
        m = P_utf8(P_jchar(s, &len), buf);
        if (m > kn - i)
            return false;
        for (j = 0; j < m; j++)
            if (k[i + j] != buf[j])
                return false;
        i += m;
    }
    return i == kn;
}
""")

_helper("jnext", ("jsp", "jend"), r"""
/* In the array or object v: the item after the one at s (an element, a
 * key); at the last, the closing bracket.  In the string v (kind 2): the
 * character after the one at s; in a list, a dict (4, 5): the item, the
 * pair after it. */
static const char *P_jnext(struct P_v v, const char *s)
{
    const char *e = v.p + v.n;
    if (v.k >= 4)  /* of a list: the next item; of a dict: the next pair */
        return s + (v.k == 5 ? 2 : 1) * sizeof(struct P_v);
    if (v.k == 2) {  /* of a string (see P_jfor): the next character */
        for (s++; s < e && ((unsigned char)*s & 0xC0) == 0x80; s++)
            ;
        return s;
    }
    if (v.p[0] == '{')
        s = P_jsp(P_jsp(P_jend(s, e), e) + 1, e);  /* its value */
    s = P_jsp(P_jend(s, e), e);
    return *s == ',' ? P_jsp(s + 1, e) : s;
}
""")

_helper("jcount", ("jnext",), r"""
/* The items of the array or object v. */
static size_t P_jcount(struct P_v v)
{
    const char *s = P_jsp(v.p + 1, v.p + v.n);
    size_t n = 0;
    for (; *s != ']' && *s != '}'; n++)
        s = P_jnext(v, s);
    return n;
}
""")

_helper("dkey", ("vitems",), r"""
/* Dict v has the key k (kn bytes): its pair *i. */
static bool P_dkey(struct P_v v, const char *k, size_t kn, size_t *i)
{
    size_t j;
    const struct P_v *key;
    for (*i = 0; *i < v.n; (*i)++) {
        key = &P_vitems(v)[2 * *i];
        if (key->n != kn)
            continue;
        for (j = 0; j < kn && key->p[j] == k[j]; j++)
            ;
        if (j == kn)
            return true;
    }
    return false;
}
""")

_helper("jget", ("jkeyis", "jnext", "jval", "dkey"), r"""
/* v.k / v[k] (k a string, kn bytes): of an object, a dict its member k,
 * else undefined (no such attribute or item); of undefined Jinja's error. */
static struct P_v P_jget(struct P_out *o, struct P_v v, const char *k, size_t kn)
{
    struct P_v u = {0, 0, 0};
    const char *s, *e = v.p + v.n, *x;
    size_t i;
    if (v.k == 0)
        o->err = true;
    if (v.k == 5)
        return P_dkey(v, k, kn, &i) ? P_vitems(v)[2 * i + 1] : u;
    if (v.k != 3 || v.p[0] != '{')
        return u;
    for (s = P_jsp(v.p + 1, e); *s == '"'; s = P_jnext(v, s))
        if (P_jkeyis(s, k, kn)) {
            x = P_jsp(P_jsp(P_jend(s, e), e) + 1, e);
            return P_jval(o, x, P_jend(x, e));
        }
    return u;
}
""")

_helper("jattr", ("jget", "dkey"), r"""
/* v.k (item false) / v[k] (item true; k a string, kn bytes) where k names
 * an attribute of a dict, a list, a string, a number or a generator (Jinja's
 * sandbox: of a dict its member first for v[k], the attribute first for v.k;
 * else the attribute): codes, 2 bits each for a dict, a list, a string, a
 * number or bool, a generator (from bit 0), 0 no such attribute (the member
 * or undefined), 1 a method (a value of its own: kind -1), 2 a mutating one
 * (the sandbox's undefined), 3 not translated (the error flag).  Of none,
 * undefined, a method as P_jget. */
static struct P_v P_jattr(struct P_out *o, struct P_v v, const char *k, size_t kn, bool item,
                          unsigned codes)
{
    struct P_v m = {"", 0, -1}, x;
    unsigned t;
    size_t i;
    if (v.k == 5 || (v.k == 3 && v.p[0] == '{'))
        t = 0;
    else if (v.k == 4 || (v.k == 3 && v.p[0] == '['))
        t = 1;
    else if (v.k == 2)
        t = 2;
    else if (v.k == 3)
        t = 3;
    else if (v.k == -2)
        t = 4;
    else
        return P_jget(o, v, k, kn);
    codes = codes >> (2 * t) & 3;
    if (t == 0 && (item || codes == 0)) {
        x = P_jget(o, v, k, kn);  /* (a dict's member may be undefined) */
        if (codes == 0 || x.k != 0 || (v.k == 5 && P_dkey(v, k, kn, &i)))
            return x;
    }
    if (codes == 3)
        o->err = true;
    if (codes == 1)
        return m;
    m.p = 0;
    m.k = 0;
    return m;
}
""")

_helper("jidx", ("jcount", "jval", "vitems", "char"), r"""
/* v[k] (k an int): of an array, a list its element k (from the end if
 * negative), out of range undefined; of a string its code point k (see
 * P_char); of an object, a dict (string keys), none, a number undefined
 * (Jinja's getitem); of undefined Jinja's error. */
static struct P_v P_jidx(struct P_out *o, struct P_v v, long k)
{
    struct P_v u = {0, 0, 0};
    const char *s, *e = v.p + v.n;
    size_t n;
    if (v.k == 0)
        o->err = true;
    if (v.k == 2)
        return P_char(o, v, k);
    if (v.k == 4) {
        if (k < 0 && (unsigned long)-(k + 1) < v.n)
            return P_vitems(v)[v.n - 1 - (size_t)-(k + 1)];
        return k >= 0 && (unsigned long)k < v.n ? P_vitems(v)[k] : u;
    }
    if (v.k != 3 || v.p[0] != '[')
        return u;
    n = P_jcount(v);  /* (at most 65536) */
    if (k < 0)
        k += (long)n;
    if (k < 0 || (unsigned long)k >= n)
        return u;
    for (s = P_jsp(v.p + 1, e); k > 0; k--)
        s = P_jnext(v, s);
    return P_jval(o, s, P_jend(s, e));
}
""")

_helper("jfl", ("jidx", "jstr", "jnext", "vitems"), r"""
/* Jinja's v | first, v | last (last true): next(iter(v)), next(reversed(v))
 * of a value of the tools, a list, a dict: of an array, a list its element
 * 0 / -1, of an object, a dict (string keys) its first / last key, of a
 * string its code point 0 / -1 (see P_char); of an empty one, of undefined
 * undefined; of none, a number, a bool, a method Python's error (the error
 * flag). */
static struct P_v P_jfl(struct P_out *o, struct P_v v, bool last)
{
    struct P_v u = {0, 0, 0};
    const char *s, *t, *e = v.p + v.n;
    if (v.k == 0)
        return u;
    if (v.k == 2 || v.k == 4 || (v.k == 3 && v.p[0] == '['))
        return P_jidx(o, v, last ? -1L : 0L);
    if (v.k == 5)
        return v.n == 0 ? u : P_vitems(v)[last ? 2 * (v.n - 1) : 0];
    if (v.k != 3 || v.p[0] != '{') {
        o->err = true;
        return u;
    }
    s = P_jsp(v.p + 1, e);
    if (*s == '}')
        return u;
    /* (serial: an object's last member is found by walking its members) */
    if (last)
        for (t = P_jnext(v, s); *t != '}'; t = P_jnext(v, t))
            s = t;
    return P_jstr(o, s);
}
""")

_helper("jhas", ("jkeyis", "jnext", "jval", "dkey"), r"""
/* Python's k in v (k a string, kn bytes): of an object, a dict a key k, of
 * an array, a list an element k, of a string a substring; of undefined
 * false; else not translated or Python's error (the error flag). */
static bool P_jhas(struct P_out *o, struct P_v v, const char *k, size_t kn)
{
    const char *s, *e = v.p + v.n;
    struct P_v x;
    size_t i, j;
    if (v.k == 0)
        return false;
    if (v.k == 2) {
        for (i = 0; kn <= v.n && i <= v.n - kn; i++) {
            for (j = 0; j < kn && v.p[i + j] == k[j]; j++)
                ;
            if (j == kn)
                return true;
        }
        return false;
    }
    if (v.k == 5)
        return P_dkey(v, k, kn, &i);
    if (v.k == 4) {
        for (i = 0; i < v.n; i++) {
            x = P_vitems(v)[i];
            if (x.k != 2 || x.n != kn)
                continue;
            for (j = 0; j < kn && x.p[j] == k[j]; j++)
                ;
            if (j == kn)
                return true;
        }
        return false;
    }
    if (v.k != 3 || (v.p[0] != '{' && v.p[0] != '[')) {
        o->err = true;
        return false;
    }
    for (s = P_jsp(v.p + 1, e); *s != ']' && *s != '}'; s = P_jnext(v, s)) {
        if (v.p[0] == '{') {
            if (P_jkeyis(s, k, kn))
                return true;
            continue;
        }
        if (*s != '"')
            continue;
        x = P_jval(o, s, P_jend(s, e));
        if (x.n != kn)
            continue;
        for (i = 0; i < kn && x.p[i] == k[i]; i++)
            ;
        if (i == kn)
            return true;
    }
    return false;
}
""")

_helper("jcat", ("join", "jeq", "jhasv", "in", "eq_cat"), r"""
/* Python's a == v (in: a in v) of a string of parts a[0, n) (see P_eq_cat,
 * P_in; its first part none or undefined: that) and a value v: of v a
 * string, none, undefined by the parts (no scratch), else joined in scratch
 * and given back after (the result a bool; see P_jeq, P_jhasv). */
static bool P_jcat(struct P_out *o, const struct P_v *a, size_t n, struct P_v v, bool in)
{
    size_t sn = o->sn, sc = o->sc;
    struct P_v s = {"", 0, 2};
    bool r;
    if (v.k >= 0 && v.k <= 2)
        return in ? P_in(o, a, n, &v, 1) : P_eq_cat(a, n, &v, 1);
    if (a[0].k != 2)
        s = a[0];
    else
        s = P_join(o, (struct P_v){(const char *)(const void *)a, n, 4}, s);
    r = in ? P_jhasv(o, s, v) : P_jeq(o, s, v);
    o->sn = sn;
    o->sc = sc;
    return r;
}
""")

_helper("jhasv", ("jhas", "jeq", "jval", "jnext", "vitems"), r"""
/* Python's a in v of a value a (Jinja's): of a string a see P_jhas; of v
 * undefined false; of a list, an array an item equal to a (see P_jeq:
 * undefined equals undefined; an item P_jeq cannot compare, two methods,
 * nested too deep: the error flag, kept only where no item is equal); of
 * a dict, an object (string keys) none (a
 * list, a dict: unhashable, Python's error); else Python's error (the
 * error flag). */
static bool P_jhasv(struct P_out *o, struct P_v a, struct P_v v)
{
    const char *s, *e = v.p + v.n;
    size_t i;
    bool err = o->err, unknown = false;
    if (a.k == 2 || v.k == 0)
        return P_jhas(o, v, a.p, a.n);
    if (v.k == 5 || (v.k == 3 && v.p[0] == '{')) {
        if (a.k == 4 || a.k == 5 || (a.k == 3 && (a.p[0] == '[' || a.p[0] == '{')))
            o->err = true;
        return false;
    }
    if (v.k == 4) {
        for (i = 0; i < v.n; i++) {
            o->err = false;
            if (P_jeq(o, P_vitems(v)[i], a)) {
                o->err = err;
                return true;
            }
            unknown |= o->err;
        }
        o->err = err || unknown;
        return false;
    }
    if (v.k == 3 && v.p[0] == '[') {
        for (s = P_jsp(v.p + 1, e); *s != ']'; s = P_jnext(v, s)) {
            o->err = false;
            if (P_jeq(o, P_jval(o, s, P_jend(s, e)), a)) {
                o->err = err;
                return true;
            }
            unknown |= o->err;
        }
        o->err = err || unknown;
        return false;
    }
    o->err = true;  /* (in of a string, a number, none: Python's error) */
    return false;
}
""")

_helper("jgen", (), r"""
/* Jinja's items filter of v as a value: a generator (kind -2; of v, also no
 * mapping, its error only when iterated).  It is true (see P_jtrue), its
 * attributes those of P_jattr, its tests P_jtest's; its iteration (also
 * length, a list of it) Python's error or not translated (the error flag),
 * as its str (its address). */
static struct P_v P_jgen(struct P_v v)
{
    struct P_v g = {"", 0, -2};
    (void)v;
    return g;
}
""")

_helper("jtrue", ("jsp",), r"""
/* Python's truth value of v (a method: true). */
static bool P_jtrue(struct P_v v)
{
    size_t i;
    if (v.k < 0)
        return true;
    if (v.k >= 4)  /* a list, a dict: not empty */
        return v.n != 0;
    if (v.k != 3)
        return v.k == 2 && v.n != 0;
    if (v.p[0] == '[' || v.p[0] == '{')
        return *P_jsp(v.p + 1, v.p + v.n) != v.p[v.n - 1];
    if (v.p[0] == 't' || v.p[0] == 'f')
        return v.p[0] == 't';
    /* Serial (rule 9): a scan of the digits before the exponent */
    for (i = 0; i < v.n && v.p[i] != 'e' && v.p[i] != 'E'; i++)  /* a number: not zero */
        if (v.p[i] >= '1' && v.p[i] <= '9')
            return true;
    return false;
}
""")

_helper("jtest", (), r"""
/* Jinja's test of v: mapping (what 0: an object, a dict), iterable or
 * sequence (1, 2: an array, an object, a list, a dict, a string,
 * undefined), number (3: a number, a bool), boolean (4: true, false),
 * integer (5: a number without fraction or exponent), float (6: one
 * with), true, false (7, 8: JSON's); of a generator only iterable. */
static bool P_jtest(struct P_v v, int what)
{
    size_t i;
    if (v.k == -2)
        return what == 1;
    if (what >= 7)
        return v.k == 3 && v.p[0] == (what == 7 ? 't' : 'f');
    if (what >= 4) {
        if (v.k != 3 || v.p[0] == '{' || v.p[0] == '[' || v.p[0] == 'n')
            return false;
        if (v.p[0] == 't' || v.p[0] == 'f')
            return what == 4;
        for (i = 0; i < v.n && v.p[i] != '.' && v.p[i] != 'e' && v.p[i] != 'E'; i++)
            ;
        return what == (i == v.n ? 5 : 6);
    }
    if (what == 3)
        return v.k == 3 && v.p[0] != '{' && v.p[0] != '[' && v.p[0] != 'n';
    if (v.k >= 4)
        return v.k == 5 || what != 0;
    if (v.k == 3)
        return v.p[0] == '{' || (what != 0 && v.p[0] == '[');
    return what != 0 && (v.k == 0 || v.k == 2);
}
""")

_helper("jlen", ("jcount",), r"""
/* Jinja's length of v: an array's, an object's, a list's, a dict's items,
 * a string's code points (beyond 2147483647 the error flag); of undefined
 * 0; else Python's error (the error flag). */
static long P_jlen(struct P_out *o, struct P_v v)
{
    size_t i, n = 0;
    if (v.k >= 4 && v.n <= 2147483647UL)
        return (long)v.n;
    if (v.k == 3 && (v.p[0] == '[' || v.p[0] == '{'))
        return (long)P_jcount(v);
    if (v.k == 2) {
        for (i = 0; i < v.n; i++)
            n += ((unsigned char)v.p[i] & 0xC0) != 0x80;
        if (n <= 2147483647UL)
            return (long)n;
    }
    if (v.k != 0)
        o->err = true;
    return 0;
}
""")

_helper("jfor", ("jcount",), r"""
/* The items of a for over v: an array's, a list's elements, an object's,
 * a dict's keys, a string's characters (code points: its lead bytes; valid UTF-8, see
 * P_jvalid; beyond 2^31 - 1 the error flag); of undefined none, else
 * Python's error (the error flag). */
static size_t P_jfor(struct P_out *o, struct P_v v)
{
    size_t i, n = 0;
    if (v.k >= 4)  /* a list's items, a dict's keys */
        return v.n;
    if (v.k == 3 && (v.p[0] == '[' || v.p[0] == '{'))
        return P_jcount(v);
    if (v.k == 2) {
        for (i = 0; i < v.n; i++)
            n += ((unsigned char)v.p[i] & 0xC0) != 0x80;
        if (n <= 2147483647UL)
            return n;
        o->err = true;  /* (beyond loop's ints) */
        return 0;
    }
    if (v.k != 0)
        o->err = true;
    return 0;
}
""")

_helper("junpack", ("jfor", "jfirst", "jnext", "jitem"), r"""
/* Element k of the item v of a for unpacking it to n names: an array's, a
 * list's element, an object's, a dict's key, a string's character; of
 * another count of elements (checked at the item: see _json_for) the
 * error flag and undefined. */
static struct P_v P_junpack(struct P_out *o, struct P_v v, size_t k, size_t n)
{
    struct P_v u = {0, 0, 0};
    const char *s;
    if (P_jfor(o, v) != n || k >= n) {
        o->err = true;
        return u;
    }
    /* Serial (rule 9): each element's place follows from the one before. */
    for (s = P_jfirst(v); k > 0; k--)
        s = P_jnext(v, s);
    return P_jitem(o, v, s);
}
""")

_helper("jitems", ("jcount",), r"""
/* The members of v.items() in a for: of an object, a dict their count, else
 * Python's error (no items(); of undefined Jinja's: the error flag). */
static size_t P_jitems(struct P_out *o, struct P_v v)
{
    if (v.k == 5)
        return v.n;
    if (v.k == 3 && v.p[0] == '{')
        return P_jcount(v);
    o->err = true;
    return 0;
}
""")

_helper("jmember", ("jsp", "jend", "jval"), r"""
/* The value of the member of object (dict) v whose key is at s. */
static struct P_v P_jmember(struct P_out *o, struct P_v v, const char *s)
{
    const char *e = v.p + v.n, *x;
    if (v.k == 5)  /* the item after the key */
        return ((const struct P_v *)(const void *)s)[1];
    x = P_jsp(P_jsp(P_jend(s, e), e) + 1, e);
    return P_jval(o, x, P_jend(x, e));
}
""")

_helper("jfirst", ("jsp",), r"""
/* The first item of a for over v (see P_jfor; it has one). */
static const char *P_jfirst(struct P_v v)
{
    return v.k == 2 || v.k >= 4 ? v.p : P_jsp(v.p + 1, v.p + v.n);
}
""")

_helper("jitem", ("jval", "jstr", "jend", "jnext"), r"""
/* The item at s of a for over v: an array's element, an object's key, a
 * string's character. */
static struct P_v P_jitem(struct P_out *o, struct P_v v, const char *s)
{
    struct P_v u;
    if (v.k >= 4)  /* a list's item, a dict's key */
        return *(const struct P_v *)(const void *)s;
    if (v.k == 2) {
        u.p = s;
        u.n = (size_t)(P_jnext(v, s) - s);
        u.k = 2;
        return u;
    }
    if (v.p[0] == '{')
        return P_jstr(o, s);
    return P_jval(o, s, P_jend(s, v.p + v.n));
}
""")

_helper("jnum", ("put", "jdec"), r"""
/* A (valid, see P_jvalid) JSON number as Python prints it: an int as is
 * (-0 as 0); a float its repr: its significant digits (see P_jdec), with
 * the point among them, or 0.000 before them, or zeros and .0 after them;
 * of 1e16 or more, below 0.0001 one digit, the point, the others, e, the
 * exponent's sign and at least two digits. */
static void P_jnum(struct P_out *w, const char *s, size_t n)
{
    struct P_num m;
    char buf[8];
    size_t i, k = 0;
    long x;
    (void)P_jdec(s, n, &m);
    if (!m.flt) {
        if (n == 2 && s[0] == '-' && s[1] == '0')
            P_put(w, "0", 1);
        else
            P_put(w, s, n);
        return;
    }
    if (m.neg)
        P_put(w, "-", 1);
    if (m.n == 0) {
        P_put(w, "0.0", 3);
        return;
    }
    /* Serial (rule 9): the digits in turn, at most 15 and 322 zeros */
    if (m.x > 16 || m.x < -3) {
        P_put(w, m.d, 1);
        if (m.n > 1)
            P_put(w, ".", 1);
        for (i = 1; i < m.n; i++)
            P_put(w, m.d + i + (i >= m.dot), 1);
        x = m.x - 1;
        P_put(w, x < 0 ? "e-" : "e+", 2);
        x = x < 0 ? -x : x;
        do {
            buf[sizeof buf - 1 - k++] = (char)('0' + x % 10);
            x /= 10;
        } while (x > 0 || k < 2);
        P_put(w, buf + sizeof buf - k, k);
        return;
    }
    if (m.x <= 0) {
        P_put(w, "0.", 2);
        for (x = m.x; x < 0; x++)
            P_put(w, "0", 1);
    }
    for (i = 0; i < m.n || (long)i < m.x; i++) {
        if ((long)i == m.x && m.x > 0)
            P_put(w, ".", 1);
        P_put(w, i < m.n ? m.d + i + (i >= m.dot) : "0", 1);
    }
    if ((long)m.n <= m.x)
        P_put(w, ".0", 2);
}
""")

def _npr_table() -> str:
    """The code points from U+0080 Python's str.isprintable rules out, as
    ranges (first, last), each two 3-byte big-endian values: C text."""
    ranges, start = [], None
    for c in range(0x80, 0x110000):
        if not chr(c).isprintable():
            start = c if start is None else start
        elif start is not None:
            ranges.append((start, c - 1))
            start = None
    if start is not None:
        ranges.append((start, 0x10FFFF))
    data = [b for r in ranges for x in r for b in (x >> 16, x >> 8 & 255, x & 255)]
    lines = [", ".join(str(b) for b in data[i:i + 24]) for i in range(0, len(data), 24)]
    return f"#define P_NPR {len(ranges)}\n" + "static const unsigned char P_npr[] = {\n    " \
        + ",\n    ".join(lines) + "\n};\n"


_helper("pyesc", ("put", "jchar", "u8", "utf8"), "\n" + _npr_table() + r"""
/* Whether code point c (>= 0x80) is printable as Python's str.isprintable
 * says (of the generator's Python: its Unicode version). */
static bool P_pyprint(unsigned long c)
{
    size_t lo = 0, hi = P_NPR, m;
    const unsigned char *r;
    while (lo < hi) {
        m = lo + (hi - lo) / 2;
        r = P_npr + 6 * m;
        if (c < ((unsigned long)r[0] << 16 | (unsigned long)r[1] << 8 | r[2]))
            hi = m;
        else if (c > ((unsigned long)r[3] << 16 | (unsigned long)r[4] << 8 | r[5]))
            lo = m + 1;
        else
            return false;
    }
    return true;
}

/* A string as Python's repr writes it: in ' (in " if it has a ' and no "),
 * \\, the quote, \t \n \r escaped, other characters not printable \xhh,
 * \uhhhh, \Uhhhhhhhh: raw, the JSON string s (n bytes, valid), else s n
 * bytes of UTF-8 (valid). */
static void P_pyesc(struct P_out *w, const char *s, size_t n, bool raw)
{
    static const char hex[] = "0123456789abcdef";
    const char *e = s + n, *t;
    char b[10], q = '\'';
    bool sq = false, dq = false;
    unsigned long c;
    size_t len, m;
    int i;
    if (raw) {
        s++;
        e--;
    }
    for (t = s; t < e; t += len) {
        c = raw ? P_jchar(t, &len) : P_u8(t, &len);
        sq = sq || c == '\'';
        dq = dq || c == '"';
    }
    if (sq && !dq)
        q = '"';
    P_put(w, &q, 1);
    for (; s < e; s += len) {
        c = raw ? P_jchar(s, &len) : P_u8(s, &len);
        b[0] = '\\';
        m = 2;
        if (c == '\\' || c == (unsigned long)q)
            b[1] = (char)c;
        else if (c == '\t' || c == '\n' || c == '\r')
            b[1] = c == '\t' ? 't' : c == '\n' ? 'n' : 'r';
        else if (c < 0x20 || c == 0x7F || (c >= 0x80 && !P_pyprint(c))) {
            b[1] = c < 0x100 ? 'x' : c < 0x10000 ? 'u' : 'U';
            for (i = c < 0x100 ? 4 : c < 0x10000 ? 12 : 28; i >= 0; i -= 4)
                b[m++] = hex[c >> i & 15];
        } else
            m = P_utf8(c, b);
        P_put(w, b, m);
    }
    P_put(w, &q, 1);
}
""")

_helper("pyrepr", ("pyesc", "jnum", "jsp", "jend"), r"""
/* Python's repr of v written to w (of a list or dict built at render time
 * its items in turn: undefined "Undefined"); of a method Python's error
 * (o's error flag). */
static void P_pyrepr(struct P_out *w, struct P_out *o, struct P_v v)
{
    const char *s = v.p, *e = v.p + v.n, *t;
    const struct P_v *it;
    size_t i;
    if (v.k < 0) {
        o->err = true;
        return;
    }
    if (v.k == 0 || v.k == 1) {
        P_put(w, v.k == 0 ? "Undefined" : "None", v.k == 0 ? 9 : 4);
        return;
    }
    if (v.k == 2) {
        P_pyesc(w, v.p, v.n, false);
        return;
    }
    if (v.k >= 4) {  /* a list (its items), a dict (its keys, strings, and values) */
        it = (const struct P_v *)(const void *)v.p;
        P_put(w, v.k == 5 ? "{" : "[", 1);
        for (i = 0; i < v.n; i++) {
            if (i > 0)
                P_put(w, ", ", 2);
            if (v.k == 5) {
                P_pyesc(w, it->p, it->n, false);
                P_put(w, ": ", 2);
                it++;
            }
            P_pyrepr(w, o, *it++);
        }
        P_put(w, v.k == 5 ? "}" : "]", 1);
        return;
    }
    while (s < e) {
        if (*s == '{' || *s == '[' || *s == '}' || *s == ']' || *s == ',' || *s == ':') {
            if (*s == ',' || *s == ':')
                P_put(w, *s == ',' ? ", " : ": ", 2);
            else
                P_put(w, s, 1);
            s = P_jsp(s + 1, e);
            continue;
        }
        t = P_jend(s, e);  /* a string, true, false, null, a number */
        if (*s == '"')
            P_pyesc(w, s, (size_t)(t - s), true);
        else if (*s == 't' || *s == 'f' || *s == 'n')
            P_put(w, *s == 't' ? "True" : *s == 'f' ? "False" : "None", *s == 'f' ? 5 : 4);
        else
            P_jnum(w, s, (size_t)(t - s));
        s = P_jsp(t, e);
    }
}
""")

_helper("pyreprs", ("pyrepr", "alloc"), r"""
/* Python's repr of v as a string (in scratch). */
static struct P_v P_pyreprs(struct P_out *o, struct P_v v)
{
    struct P_out w = {0, 0, 0, false, 0, 0, 0, 0};
    struct P_v r = {0, 0, 2};
    P_pyrepr(&w, o, v);
    r.p = P_alloc(o, w.n);
    if (!r.p)
        return r;
    r.n = w.n;
    w.p = (char *)r.p;
    w.cap = w.n;
    w.n = 0;
    P_pyrepr(&w, o, v);
    return r;
}
""")

_helper("jput", ("put_v", "jnum", "pyrepr"), r"""
/* Jinja's str() of v written: a string, none, undefined, True, False, a
 * number; of an array, an object, a list, a dict Python's repr; of a
 * method Python's (the error flag). */
static void P_jput(struct P_out *o, struct P_v v)
{
    if (v.k >= 4 || v.k < 0 || (v.k == 3 && (v.p[0] == '[' || v.p[0] == '{')))
        P_pyrepr(o, o, v);
    else if (v.k != 3)
        P_put_v(o, v);
    else if (v.p[0] == 't')
        P_put(o, "True", 4);
    else if (v.p[0] == 'f')
        P_put(o, "False", 5);
    else
        P_jnum(o, v.p, v.n);
}
""")

_helper("jsv", ("pyreprs", "jdec"), r"""
/* Jinja's str() of v as a string (as P_jput writes it; a view of v's text
 * or a constant, of an array, an object, a list, a dict Python's repr in
 * scratch); of a method Python's error (the error flag, undefined). */
static struct P_v P_jsv(struct P_out *o, struct P_v v)
{
    static const struct P_v none = {"None", 4, 2}, yes = {"True", 4, 2}, no = {"False", 5, 2},
                            zero = {"0", 1, 2}, empty = {"", 0, 2};
    size_t dot, end;
    struct P_num m;
    if (v.k == 2)
        return v;
    if (v.k == 1)
        return none;
    if (v.k >= 4 || (v.k == 3 && (v.p[0] == '[' || v.p[0] == '{')))
        return P_pyreprs(o, v);
    if (v.k != 3) {
        if (v.k != 0)
            o->err = true;
        return empty;
    }
    if (v.p[0] == 't' || v.p[0] == 'f')
        return v.p[0] == 't' ? yes : no;
    if (v.n == 2 && v.p[0] == '-' && v.p[1] == '0')
        return zero;
    (void)P_jdec(v.p, v.n, &m);
    /* Serial (rule 9): scans of the number's text for an exponent, the point */
    for (end = 0; end < v.n && v.p[end] != 'e' && v.p[end] != 'E'; end++)
        ;
    if (m.flt && (end < v.n || m.x > 16 || m.x < -3))
        return P_pyreprs(o, v);  /* (an exponent, Python's repr one: see P_jnum) */
    for (dot = 0; dot < v.n && v.p[dot] != '.'; dot++)
        ;
    for (end = v.n; dot < v.n && end > dot + 2 && v.p[end - 1] == '0'; end--)
        ;
    v.n = end;
    v.k = 2;
    return v;
}
""")

_helper("js", (), r"""
/* v where the template takes a string: of an array, an object, a list, a
 * dict, a number, a bool, a method not translated, or Python's error (the
 * error flag). */
static struct P_v P_js(struct P_out *o, struct P_v v)
{
    if (v.k >= 3 || v.k < 0) {
        o->err = true;
        v.k = 0;
        v.n = 0;
    }
    return v;
}
""")

_helper("jdec", (), r"""
/* A JSON number or bool (n bytes; validated, see P_jvnum) as its decimal
 * value: *neg its sign (of -0 too), m->flt a float (a fraction, an
 * exponent), its significant digits (the first non-zero to the last: m->n
 * digits at m->d, a point among them skipped: digit i at d[i + (i >=
 * dot)]) and the exponent m->x (the value 0.D times 10^x); zero no digits;
 * a bool 1 or 0.  Else (a string, none, an array, an object) false. */
struct P_num {
    const char *d;
    size_t n, dot;
    long x;
    bool neg, flt;
};

static bool P_jdec(const char *s, size_t n, struct P_num *m)
{
    const char *e = s + n, *ie, *f0 = NULL, *fe, *t, *first = NULL, *last = NULL;
    long ex = 0;
    bool eneg = false;
    m->d = s;
    m->n = m->dot = 0;
    m->x = 0;
    m->neg = m->flt = false;
    if (s[0] == 't' || s[0] == 'f') {
        if (s[0] == 't') {
            m->d = "1";
            m->n = m->dot = 1;
            m->x = 1;
        }
        return true;
    }
    if (s[0] != '-' && (s[0] < '0' || s[0] > '9'))
        return false;
    if (s[0] == '-') {
        m->neg = true;
        s++;
    }
    /* Serial (rule 9): scans of the int part, the fraction, the exponent */
    for (t = s; t < e && *t >= '0' && *t <= '9'; t++)
        ;
    ie = fe = t;
    if (t < e && *t == '.') {
        f0 = ++t;
        while (t < e && *t >= '0' && *t <= '9')
            t++;
        fe = t;
        m->flt = true;
    }
    if (t < e && (*t == 'e' || *t == 'E')) {
        m->flt = true;
        if (++t < e && (*t == '+' || *t == '-'))
            eneg = *t++ == '-';
        for (; t < e; t++)
            if (ex < 100000)
                ex = ex * 10 + (*t - '0');
    }
    /* Serial (rule 9): a scan of the digits for the first, last non-zero */
    for (t = s; t < fe; t++)
        if (*t >= '1' && *t <= '9') {
            if (!first)
                first = t;
            last = t;
        }
    if (!first)
        return true;
    m->d = first;
    m->n = (size_t)(last - first + 1);
    m->dot = m->n;
    if (first < ie) {
        m->x = (long)(ie - first);
        if (last > ie) {  /* the point among the digits */
            m->dot = (size_t)(ie - first);
            m->n--;
        }
    } else {
        m->x = -(long)(first - f0);
    }
    m->x += eneg ? -ex : ex;
    return true;
}
""")

_helper("numcmp", ("jdec",), r"""
/* Python's order of two numbers (see P_jdec): -1, 0, 1 by value (exact: a
 * float as validated orders as its decimal value, see P_jvnum). */
static int P_numcmp(const struct P_num *a, const struct P_num *b)
{
    int sa = a->n == 0 ? 0 : a->neg ? -1 : 1, sb = b->n == 0 ? 0 : b->neg ? -1 : 1, c = 0;
    size_t i;
    char da, db;
    if (sa != sb)
        return sa < sb ? -1 : 1;
    if (sa == 0)
        return 0;
    if (a->x != b->x)
        c = a->x > b->x ? 1 : -1;
    /* Serial (rule 9): the digits to the first difference */
    for (i = 0; c == 0 && i < a->n && i < b->n; i++) {
        da = a->d[i + (i >= a->dot)];
        db = b->d[i + (i >= b->dot)];
        c = da == db ? 0 : da > db ? 1 : -1;
    }
    if (c == 0 && a->n != b->n)  /* (no trailing zeros: the longer the larger) */
        c = a->n > b->n ? 1 : -1;
    return sa < 0 ? -c : c;
}
""")

_helper("jdec_eq", ("jdec", "numcmp"), r"""
/* Two JSON numbers or bools: Python's == of their values. */
static bool P_jdec_eq(const char *s, size_t n, const char *t, size_t m, bool *num)
{
    struct P_num a, b;
    *num = P_jdec(s, n, &a) && P_jdec(t, m, &b);
    return *num && P_numcmp(&a, &b) == 0;
}
""")

_helper("jeq1", ("eq", "jdec_eq"), r"""
/* Python's v == w of two values not both containers (see P_jeq): a number,
 * a bool, an array, an object never equals a string, none, undefined; two
 * numbers or bools by their value (1 == 1.0, True == 1); a container never
 * equals a scalar; a method never equals another value, two not translated
 * (the error flag). */
static bool P_jeq1(struct P_out *o, struct P_v v, struct P_v w)
{
    bool num, eq;
    if (v.k < 0 || w.k < 0) {
        if (v.k < 0 && w.k < 0)
            o->err = true;
        return false;
    }
    if (v.k == 3 && w.k == 3) {
        if (P_eq(v, w))
            return true;
        eq = P_jdec_eq(v.p, v.n, w.p, w.n, &num);
        return num && eq;
    }
    return P_eq(v, w);
}
""")

_helper("jcont", (), r"""
/* v a list (an array): 1, a dict (an object): 2, else 0. */
static int P_jcont(struct P_v v)
{
    if (v.k == 4 || v.k == 5)
        return v.k - 3;
    if (v.k == 3 && (v.p[0] == '[' || v.p[0] == '{'))
        return v.p[0] == '[' ? 1 : 2;
    return 0;
}
""")

_helper("jmsg", ("vitems",), r"""
/* The dict v a message's (see P_msgv: its keys P_mnames', of none set p
 * P_mnames); where the render holds no message as a value none. */
#define P_JEQ_MSGS 0
#if P_JEQ_MSGS
static bool P_jmsg(struct P_v v)
{
    size_t f;
    if (v.k != 5)
        return false;
    if (v.n == 0)
        return v.p == (const char *)(const void *)P_mnames;
    for (f = 0; f < sizeof P_mnames / sizeof P_mnames[0]; f++)
        if (P_vitems(v)[0].p == P_mnames[f].p)
            return true;
    return false;
}
#else
#define P_jmsg(v) false
#endif
""")

_helper("jeq", ("jeq1", "jcont", "jmsg", "jcount", "jnext", "jval", "jstr", "jkeyis", "dkey",
                "vitems"), r"""
/* Python's v == w (one a template value of the tools, built at the render):
 * of two scalars P_jeq1; a list never equals a dict, a container never a
 * scalar; two lists (arrays) of as many items each item equal to the other's
 * at its index, two dicts (objects) of as many keys each key's value equal
 * to the other's value of that key (in any order; a key the other lacks:
 * not equal); the first unequal item decides (as Python's, the rest
 * unread).  Itself equal (Python's identity, as of its ==).  No recursion:
 * the containers compared (both of items) are a stack, at most P_JEQ_DEPTH
 * deep (deeper: not translated, the error flag; a value of the tools at
 * most 64).
 * Serial (rule 9): the items in turn, the first unequal ends the walk; a
 * key of a looked up in b by a scan (of an object, a dict at most 4096
 * keys: n (n + 1) / 2 keys passed at most, each its value's text).  A
 * message's dict (P_msgv: of the fields the template reads, the C API
 * drops the others; its keys P_mnames') and another dict, not itself: not
 * translated (the error flag; P_JEQ_MSGS 1 where the render holds a
 * message as a value, see helpers). */
#define P_JEQ_DEPTH 80
static bool P_jeq(struct P_out *o, struct P_v v, struct P_v w)
{
    struct {
        struct P_v a, b;  /* the two containers */
        const char *s;    /* of an array, an object a: its item at i */
        const char *t;    /* of an array b (a a list): its item at i */
        size_t i, n;      /* the item, of n */
    } st[P_JEQ_DEPTH];
    const char *t, *e;
    size_t top = 0, j;
    int c;
    bool eq;
    for (;;) {
        c = P_jcont(v);
        if (v.k >= 0 && v.k == w.k && v.p == w.p && v.n == w.n && (v.k != 5 || v.n > 0))
            eq = true;  /* (itself; of no pairs maybe a message's, see P_msgv) */
        else if (c == 0 || P_jcont(w) == 0)
            eq = P_jeq1(o, v, w);  /* (a container and a scalar: never) */
        else if (c != P_jcont(w))
            eq = false;
        else if (P_JEQ_MSGS && c == 2 && (P_jmsg(v) || P_jmsg(w))) {
            o->err = true;  /* (a message's dict: its other fields unknown) */
            return false;
        } else {
            j = v.k >= 4 ? v.n : P_jcount(v);
            eq = j == (w.k >= 4 ? w.n : P_jcount(w));
            if (eq && j > 0) {  /* (else no frame: of other counts, empty) */
                if (top == P_JEQ_DEPTH) {
                    o->err = true;
                    return false;
                }
                st[top].a = v;
                st[top].b = w;
                st[top].i = 0;
                st[top].n = j;
                st[top].s = v.k >= 4 ? 0 : P_jsp(v.p + 1, v.p + v.n);
                st[top].t = w.k >= 4 ? 0 : P_jsp(w.p + 1, w.p + w.n);
                top++;
                goto item;
            }
        }
        for (;;) {  /* the container compared: its next item */
            if (!eq || top == 0)
                return eq;
            st[top - 1].i++;
            if (st[top - 1].a.k < 4)
                st[top - 1].s = P_jnext(st[top - 1].a, st[top - 1].s);
            if (st[top - 1].b.k < 4 && P_jcont(st[top - 1].b) == 1)
                st[top - 1].t = P_jnext(st[top - 1].b, st[top - 1].t);
            if (st[top - 1].i < st[top - 1].n)
                break;
            top--;  /* (all equal) */
        }
    item:  /* v, w: the items at i of the containers at top - 1 */
        if (P_jcont(st[top - 1].a) == 1) {
            if (st[top - 1].a.k == 4) {
                v = P_vitems(st[top - 1].a)[st[top - 1].i];
            } else {
                e = st[top - 1].a.p + st[top - 1].a.n;
                v = P_jval(o, st[top - 1].s, P_jend(st[top - 1].s, e));
            }
            if (st[top - 1].b.k == 4) {
                w = P_vitems(st[top - 1].b)[st[top - 1].i];
            } else {
                e = st[top - 1].b.p + st[top - 1].b.n;
                w = P_jval(o, st[top - 1].t, P_jend(st[top - 1].t, e));
            }
            continue;
        }
        if (st[top - 1].a.k == 5) {  /* the key, its value */
            w = P_vitems(st[top - 1].a)[2 * st[top - 1].i];
            v = P_vitems(st[top - 1].a)[2 * st[top - 1].i + 1];
        } else {
            e = st[top - 1].a.p + st[top - 1].a.n;
            w = P_jstr(o, st[top - 1].s);
            t = P_jsp(P_jsp(P_jend(st[top - 1].s, e), e) + 1, e);
            v = P_jval(o, t, P_jend(t, e));
        }
        if (st[top - 1].b.k == 5) {  /* the other's value of that key */
            if (!P_dkey(st[top - 1].b, w.p, w.n, &j))
                return false;
            w = P_vitems(st[top - 1].b)[2 * j + 1];
        } else {
            e = st[top - 1].b.p + st[top - 1].b.n;
            for (t = P_jsp(st[top - 1].b.p + 1, e); *t == '"' && !P_jkeyis(t, w.p, w.n);
                 t = P_jnext(st[top - 1].b, t))
                ;
            if (*t != '"')
                return false;
            t = P_jsp(P_jsp(P_jend(t, e), e) + 1, e);
            w = P_jval(o, t, P_jend(t, e));
        }
    }
}
""")

_helper("jeqc", ("jdec_eq",), r"""
/* Python's v == k (v a template value of the tools, k an int, a bool or a
 * float constant: its JSON text, n bytes; a float's a decimal, see emit's
 * _num_text): a string, none, undefined, an array, an object never equal;
 * numbers and bools by their value (True == 1, 2.0 == 2, -0 == 0). */
static bool P_jeqc(struct P_v v, const char *k, size_t n)
{
    bool num;
    return v.k == 3 && P_jdec_eq(v.p, v.n, k, n, &num);
}
""")

_helper("jlong", (), r"""
/* An int known at the render as a value: its JSON text (decimal) at the top
 * end of scratch (taken off its capacity: the items below stay contiguous,
 * see P_lcat); -2147483648 (an int maybe undefined: see emit) undefined.
 * Scratch full: the render returns (size_t)-1 (the value 0). */
static struct P_v P_jlong(struct P_out *o, long x)
{
    char buf[12], *s;
    size_t n = 0;
    unsigned long m = x < 0 ? 0UL - (unsigned long)x : (unsigned long)x;
    struct P_v v = {"0", 1, 3};
    if (x == -2147483647L - 1)
        return (struct P_v){0, 0, 0};
    do {
        buf[sizeof buf - 1 - n++] = (char)('0' + m % 10);
        m /= 10;
    } while (m > 0);
    if (x < 0)
        buf[sizeof buf - 1 - n++] = '-';
    if (n > o->sc - o->sn) {
        o->n = (size_t)-1;
        return v;
    }
    o->sc -= n;
    s = o->sp + o->sc;
    for (m = 0; m < n; m++)
        s[m] = buf[sizeof buf - n + m];
    v.p = s;
    v.n = n;
    return v;
}
""")


_helper("ldec", ("jlong",), r"""
/* The decimal of an int as a string (its text as P_jlong's: x evaluated
 * once, not per digit); an int maybe undefined undefined: "". */
static struct P_v P_ldec(struct P_out *o, long x)
{
    struct P_v v = P_jlong(o, x);
    if (v.p == 0)
        v.p = "";
    v.k = 2;
    return v;
}
""")

# The attributes Jinja's getattr finds on a list, a string (those not
# starting with _: these the sandbox's undefined; see P_jmidx). Fixed (not
# dir(): the C the same of every Python), those of Python 3.13: a superset
# of earlier ones' (a name an earlier Python lacks: not translated).
_LIST_NAMES = ["append", "clear", "copy", "count", "extend", "index", "insert", "pop",
               "remove", "reverse", "sort"]
_STR_NAMES = [
    "capitalize", "casefold", "center", "count", "encode", "endswith", "expandtabs", "find",
    "format", "format_map", "index", "isalnum", "isalpha", "isascii", "isdecimal", "isdigit",
    "isidentifier", "islower", "isnumeric", "isprintable", "isspace", "istitle", "isupper",
    "join", "ljust", "lower", "lstrip", "maketrans", "partition", "removeprefix",
    "removesuffix", "replace", "rfind", "rindex", "rjust", "rpartition", "rsplit", "rstrip",
    "split", "splitlines", "startswith", "strip", "swapcase", "title", "translate", "upper",
    "zfill"]


def _names(tag: str, names: list[str]) -> str:
    """A C table of names: each its bytes, its length."""
    vals = ", ".join(f'{{"{n}", {len(n)}}}' for n in names)
    return f"static const struct P_name P_{tag}names[{len(names)}] = {{{vals}}};"


_helper("jmidx", (), r"""
/* A name: its bytes, its length. */
struct P_name {
    const char *s;
    size_t n;
};

""" + _names("list", _LIST_NAMES) + "\n" + _names("str", _STR_NAMES) + r"""

/* v (a template value of the tools) as an index of the messages (str: of a
 * string) by Jinja's getitem of a list (a string): an int (a bool 1 or 0)
 * its value; a decimal (Python's float), none, undefined, a list, a dict,
 * an array, an object, a method (Python's TypeError: Jinja's undefined) and
 * an int beyond [-2147483647, 2147483647] (out of range) -2147483647 - 1
 * (out of range: undefined, see P_at, P_char); a string Jinja's getattr: a
 * name the list (the string) lacks -2147483647 - 1 (undefined), else (a
 * method; a name starting with _, the sandbox's) not translated, the error
 * flag. */
static long P_jmidx(struct P_out *o, struct P_v v, bool str)
{
    const struct P_name *t = str ? P_strnames : P_listnames;
    size_t m = str ? sizeof P_strnames / sizeof *P_strnames
                   : sizeof P_listnames / sizeof *P_listnames;
    size_t i, j;
    long x = 0;
    bool neg;
    if (v.k == 2) {
        if (v.n > 0 && v.p[0] == '_')
            o->err = true;
        /* Each name compared on its own (independent; the inner compare a
         * byte loop to the first difference: Serial (rule 9), at most
         * v.n + 1 bytes a name). */
        for (i = 0; i < m; i++) {
            for (j = 0; j < v.n && j < t[i].n && v.p[j] == t[i].s[j]; j++)
                ;
            if (j == v.n && j == t[i].n)
                o->err = true;
        }
        return -2147483647L - 1;
    }
    if (v.k != 3 || v.n == 0)
        return -2147483647L - 1;
    if (v.p[0] == 't' || v.p[0] == 'f')
        return v.p[0] == 't';
    neg = v.p[0] == '-';
    for (i = neg; i < v.n; i++) {
        if (v.p[i] < '0' || v.p[i] > '9' || x > (2147483647L - (v.p[i] - '0')) / 10)
            return -2147483647L - 1;  /* (a decimal, an exponent: not an int; beyond) */
        x = x * 10 + (v.p[i] - '0');
    }
    return i == (size_t)neg ? -2147483647L - 1 : neg ? -x : x;
}
""")

_helper("jint", (), r"""
/* v (a template value of the tools) where Python adds an int: an int (a
 * bool 1 or 0) its value; a decimal (Python's float) or an int beyond
 * [-2147483647, 2147483647] not translated, another value Python's error:
 * the error flag and 0. */
static long P_jint(struct P_out *o, struct P_v v)
{
    size_t i = 0;
    long x = 0;
    bool neg;
    if (v.k == 3 && v.n > 0 && (v.p[0] == 't' || v.p[0] == 'f'))
        return v.p[0] == 't';
    neg = v.k == 3 && v.n > 0 && v.p[0] == '-';
    i = neg;
    if (v.k != 3 || i == v.n)
        goto fail;
    for (; i < v.n; i++) {
        if (v.p[i] < '0' || v.p[i] > '9' || x > (2147483647L - (v.p[i] - '0')) / 10)
            goto fail;
        x = x * 10 + (v.p[i] - '0');
    }
    return neg ? -x : x;
fail:
    o->err = true;
    return 0;
}
""")

_helper("jtoint", ("jdec", "jcont"), r"""
/* Jinja's int of v (a template value of the tools): of a number its int (a
 * float truncated toward 0: of its decimal, exact, a float's decimal not
 * across an int from its value, see P_jvnum, emit's _num_text), of a bool
 * 1 or 0, of a string, none as of a string (P_toint), of a list, a dict
 * the default d; of undefined Jinja's error (the error flag).  The error
 * flag where it is not an int of 32 bits. */
static long P_jtoint(struct P_out *o, struct P_v v, long d)
{
    struct P_num m;
    long x = 0, c;
    size_t i;
    if (v.k == 1 || v.k == 2)
        return P_toint(o, v, d);
    if (v.k >= 4 || (v.k == 3 && P_jcont(v) != 0))
        return d;
    if (v.k != 3 || !P_jdec(v.p, v.n, &m) || m.x > 10)
        goto fail;
    /* Serial (rule 9): the digits of its int part, first first */
    for (i = 0; m.x > 0 && i < (size_t)m.x; i++) {
        c = i < m.n ? m.d[i + (i >= m.dot)] - '0' : 0;
        if (x > (2147483647L - c) / 10)
            goto fail;
        x = x * 10 + c;
    }
    return m.neg ? -x : x;
fail:
    o->err = true;
    return 0;
}
""")

_helper("iabs", (), r"""
/* Python's abs of an int x (of ours: within [-2147483647, 2147483647]). */
static long P_iabs(long x)
{
    return x < 0 ? -x : x;
}
""")

_helper("jabs", ("jcont",), r"""
/* Python's abs of v (a template value of the tools): of a number its text
 * without its sign (a float stays one, -0.0 0.0), of a bool 1 or 0; else
 * Python's error (the error flag; v). */
static struct P_v P_jabs(struct P_out *o, struct P_v v)
{
    if (v.k == 3 && P_jcont(v) == 0 && v.n > 0 && (v.p[0] == 't' || v.p[0] == 'f')) {
        v.p = v.p[0] == 't' ? "1" : "0";
        v.n = 1;
        return v;
    }
    if (v.k == 3 && P_jcont(v) == 0 && v.n > 1 && v.p[0] == '-') {
        v.p++;
        v.n--;
        return v;
    }
    if (v.k != 3 || P_jcont(v) != 0 || v.p[0] == 'n')
        o->err = true;
    return v;
}
""")

_helper("jfloat", ("jdec", "jcont", "alloc"), r"""
/* Jinja's float of v (a template value of the tools): of a float itself;
 * of an int below 1e16 of at most 15 significant digits its float (exact:
 * its digits times 5^k below 2^53), its text and ".0" (in scratch; -0
 * 0.0); of a bool 1.0 / 0.0; of none, a list, a dict the default d (a
 * number, itself); of undefined Jinja's error; of a string, a larger int
 * not translated (the error flag). */
static struct P_v P_jfloat(struct P_out *o, struct P_v v, struct P_v d)
{
    struct P_v r = {"0.0", 3, 3};
    struct P_num m;
    char *s;
    size_t i;
    if (v.k == 1 || v.k >= 4 || (v.k == 3 && P_jcont(v) != 0))
        return d;
    if (v.k == 3 && (v.p[0] == 't' || v.p[0] == 'f')) {
        r.p = v.p[0] == 't' ? "1.0" : "0.0";
        return r;
    }
    if (v.k != 3 || !P_jdec(v.p, v.n, &m) || (!m.flt && (m.n > 15 || m.x > 16))) {
        o->err = true;
        return r;
    }
    if (m.flt)
        return v;
    if (m.n == 0)
        return r;
    s = P_alloc(o, v.n + 2);
    if (s == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < v.n; i++)  /* Serial (rule 9): a copy */
        s[i] = v.p[i];
    s[v.n] = '.';
    s[v.n + 1] = '0';
    r.p = s;
    r.n = v.n + 2;
    return r;
}
""")

_helper("jround", ("jdec", "alloc"), r"""
/* Python's round of v (a template value of the tools) to p >= 0 digits
 * after the point: of an int itself, of a bool 1 / 0; of a float its
 * decimal (see P_jdec: the repr's digits) rounded, a tie of the text to
 * the even digit where the double is the tie (its digits D times 10^-q
 * with D / 5^q an int), else up where the double is above it (D / 5^q to
 * 53 bits rounded up), down where below; of q > 27 (5^q beyond 63 bits)
 * not translated; the result as
 * "0.<digits>e<x>" in scratch (written as its repr, see P_jnum; zero 0.0
 * with its sign); of none, a string, a list, a dict, undefined Python's
 * error (the error flag). */
static struct P_v P_jround(struct P_out *o, struct P_v v, long p)
{
    struct P_v r = {"0", 1, 3};
    struct P_num m;
    char *s, buf[8];
    size_t k, i, j, b = 0;
    long x;
    unsigned long long d = 0, f = 1, t;
    int bits = 0;
    bool up = false;
    char c;
    if (v.k == 3 && (v.p[0] == 't' || v.p[0] == 'f')) {
        r.p = v.p[0] == 't' ? "1" : "0";
        return r;
    }
    if (v.k != 3 || !P_jdec(v.p, v.n, &m)) {
        o->err = true;
        return r;
    }
    if (!m.flt || m.n == 0 || m.x + p >= (long)m.n)
        return v;  /* an int, zero, no digit to round: itself */
    k = m.x + p > 0 ? (size_t)(m.x + p) : 0;
    if (m.x + p >= 0) {
        c = m.d[k + (k >= m.dot)];
        up = c > '5' || (c == '5' && k + 1 < m.n);
        if (c == '5' && k + 1 == m.n) {  /* a tie of the text */
            if (m.n > 15 || (long)m.n - m.x > 27) {  /* (5^q beyond 63 bits) */
                o->err = true;
                return r;
            }
            for (i = 0; i < m.n; i++)  /* Serial (rule 9): the digits' value */
                d = d * 10 + (unsigned long long)(m.d[i + (i >= m.dot)] - '0');
            for (x = (long)m.n - m.x; x > 0; x--)  /* Serial (rule 9): 5^q */
                f *= 5;
            if (d % f == 0) {  /* the double the tie (D / 5^q below 2^50) */
                up = k > 0 && (m.d[k - 1 + (k - 1 >= m.dot)] - '0') % 2 == 1;
            } else {
                /* The double above or below it: D / 5^q's binary digits
                 * to 53 significant ones, rounded up where the rest
                 * (its remainder d over f) is above a half (never a
                 * half: f odd). */
                for (t = d / f; t > 0; t >>= 1)  /* Serial (rule 9): its bits */
                    bits++;
                d %= f;
                while (bits < 53) {  /* Serial (rule 9): long division */
                    d <<= 1;
                    if (d >= f) {
                        d -= f;
                        bits++;
                    } else if (bits > 0) {
                        bits++;
                    }
                }
                up = 2 * d > f;
            }
        }
    }
    x = m.x;
    if (up) {
        /* Serial (rule 9): the carry, the last kept 9s dropped */
        while (k > 0 && m.d[k - 1 + (k - 1 >= m.dot)] == '9')
            k--;
        if (k == 0)
            x++;
    }
    if (k == 0 && !up) {
        r.p = m.neg ? "-0.0" : "0.0";
        r.n = m.neg ? 4 : 3;
        return r;
    }
    s = P_alloc(o, k + 12);
    if (s == NULL)  /* (scratch full) */
        return r;
    j = 0;
    if (m.neg)
        s[j++] = '-';
    s[j++] = '0';
    s[j++] = '.';
    for (i = 0; i < k; i++)  /* Serial (rule 9): a copy */
        s[j++] = m.d[i + (i >= m.dot)];
    if (up && k == 0)
        s[j++] = '1';
    else if (up)
        s[j - 1]++;
    s[j++] = 'e';
    if (x < 0)
        s[j++] = '-';
    x = x < 0 ? -x : x;
    do {  /* Serial (rule 9): the exponent's digits */
        buf[sizeof buf - 1 - b++] = (char)('0' + x % 10);
        x /= 10;
    } while (x > 0);
    for (i = 0; i < b; i++)  /* Serial (rule 9): a copy */
        s[j++] = buf[sizeof buf - b + i];
    r.p = s;
    r.n = j;
    return r;
}
""")

_helper("jcmpi", ("jdec", "numcmp"), r"""
/* Python's ordering of v (a template value of the tools) and x: of a
 * number or a bool the sign of v - x (by value), else Python's error (the
 * error flag; 0). */
static int P_jcmpi(struct P_out *o, struct P_v v, long x)
{
    char buf[24];
    size_t xn = 0;
    unsigned long m = x < 0 ? 0UL - (unsigned long)x : (unsigned long)x;
    struct P_num a, b;
    if (v.k != 3 || !P_jdec(v.p, v.n, &a)) {
        o->err = true;
        return 0;
    }
    /* Serial (rule 9): x's decimal digits, last first */
    do {
        buf[sizeof buf - 1 - xn++] = (char)('0' + m % 10);
        m /= 10;
    } while (m > 0);
    if (x < 0)
        buf[sizeof buf - 1 - xn++] = '-';
    (void)P_jdec(buf + sizeof buf - xn, xn, &b);
    return P_numcmp(&a, &b);
}
""")

_helper("jcmpv", ("jdec", "numcmp", "jcont", "jlist", "vitems", "jeq"), r"""
/* Python's ordering of a and b (template values of the tools, built at
 * the render): the sign of a - b; of two strings by code point (UTF-8
 * bytes), two numbers or bools by value, two lists by their first unequal
 * items (P_jeq), else by their lengths; else Python's error (the error
 * flag; 0): a string and a number, none, undefined, a dict.  No recursion:
 * of two lists the walk goes on with their first unequal items.  The
 * scratch it takes (arrays' items, see P_jlist) freed at its end; scratch
 * full: the error flag as before (see P_jcmpv).  Serial
 * (rule 9): the bytes, the items in turn up to the first unequal (as
 * Python's, the rest unread). */
static int P_jcmpv1(struct P_out *o, struct P_v a, struct P_v b)
{
    struct P_num x, y;
    const struct P_v *u, *w;
    size_t i;
    for (;;) {
        if (a.k == 2 && b.k == 2) {
            for (i = 0; i < a.n && i < b.n && a.p[i] == b.p[i]; i++)
                ;
            if (i < a.n && i < b.n)
                return (unsigned char)a.p[i] < (unsigned char)b.p[i] ? -1 : 1;
            return a.n == b.n ? 0 : a.n < b.n ? -1 : 1;
        }
        if (a.k == 3 && b.k == 3 && P_jcont(a) == 0 && P_jcont(b) == 0
                && P_jdec(a.p, a.n, &x) && P_jdec(b.p, b.n, &y))
            return P_numcmp(&x, &y);
        if (P_jcont(a) != 1 || P_jcont(b) != 1)
            break;
        a = P_jlist(o, a);
        b = P_jlist(o, b);
        if (o->err)
            return 0;
        u = P_vitems(a);
        w = P_vitems(b);
        for (i = 0; i < a.n && i < b.n && P_jeq(o, u[i], w[i]); i++)
            ;
        if (o->err)
            return 0;
        if (i == a.n || i == b.n)
            return a.n == b.n ? 0 : a.n < b.n ? -1 : 1;
        a = u[i];
        b = w[i];
    }
    o->err = true;
    return 0;
}

/* (scratch full: an operand maybe not built, the render returns
 * (size_t)-1, not the error) */
static int P_jcmpv(struct P_out *o, struct P_v a, struct P_v b)
{
    size_t sn = o->sn, sc = o->sc;
    bool err = o->err;
    int c = P_jcmpv1(o, a, b);
    if (o->n == (size_t)-1)
        o->err = err;
    o->sn = sn;
    o->sc = sc;
    return c;
}
""")

_helper("jminmax", ("mpart", "jlist", "vitems", "jattr", "jidx", "jcmpv", "lower"), r"""
/* The key of the item x of min / max: its attribute (Jinja's getitem of
 * the np parts pt, see P_jattr, P_jidx; none: the item), of a string its
 * lower case (P_lower, in scratch) unless cs.  Serial (rule 9): the parts
 * in turn. */
static struct P_v P_mmkey(struct P_out *o, struct P_v x, bool cs, const struct P_mpart *pt,
                          size_t np)
{
    size_t j;
    for (j = 0; j < np; j++)
        x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                            : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
    return !cs && x.k == 2 ? P_lower(o, x) : x;
}

/* Jinja's min (max: max) of v (a value of the template, built at the
 * render): Python's min of Python's list of v (see P_jlist: of a string its
 * characters, of a dict its keys) by Jinja's key (see P_mmkey), the first
 * of equal keys (see P_jcmpv), the item itself; of an empty list, of
 * undefined undefined; of none, a number, a bool, of keys Python does not
 * order Python's error (the error flag).  The keys in scratch, freed after
 * each comparison. */
static struct P_v P_jminmax(struct P_out *o, struct P_v v, int max, bool cs,
                            const struct P_mpart *pt, size_t np)
{
    struct P_v u = {0, 0, 0}, a, b;
    const struct P_v *w;
    size_t i, best = 0, sn, sc;
    int c;
    v = P_jlist(o, v);
    if (o->err || v.n == 0)  /* (Python's error; empty; scratch full) */
        return u;
    w = P_vitems(v);
    sn = o->sn;
    sc = o->sc;
    (void)P_mmkey(o, w[0], cs, pt, np);  /* (Python's key of each item, of one too) */
    o->sn = sn;
    o->sc = sc;
    if (o->err || o->n == (size_t)-1)
        return u;
    for (i = 1; i < v.n; i++) {  /* Serial (rule 9): Python's, item by item */
        a = P_mmkey(o, w[i], cs, pt, np);
        b = P_mmkey(o, w[best], cs, pt, np);
        if (o->n == (size_t)-1)  /* (scratch full) */
            return u;
        c = P_jcmpv(o, a, b);
        o->sn = sn;
        o->sc = sc;
        if (o->err || o->n == (size_t)-1)
            return u;
        if (max ? c > 0 : c < 0)
            best = i;
    }
    return w[best];
}
""")

_helper("jcmpc", ("jdec", "numcmp"), r"""
/* Python's ordering of v (a template value of the tools) and a float
 * constant (its text, n bytes: see emit's _num_text): of a number or a bool
 * the sign of v - k (by value, exact: see P_jvnum), else Python's error
 * (the error flag; 0). */
static int P_jcmpc(struct P_out *o, struct P_v v, const char *k, size_t n)
{
    struct P_num a, b;
    if (v.k != 3 || !P_jdec(v.p, v.n, &a)) {
        o->err = true;
        return 0;
    }
    (void)P_jdec(k, n, &b);
    return P_numcmp(&a, &b);
}
""")

_helper("jhasi", ("jcmpi", "jdec", "jval", "jnext", "jsp", "jend", "vitems"), r"""
/* Python's x in v of an int x (Jinja's): of a list, an array an item equal
 * by value (a number, a bool; see P_jcmpi), of a dict, an object, undefined
 * false (no key); else Python's error (the error flag).  In no scratch. */
static bool P_jhasi(struct P_out *o, long x, struct P_v v)
{
    const char *s, *e = v.p + v.n;
    size_t i;
    struct P_num m;
    struct P_v u;
    if (v.k == 0 || v.k == 5 || (v.k == 3 && v.p[0] == '{'))
        return false;
    if (v.k == 4 || (v.k == 3 && v.p[0] == '[')) {
        s = v.k == 4 ? 0 : P_jsp(v.p + 1, e);
        for (i = 0; v.k == 4 ? i < v.n : *s != ']'; i++) {
            u = v.k == 4 ? P_vitems(v)[i] : P_jval(o, s, P_jend(s, e));
            if (u.k == 3 && P_jdec(u.p, u.n, &m) && P_jcmpi(o, u, x) == 0)
                return true;
            if (v.k == 3)
                s = P_jnext(v, s);
        }
        return false;
    }
    o->err = true;  /* (in of a string, a number, none: Python's error) */
    return false;
}
""")

_helper("jesc", ("put", "jchar", "u8", "utf8"), r"""
/* A string quoted as json.dumps writes it (Python's escapes, other
 * control characters \u00xx; ensure_ascii: all but printable ASCII
 * \uxxxx, beyond U+FFFF a surrogate pair): raw, the JSON string s (n
 * bytes, valid), else s n bytes of UTF-8 (valid). */
static void P_jesc(struct P_out *w, const char *s, size_t n, bool ascii, bool raw)
{
    static const char hex[] = "0123456789abcdef";
    const char *e = s + n;
    char b[12];
    unsigned long c, u;
    size_t len, m;
    int i;
    if (raw) {
        s++;
        e--;
    }
    P_put(w, "\"", 1);
    for (; s < e; s += len) {
        c = raw ? P_jchar(s, &len) : P_u8(s, &len);
        m = 0;
        b[0] = '\\';
        if (c == '"' || c == '\\') {
            b[1] = (char)c;
            m = 2;
        } else if (c == '\n' || c == '\r' || c == '\t' || c == 8 || c == 12) {
            b[1] = c == '\n' ? 'n' : c == '\r' ? 'r' : c == '\t' ? 't' : c == 8 ? 'b' : 'f';
            m = 2;
        } else if (c < 0x20 || (ascii && c > 0x7E)) {
            u = c > 0xFFFF ? 0xD800 + ((c - 0x10000) >> 10) : c;
            for (;;) {
                b[m++] = '\\';
                b[m++] = 'u';
                for (i = 12; i >= 0; i -= 4)
                    b[m++] = hex[u >> i & 15];
                if (c <= 0xFFFF || m == 12)
                    break;
                u = 0xDC00 + ((c - 0x10000) & 0x3FF);
            }
        } else {
            m = P_utf8(c, b);
        }
        P_put(w, b, m);
    }
    P_put(w, "\"", 1);
}
""")

_helper("jkcmp", ("jchar",), r"""
/* The (valid) JSON strings at a and b compared (decoded: by code point,
 * as Python's str): negative, 0, positive. */
static int P_jkcmp(const char *a, const char *b)
{
    unsigned long x, y;
    size_t la, lb;
    for (a++, b++; *a != '"' && *b != '"'; a += la, b += lb) {
        x = P_jchar(a, &la);
        y = P_jchar(b, &lb);
        if (x != y)
            return x < y ? -1 : 1;
    }
    return (*a != '"') - (*b != '"');
}

/* The strings a and b (UTF-8, valid) compared (by code point: as their
 * bytes): negative, 0, positive. */
static int P_dkcmp(struct P_v a, struct P_v b)
{
    const unsigned char *x = (const unsigned char *)a.p, *y = (const unsigned char *)b.p;
    size_t i;
    for (i = 0; i < a.n && i < b.n; i++)
        if (x[i] != y[i])
            return x[i] < y[i] ? -1 : 1;
    return (a.n > b.n) - (a.n < b.n);
}
""")

_helper("jdump", ("jesc", "jnum", "jsp", "jend", "jkcmp"), r"""
/* json.dumps' new line of indent ind (negative: none) at depth d. */
static void P_jnl(struct P_out *w, long ind, long d)
{
    long i;
    if (ind < 0)
        return;
    P_put(w, "\n", 1);
    for (i = 0; i < ind * d; i++)
        P_put(w, " ", 1);
}

/* json.dumps(sort_keys=True) of the (valid) JSON array or object at s (a
 * text ending at e) at depth d, else as P_jdumpd: an object's members by
 * key (decoded, by code point).  No recursion: the open containers on a
 * stack (at most 64, see P_jvalid). */
static void P_jsorted(struct P_out *w, const char *s, const char *e, long ind, bool ascii,
                      const struct P_v *sep, long d)
{
    const char *open[64], *at[64], *k, *best, *t;  /* at: an array's next item, an
                                                     * object's last key written */
    size_t items[64];
    int top = 0;
    open[0] = s;
    at[0] = NULL;
    items[0] = 0;
    P_put(w, s, 1);
    /* serial: an item at a time (a container's opened on the stack); of an
     * object each item the least key past the one written before, a scan
     * of its members (no memory to sort them in) */
    while (top >= 0) {
        s = open[top];
        best = NULL;
        if (*s == '[') {
            k = at[top] != NULL ? at[top] : P_jsp(s + 1, e);
            if (*k != ']') {
                best = k;
                k = P_jsp(P_jend(k, e), e);
                at[top] = *k == ',' ? P_jsp(k + 1, e) : k;
            }
        } else {
            for (k = P_jsp(s + 1, e); *k != '}';) {
                if ((at[top] == NULL || P_jkcmp(k, at[top]) > 0)
                    && (best == NULL || P_jkcmp(k, best) < 0))
                    best = k;
                k = P_jsp(P_jsp(P_jend(k, e), e) + 1, e);  /* its value */
                k = P_jsp(P_jend(k, e), e);
                if (*k == ',')
                    k = P_jsp(k + 1, e);
            }
            if (best != NULL)
                at[top] = best;
        }
        if (best == NULL) {  /* its end */
            if (items[top] > 0)
                P_jnl(w, ind, d + top);
            P_put(w, *s == '{' ? "}" : "]", 1);
            top--;
            continue;
        }
        if (items[top]++ > 0)
            P_put(w, sep[0].p, sep[0].n);
        P_jnl(w, ind, d + top + 1);
        if (*s == '{') {
            t = P_jend(best, e);
            P_jesc(w, best, (size_t)(t - best), ascii, true);
            P_put(w, sep[1].p, sep[1].n);
            best = P_jsp(P_jsp(t, e) + 1, e);  /* its value */
        }
        t = P_jend(best, e);
        if (*best == '{' || *best == '[') {
            P_put(w, best, 1);
            top++;
            open[top] = best;
            at[top] = NULL;
            items[top] = 0;
        } else if (*best == '"') {
            P_jesc(w, best, (size_t)(t - best), ascii, true);
        } else if (*best == '-' || (*best >= '0' && *best <= '9')) {
            P_jnum(w, best, (size_t)(t - best));
        } else {  /* true, false, null */
            P_put(w, best, (size_t)(t - best));
        }
    }
}

/* transformers' tojson of v (json.dumps: indent ind, negative none;
 * ensure_ascii; separators sep[0] between items, sep[1] after a key, written
 * as they are; sort_keys sort) written to w, at depth d (of a list or dict
 * built at render time its items in turn); of undefined Jinja's error, of a
 * method Python's (o's error flag). */
static void P_jdumpd(struct P_out *w, struct P_out *o, struct P_v v, long ind, bool ascii,
                     const struct P_v *sep, bool sort, long d)
{
    const char *s = v.p, *e = v.p + v.n, *t;
    const struct P_v *it;
    size_t i, j, m, b = 0;
    if (v.k <= 0) {  /* (a method: Python's error) */
        o->err = true;
        return;
    }
    if (sort && v.k == 5) {  /* a dict: its pairs by key */
        it = (const struct P_v *)(const void *)v.p;
        P_put(w, "{", 1);
        /* serial: each round writes the least key past the one written
         * before (no memory to sort the pairs in) */
        for (i = 0; i < v.n; i++) {
            for (j = 0, m = v.n; j < v.n; j++)
                if ((i == 0 || P_dkcmp(it[2 * j], it[2 * b]) > 0)
                    && (m == v.n || P_dkcmp(it[2 * j], it[2 * m]) < 0))
                    m = j;
            if (m == v.n)  /* (no key past it: keys are distinct, see P_jdict) */
                break;
            b = m;
            if (i > 0)
                P_put(w, sep[0].p, sep[0].n);
            P_jnl(w, ind, d + 1);
            P_jesc(w, it[2 * b].p, it[2 * b].n, ascii, false);
            P_put(w, sep[1].p, sep[1].n);
            P_jdumpd(w, o, it[2 * b + 1], ind, ascii, sep, sort, d + 1);
        }
        if (v.n > 0)
            P_jnl(w, ind, d);
        P_put(w, "}", 1);
        return;
    }
    if (sort && v.k == 3 && (*s == '{' || *s == '[')) {
        P_jsorted(w, s, e, ind, ascii, sep, d);
        return;
    }
    if (v.k >= 4) {  /* a list (its items), a dict (its keys, strings, and values) */
        it = (const struct P_v *)(const void *)v.p;
        P_put(w, v.k == 5 ? "{" : "[", 1);
        for (i = 0; i < v.n; i++) {
            if (i > 0)
                P_put(w, sep[0].p, sep[0].n);
            P_jnl(w, ind, d + 1);
            if (v.k == 5) {
                P_jesc(w, it->p, it->n, ascii, false);
                P_put(w, sep[1].p, sep[1].n);
                it++;
            }
            P_jdumpd(w, o, *it++, ind, ascii, sep, sort, d + 1);
        }
        if (v.n > 0)
            P_jnl(w, ind, d);
        P_put(w, v.k == 5 ? "}" : "]", 1);
        return;
    }
    if (v.k == 1) {
        P_put(w, "null", 4);
        return;
    }
    if (v.k == 2) {
        P_jesc(w, v.p, v.n, ascii, false);
        return;
    }
    while (s < e)
        switch (*s) {
        case '{':
        case '[':
            t = P_jsp(s + 1, e);
            P_put(w, s, 1);
            if (*t == '}' || *t == ']') {  /* empty: no new line */
                P_put(w, t, 1);
                s = t + 1;
                break;
            }
            P_jnl(w, ind, ++d);
            s = t;
            break;
        case '}':
        case ']':
            P_jnl(w, ind, --d);
            P_put(w, s, 1);
            s = P_jsp(s + 1, e);
            break;
        case ',':
            P_put(w, sep[0].p, sep[0].n);
            P_jnl(w, ind, d);
            s = P_jsp(s + 1, e);
            break;
        case ':':
            P_put(w, sep[1].p, sep[1].n);
            s = P_jsp(s + 1, e);
            break;
        case '"':
            t = P_jend(s, e);
            P_jesc(w, s, (size_t)(t - s), ascii, true);
            s = P_jsp(t, e);
            break;
        default:  /* true, false, null, a number */
            t = P_jend(s, e);
            if (*s == '-' || (*s >= '0' && *s <= '9'))
                P_jnum(w, s, (size_t)(t - s));
            else
                P_put(w, s, (size_t)(t - s));
            s = P_jsp(t, e);
        }
}

/* P_jdumpd at depth 0; sep NULL: json.dumps' default, (", ", ": ") (with
 * an indent (",", ": ")). */
static void P_jdump(struct P_out *w, struct P_out *o, struct P_v v, long ind, bool ascii,
                    const struct P_v *sep, bool sort)
{
    static const struct P_v flat[2] = {{", ", 2, 2}, {": ", 2, 2}};
    static const struct P_v lines[2] = {{",", 1, 2}, {": ", 2, 2}};
    P_jdumpd(w, o, v, ind, ascii, sep != NULL ? sep : ind < 0 ? flat : lines, sort, 0);
}
""")

_helper("jdumps", ("jdump", "alloc"), r"""
/* transformers' tojson of v as a string (in scratch). */
static struct P_v P_jdumps(struct P_out *o, struct P_v v, long ind, bool ascii,
                           const struct P_v *sep, bool sort)
{
    struct P_out w = {0, 0, 0, false, 0, 0, 0, 0};
    struct P_v r = {0, 0, 2};
    P_jdump(&w, o, v, ind, ascii, sep, sort);
    r.p = P_alloc(o, w.n);
    if (!r.p)
        return r;
    r.n = w.n;
    w.p = (char *)r.p;
    w.cap = w.n;
    w.n = 0;
    P_jdump(&w, o, v, ind, ascii, sep, sort);
    return r;
}
""")

_helper("fstr", ("alloc",), r"""
/* The output of macro function f of the arguments a (at depth d) as a
 * string in scratch: written twice, its length first (the scratch of the
 * first pass reused). */
static struct P_v P_fstr(struct P_out *o, struct P_chat *st,
                         int (*f)(struct P_out *, struct P_chat *, const struct P_v *, int),
                         const struct P_v *a, int d)
{
    struct P_out w = {0, 0, 0, false, 0, 0, 0, 0};
    struct P_v r = {0, 0, 2};
    w.sp = o->sp;
    w.sc = o->sc;
    w.sn = o->sn;
    w.lit = o->lit;
    (void)f(&w, st, a, d);
    o->err = o->err || w.err;
    if (w.n == (size_t)-1) {  /* (scratch full) */
        o->n = (size_t)-1;
        return r;
    }
    r.p = P_alloc(o, w.n);
    if (!r.p)
        return r;
    r.n = w.n;
    w.p = (char *)r.p;
    w.cap = w.n;
    w.n = 0;
    w.sn = o->sn;
    w.sc = o->sc;  /* (both ends of scratch: see P_jlong) */
    w.lit = o->lit;
    (void)f(&w, st, a, d);
    o->sn = w.sn;
    o->sc = w.sc;
    o->err = o->err || w.err;
    if (w.n == (size_t)-1)
        o->n = (size_t)-1;
    return r;
}
""")

_helper("capture", ("alloc",), r"""
/* The output of a set block from here: written to the rest of o's buffer
 * (see P_capture). */
static struct P_out P_capture_start(struct P_out *o)
{
    struct P_out w = *o;
    w.p = o->n <= o->cap ? o->p + o->n : o->p;
    w.cap = o->n <= o->cap ? o->cap - o->n : 0;
    w.n = 0;
    return w;
}

/* The output w of a set block (see P_capture_start) copied to scratch, o
 * taking w's scratch and error flag; not fitting the rest of the output
 * buffer: too small. */
static struct P_v P_capture(struct P_out *o, struct P_out *w)
{
    struct P_v r = {"", 0, 2};
    char *s;
    size_t i;
    o->err = o->err || w->err;
    o->sn = w->sn;
    o->sc = w->sc;
    if (w->n > w->cap) {
        o->n = (size_t)-1;
        return r;
    }
    s = P_alloc(o, w->n);
    if (!s)
        return r;
    for (i = 0; i < w->n; i++)
        s[i] = w->p[i];
    r.p = s;
    r.n = w->n;
    return r;
}
""")

NAMES = frozenset(_C)


# Lists and dicts built at render time (kinds 4, 5 of a value: see the
# module): their items (values) in scratch, the arena.
_helper("vitems", (), r"""
/* The items of a list (kind 4), the key, value pairs of a dict (5). */
static const struct P_v *P_vitems(struct P_v v)
{
    return (const struct P_v *)(const void *)v.p;
}
""")

_helper("valloc", (), r"""
/* n items of scratch (aligned; at the top as P_alloc); NULL when too small
 * (the render returns (size_t)-1). */
static struct P_v *P_valloc(struct P_out *o, size_t n)
{
    struct P_al {
        char c;
        struct P_v v;
    };
    size_t a = offsetof(struct P_al, v);
    size_t pad = (a - (size_t)((uintptr_t)(o->sp + o->sn) % a)) % a, top;
    struct P_v *v;
    if (o->lit) {
        if (n > (o->sc - o->sn) / sizeof(struct P_v)) {
            o->n = (size_t)-1;
            return NULL;
        }
        top = o->sc - n * sizeof(struct P_v);
        top -= (size_t)((uintptr_t)(o->sp + top) % a);
        if (top < o->sn || top > o->sc) {  /* (the padding: wrapped below 0) */
            o->n = (size_t)-1;
            return NULL;
        }
        o->sc = top;
        return (struct P_v *)(void *)(o->sp + top);
    }
    if (pad > o->sc - o->sn || n > (o->sc - o->sn - pad) / sizeof(struct P_v)) {
        o->n = (size_t)-1;
        return NULL;
    }
    v = (struct P_v *)(void *)(o->sp + o->sn + pad);
    o->sn += pad + n * sizeof(struct P_v);
    return v;
}
""")

_helper("lit", (), r"""
/* A literal's items about to be built: see P_list (a call, so sequenced
 * where two are arguments of one call). */
static void P_lit(struct P_out *o)
{
    o->lit++;
}
""")

_helper("list", ("valloc", "lit"), r"""
/* The list (k 4) of the n items at s, the dict (k 5) of the n key, value
 * pairs at s (2n items): copied to scratch (s is a temporary).  Its items
 * are built with o->lit one more (P_lit before them): what they allocate (a
 * dict, a list, a string) at the top of scratch, the literal's items
 * themselves where o->lit was (an append in a for: the list's items stay
 * together, see P_lcat). */
static struct P_v P_list(struct P_out *o, const struct P_v *s, size_t n, int k)
{
    struct P_v l = {0, 0, 0};
    size_t m = k == 5 ? 2 * n : n, i;
    struct P_v *v;
    o->lit--;
    v = P_valloc(o, m);
    l.k = k;  /* (scratch full: empty) */
    if (v == NULL)
        return l;
    for (i = 0; i < m; i++)
        v[i] = s[i];
    l.p = (const char *)(const void *)v;
    l.n = n;
    l.k = k;
    return l;
}
""")

_helper("pnext", ("nsplit", "piece", "nwsplit", "wpiece", "wsplit", "rsplit", "rwsplit",
                  "nlines", "lpiece", "npart", "part"), r"""
/* The count of a split's pieces (kind strs) of v: mode 0 of Python's
 * str.split(s[0, n), m), 1 of str.split(None, m), 2 of str.rsplit(s[0, n),
 * m), 3 of str.rsplit(None, m), 4 of str.splitlines(keep), 5 of
 * str.partition(s[0, n)), 6 of str.rpartition; of none, undefined Jinja's
 * error (the error flag, none). */
static size_t P_pcount(struct P_out *o, struct P_v v, int mode, const char *s, size_t n, long m)
{
    return mode == 0 || mode == 2 ? P_nsplit(o, v, s, n, m)
           : mode == 1 || mode == 3 ? P_nwsplit(o, v, m)
           : mode == 4 ? P_nlines(o, v) : P_npart(o, v);
}

/* Piece i of the k pieces of the string v (mode, s, n, m as P_pcount;
 * keep: of splitlines), *c past the piece before it (v.p before piece 0;
 * of rsplit, partition not used): *c past it.  Serial (rule 9): a piece
 * starts past the one before it (of rsplit: piece i found by its index,
 * each a scan, as in a for over it). */
static struct P_v P_pnext(struct P_out *o, struct P_v v, int mode, const char *s, size_t n,
                          long m, bool keep, size_t i, size_t k, const char **c)
{
    struct P_v t;
    const char *e = v.p + v.n;
    if (mode == 0) {
        t = P_piece(*c, e, s, n, i + 1 == k);
        *c += i + 1 < k ? t.n + n : 0;  /* (past the last: kept) */
    } else if (mode == 1) {
        t = P_wpiece(*c, e, m >= 0 && i == (unsigned long)m);
        *c = t.p + t.n;
    } else if (mode == 2) {
        t = P_rsplit(o, v, s, n, (long)i, m);
    } else if (mode == 3) {
        t = P_rwsplit(o, v, (long)i, m);
    } else if (mode == 4) {
        t = P_lpiece(*c, e, keep);
        *c = P_lafter(t.p + t.n, e, keep);
    } else {
        t = P_part(o, v, s, n, (long)i, mode == 6);
    }
    return t;
}
""")

_helper("plist", ("valloc", "pnext"), r"""
/* A split's pieces (kind strs; mode, s, n, m, keep: see P_pcount, P_pnext)
 * as a list (k 4) of strings (into v), its items in scratch; of none,
 * undefined Jinja's error (the error flag, an empty list).  Serial (rule
 * 9): see P_pnext. */
static struct P_v P_plist(struct P_out *o, struct P_v v, int mode, const char *s, size_t n,
                          long m, bool keep)
{
    struct P_v l = {0, 0, 4}, *t;
    const char *c;
    size_t k = P_pcount(o, v, mode, s, n, m), i;
    if (o->err || k == 0)
        return l;
    t = P_valloc(o, k);
    if (t == NULL)
        return l;
    c = v.p;  /* (a string: counted) */
    for (i = 0; i < k; i++)
        t[i] = P_pnext(o, v, mode, s, n, m, keep, i, k, &c);
    l.p = (const char *)(const void *)t;
    l.n = k;
    return l;
}
""")

_helper("pin", ("pnext", "jeq"), r"""
/* Python's a in a split's pieces (mode, s, n, m, keep: see P_pcount,
 * P_pnext): a piece equal to a (P_jeq: of a number, a bool, none, a list
 * never), up to the first; in no scratch.  Of none, undefined Jinja's error
 * (the error flag).  Serial (rule 9): Python's in stops at the first equal
 * piece; see P_pnext. */
static bool P_pin(struct P_out *o, struct P_v v, int mode, const char *s, size_t n, long m,
                  bool keep, struct P_v a)
{
    const char *c;
    size_t k = P_pcount(o, v, mode, s, n, m), i;
    if (o->err)
        return false;
    c = v.p;
    for (i = 0; i < k; i++)
        if (P_jeq(o, a, P_pnext(o, v, mode, s, n, m, keep, i, k, &c)))
            return true;
    return false;
}
""")

_helper("peq", ("plist", "jeq"), r"""
/* Python's == of a split's pieces (mode, s, n, m, keep: see P_pcount,
 * P_pnext) and w (a list of strings equal piece by piece, see P_jeq): the
 * pieces' list in scratch, given back after.  Of none, undefined Jinja's
 * error (the error flag). */
static bool P_peq(struct P_out *o, struct P_v v, int mode, const char *s, size_t n, long m,
                  bool keep, struct P_v w)
{
    size_t sn = o->sn, sc = o->sc;
    bool r = P_jeq(o, P_plist(o, v, mode, s, n, m, keep), w);
    o->sn = sn;
    o->sc = sc;
    return r;
}
""")

_helper("peqp", ("plist", "jeq"), r"""
/* Python's == of two splits' pieces (each: v, mode, s, n, m, keep, see
 * P_pcount): both lists in scratch (the left first), given back after. */
static bool P_peqp(struct P_out *o, struct P_v v, int mode, const char *s, size_t n, long m,
                   bool keep, struct P_v v2, int mode2, const char *s2, size_t n2, long m2,
                   bool keep2)
{
    size_t sn = o->sn, sc = o->sc;
    struct P_v a = P_plist(o, v, mode, s, n, m, keep);
    bool r = P_jeq(o, a, P_plist(o, v2, mode2, s2, n2, m2, keep2));
    o->sn = sn;
    o->sc = sc;
    return r;
}
""")

_helper("msgv", ("valloc", "jval"), r"""
/* Message m as a value: the dict of its fields set (names[f], nf fields:
 * P_mnames, see P_jeq; a JSON one read as the tools), in scratch (of none
 * set: p names); out of range undefined. */
static struct P_v P_msgv(const struct P_chat *st, struct P_out *o, size_t m,
                         const struct P_v *names, int nf)
{
    struct P_v d = {0, 0, 0}, *v;
    const char *s;
    size_t n = 0;
    int f;
    if (m >= st->n)
        return d;
    for (f = 0; f < nf; f++)
        n += st->msgs[m].kind[f] != 0;
    d.k = 5;
    d.p = (const char *)(const void *)names;
    if (n == 0)
        return d;
    v = P_valloc(o, 2 * n);
    if (v == NULL)
        return d;
    d.p = (const char *)(const void *)v;
    d.n = n;
    for (f = 0; f < nf; f++) {
        if (st->msgs[m].kind[f] == 0)
            continue;
        s = st->text + st->msgs[m].off[f];
        *v++ = names[f];
        if (st->msgs[m].kind[f] == 3) {
            *v++ = P_jval(o, s, s + st->msgs[m].len[f]);
            continue;
        }
        v->p = s;
        v->n = st->msgs[m].len[f];
        v->k = st->msgs[m].kind[f];
        v++;
    }
    return d;
}
""")

_helper("msgsv", ("msgv",), r"""
/* The messages from start on as a value: the list of their dicts. */
static struct P_v P_msgsv(const struct P_chat *st, struct P_out *o, size_t start,
                          const struct P_v *names, int nf)
{
    struct P_v l = {0, 0, 4};
    struct P_v *v;
    size_t i;
    if (start >= st->n)
        return l;
    v = P_valloc(o, st->n - start);
    if (v == NULL)
        return l;
    l.p = (const char *)(const void *)v;
    l.n = st->n - start;
    for (i = 0; i < l.n; i++)
        v[i] = P_msgv(st, o, start + i, names, nf);
    return l;
}
""")

_helper("jmcmp", ("msgsv", "jeq", "jhasv", "jcont", "jcount"), r"""
/* Python's v == message m (how 0; 1: the messages from m on, a list), v in
 * it (2, 3: a key of it, an item of them), it in v (4, 5) of a value v (see
 * P_msgv: names, nf): a scalar v never equal to a message, a list of
 * another length never equal to the messages (no scratch); else the dict
 * (the list) in scratch, given back after (the result a bool; see P_jeq,
 * P_jhasv).  Serial (rule 9): v in the messages compares them in turn, each
 * dict given back before the next (Python's in stops at the first equal;
 * one it cannot compare: the error flag, kept only where none is equal). */
static bool P_jmcmp(const struct P_chat *st, struct P_out *o, struct P_v v, size_t m,
                    const struct P_v *names, int nf, int how)
{
    size_t sn = o->sn, sc = o->sc, i;
    struct P_v w;
    bool r, err = o->err, bad = false;
    if ((how == 0 || how == 3) && m < st->n && P_jcont(v) == 0)
        return false;  /* (a dict, not a scalar; undefined only out of range) */
    if (how == 1 && (P_jcont(v) != 1
                     || (v.k == 4 ? v.n : P_jcount(v)) != (m < st->n ? st->n - m : 0)))
        return false;  /* (a list of as many items) */
    if (how == 3) {
        for (i = m; i < st->n; i++) {
            o->err = false;
            r = P_jeq(o, v, P_msgv(st, o, i, names, nf));
            bad = bad || o->err;
            o->sn = sn;
            o->sc = sc;
            if (r) {
                o->err = err;
                return true;
            }
        }
        o->err = err || bad;
        return false;
    }
    w = how & 1 ? P_msgsv(st, o, m, names, nf) : P_msgv(st, o, m, names, nf);
    r = how < 2 ? P_jeq(o, v, w) : how < 4 ? P_jhasv(o, v, w) : P_jhasv(o, w, v);
    o->sn = sn;
    o->sc = sc;
    return r;
}
""")

_helper("jlist", ("valloc", "jfor", "jfirst", "jnext", "jitem"), r"""
/* Python's list of v: a list itself, an array's elements, an object's, a
 * dict's keys, a string's characters (in scratch, see P_jitem); of
 * undefined an empty list; else Python's error (the error flag). */
static struct P_v P_jlist(struct P_out *o, struct P_v v)
{
    struct P_v l = {0, 0, 4}, *items;
    size_t n, i;
    const char *c;
    if (v.k == 4)
        return v;
    n = P_jfor(o, v);
    if (n == 0)
        return l;
    items = P_valloc(o, n);
    if (items == NULL)  /* (scratch full) */
        return l;
    for (i = 0, c = P_jfirst(v); i < n; i++, c = P_jnext(v, c))
        items[i] = P_jitem(o, v, c);
    l.p = (const char *)(const void *)items;
    l.n = n;
    return l;
}
""")

_helper("junique", ("jlist", "vitems", "valloc", "jeq", "lower"), r"""
/* Jinja's unique of v as a list (case sensitive cs): the items of Python's
 * list of v (see P_jlist) whose key no item before had, as Python's set
 * (P_jeq: 1, 1.0, True one key); without cs a string's key its lower
 * (P_lower; with cs the key the item itself, the kept items compared).  An
 * unhashable item (a list, a dict, an array, an object): Python's error
 * (the error flag); two methods not translated (the error flag, as P_jeq:
 * a method holds no identity).  In scratch.  Serial (rule 9): each item
 * compared with the kept ones in turn (Python's set as a scan: at most
 * n (n - 1) / 2 comparisons, n up to 65536 items). */
static struct P_v P_junique(struct P_out *o, struct P_v v, bool cs)
{
    struct P_v l = P_jlist(o, v), r = {0, 0, 4}, k, *keys, *items;
    const struct P_v *a;
    size_t i, j, n = 0;
    if (l.k != 4 || l.n == 0)
        return l;
    a = P_vitems(l);
    items = P_valloc(o, l.n);
    keys = cs ? items : P_valloc(o, l.n);
    if (keys == NULL || items == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < l.n; i++) {
        k = a[i];
        if (k.k >= 4 || (k.k == 3 && (k.p[0] == '[' || k.p[0] == '{'))) {
            o->err = true;  /* (unhashable) */
            return r;
        }
        if (!cs && k.k == 2)
            k = P_lower(o, k);
        for (j = 0; j < n && !P_jeq(o, keys[j], k); j++)
            ;
        if (j == n) {
            keys[n] = k;
            items[n++] = a[i];
        }
    }
    r.p = (const char *)(const void *)items;
    r.n = n;
    return r;
}
""")

_helper("jbatch", ("jlist", "vitems", "valloc"), r"""
/* Jinja's batch of v as a list (n from 1, a fill where has_fill): lists of n
 * items of Python's list of v (see P_jlist) in turn, the last one of the
 * rest (with has_fill filled up with fill to n items).  In scratch. */
static struct P_v P_jbatch(struct P_out *o, struct P_v v, size_t n, struct P_v fill,
                           bool has_fill)
{
    struct P_v l = P_jlist(o, v), r = {0, 0, 4}, *rows, *row;
    const struct P_v *a;
    size_t i, j, m, k, w;
    if (l.k != 4 || l.n == 0)
        return l;
    a = P_vitems(l);
    m = (l.n + n - 1) / n;
    rows = P_valloc(o, m);
    if (rows == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < m; i++) {
        k = l.n - i * n < n ? l.n - i * n : n;
        w = has_fill ? n : k;
        row = P_valloc(o, w);
        if (row == NULL)
            return r;
        for (j = 0; j < w; j++)
            row[j] = j < k ? a[i * n + j] : fill;
        rows[i].p = (const char *)(const void *)row;
        rows[i].n = w;
        rows[i].k = 4;
    }
    r.p = (const char *)(const void *)rows;
    r.n = m;
    return r;
}
""")

_helper("jcols", ("jlist", "vitems", "valloc"), r"""
/* Jinja's slice of v as a list (n from 1, a fill where has_fill): n lists of
 * the items of Python's list of v (see P_jlist) in turn, the first len % n
 * of them one item longer, each other one (with has_fill) one fill longer
 * (Jinja's: also each of an even split).  In scratch. */
static struct P_v P_jcols(struct P_out *o, struct P_v v, size_t n, struct P_v fill,
                          bool has_fill)
{
    struct P_v l = P_jlist(o, v), r = {0, 0, 4}, *rows, *row;
    const struct P_v *a;
    size_t i, j, k, w, per, extra, start = 0;
    if (l.k != 4)
        return l;
    a = P_vitems(l);
    per = l.n / n;
    extra = l.n % n;
    rows = P_valloc(o, n);
    if (rows == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < n; i++) {
        k = per + (i < extra ? 1 : 0);
        w = k + (has_fill && i >= extra ? 1 : 0);
        rows[i].p = NULL;
        rows[i].n = w;
        rows[i].k = 4;
        if (w == 0)
            continue;
        row = P_valloc(o, w);
        if (row == NULL)
            return r;
        for (j = 0; j < k; j++)
            row[j] = a[start + j];
        if (w > k)
            row[k] = fill;
        start += k;
        rows[i].p = (const char *)(const void *)row;
    }
    r.p = (const char *)(const void *)rows;
    r.n = n;
    return r;
}
""")

_helper("jobj", ("jitems",), r"""
/* v itself, Python's error unless an object, a dict (see P_jitems): v.keys()
 * where its keys are read as v's (in). */
static struct P_v P_jobj(struct P_out *o, struct P_v v)
{
    (void)P_jitems(o, v);
    return v;
}
""")

_helper("jview", ("jitems", "valloc", "jfirst", "jnext", "jitem", "jmember"), r"""
/* v.keys() (values false), v.values() (true) as a list (in scratch): of an
 * object, a dict its keys, its values; else Python's error (see P_jitems). */
static struct P_v P_jview(struct P_out *o, struct P_v v, bool values)
{
    struct P_v l = {0, 0, 4}, *items;
    size_t n = P_jitems(o, v), i;
    const char *c;
    if (n == 0)
        return l;
    items = P_valloc(o, n);
    if (items == NULL)  /* (scratch full) */
        return l;
    for (i = 0, c = P_jfirst(v); i < n; i++, c = P_jnext(v, c))
        items[i] = values ? P_jmember(o, v, c) : P_jitem(o, v, c);
    l.p = (const char *)(const void *)items;
    l.n = n;
    return l;
}
""")

_helper("lv", ("valloc", "jcount", "jval", "vitems"), r"""
/* v as a list (kind 4): a list itself, of an array of the tools its
 * elements (in scratch); else NULL in l.p and false (no list). */
static bool P_lv(struct P_out *o, struct P_v v, struct P_v *l)
{
    const char *s, *e = v.p + v.n;
    struct P_v *items;
    size_t i;
    *l = v;
    if (v.k == 4)
        return true;
    if (v.k != 3 || v.p[0] != '[')
        return false;
    l->n = P_jcount(v);
    l->k = 4;
    items = P_valloc(o, l->n);
    l->p = (const char *)(const void *)items;
    if (items == NULL) {
        l->n = 0;
        return true;
    }
    for (i = 0, s = P_jsp(v.p + 1, e); i < l->n; i++, s = P_jnext(v, s))
        items[i] = P_jval(o, s, P_jend(s, e));
    return true;
}
""")

_helper("jslice", ("slice", "alloc", "valloc", "vitems", "jcount", "jsp", "jnext", "jend",
                   "jval"), r"""
/* Python's v[a:b:c] (ha, hb, hc 0: the bound absent, none) of a value of
 * the tools, a list: of an array, a list the list of its items a to b in
 * steps of c (Python's slice.indices: a bound negative from the end,
 * clamped), in scratch, of a string its code points so (UTF-8: two
 * passes, the length, then the bytes; a step 1: P_slice, in place); of
 * another value (an object, a dict, a
 * number, none), of undefined and a step 0 Python's (Jinja's) error, the
 * error flag.  Item j of an array is item (j - s) / c of the slice: one
 * pass over its text whatever the step's sign. */
static struct P_v P_jslice(struct P_out *o, struct P_v v, long a, int ha, long b, int hb,
                           long c, int hc)
{
    struct P_v r = {0, 0, 4};
    struct P_v *items = NULL;
    const char *p, *e = v.p + v.n;
    char *t = NULL;
    long n = 0, s, m, k, j, lo, hi;
    int pass;
    if (!hc)
        c = 1;
    if (c < -2147483647L)  /* (a step beyond the length: the same slice) */
        c = -2147483647L;
    if (v.k == 2 && c == 1)
        return P_slice(o, v, a, ha, b, hb);
    if (c == 0 || !(v.k == 2 || v.k == 4 || (v.k == 3 && v.p[0] == '['))) {
        o->err = true;
        return r;
    }
    if (v.k == 2) {
        for (p = v.p; p < e; p++)
            n += ((unsigned char)*p & 0xC0) != 0x80;
        if (v.n > 0 && ((unsigned char)v.p[0] & 0xC0) == 0x80)
            n++;  /* (invalid UTF-8: continuation bytes first, one code point as below) */
    } else
        n = (long)(v.k == 4 ? v.n : P_jcount(v));  /* (at most 65536) */
    if (!ha)
        s = c < 0 ? n - 1 : 0;
    else if (a < 0)
        s = a + n < 0 ? (c < 0 ? -1 : 0) : a + n;
    else
        s = a >= n ? (c < 0 ? n - 1 : n) : a;
    if (!hb)
        k = c < 0 ? -1 : n;
    else if (b < 0)
        k = b + n < 0 ? (c < 0 ? -1 : 0) : b + n;
    else
        k = b >= n ? (c < 0 ? n - 1 : n) : b;
    if (c < 0)
        m = k < s ? (s - k - 1) / -c + 1 : 0;
    else
        m = s < k ? (k - s - 1) / c + 1 : 0;
    lo = c < 0 ? s + (m - 1) * c : s;  /* the items taken: lo to hi */
    hi = c < 0 ? s : s + (m - 1) * c;
    if (v.k == 2) {  /* the code points taken, in order (a step < 0: walking back) */
        r.k = 2;
        r.p = v.p;
        for (pass = 0; pass < 2 && m > 0; pass++) {  /* their length, then them */
            size_t len = 0;
            const char *q;
            for (j = c > 0 ? 0 : n - 1, p = c > 0 ? v.p : e; c > 0 ? p < e : p > v.p;
                 j += c > 0 ? 1 : -1) {
                if (c > 0) {
                    q = p + 1;
                    while (q < e && ((unsigned char)*q & 0xC0) == 0x80)
                        q++;
                } else {
                    q = p;
                    p--;
                    while (p > v.p && ((unsigned char)*p & 0xC0) == 0x80)
                        p--;
                }
                if (j >= lo && j <= hi && (j - s) % c == 0) {
                    const char *x;
                    for (x = p; x < q; x++, len++)
                        if (pass == 1)
                            t[len] = *x;
                }
                if (c > 0)
                    p = q;
            }
            if (pass == 0) {
                t = P_alloc(o, len);
                if (t == NULL)
                    return r;
                r.n = len;
            }
        }
        if (t != NULL)
            r.p = t;
        return r;
    }
    if (m == 0)
        return r;
    items = P_valloc(o, (size_t)m);
    if (items == NULL)
        return r;
    if (v.k == 4) {
        for (j = 0; j < m; j++)
            items[j] = P_vitems(v)[s + j * c];
    } else {
        for (j = 0, p = P_jsp(v.p + 1, e); j <= hi; j++, p = P_jnext(v, p))
            if (j >= lo && (j - s) % c == 0)
                items[(j - s) / c] = P_jval(o, p, P_jend(p, e));
    }
    r.p = (const char *)(const void *)items;
    r.n = (size_t)m;
    return r;
}
""")

_helper("hesc", ("alloc",), r"""
/* markupsafe's escape of the string v (Jinja's escape filter): & < > " '
 * as &amp; &lt; &gt; &#34; &#39;, in scratch (none of them: v itself). */
static struct P_v P_hesc(struct P_out *o, struct P_v v)
{
    static const char *const ents[] = {"&amp;", "&lt;", "&gt;", "&#34;", "&#39;"};
    struct P_v r = {"", 0, 2};
    size_t i, n = 0;
    const char *e;
    char *s;
    int k;
    for (i = 0; i < v.n; i++) {
        k = v.p[i] == '&' ? 0 : v.p[i] == '<' ? 1 : v.p[i] == '>' ? 2
            : v.p[i] == '"' ? 3 : v.p[i] == '\'' ? 4 : -1;
        n += k < 0 ? 1 : k == 1 || k == 2 ? 4 : 5;
    }
    if (n == v.n)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return r;
    r.p = s;
    r.n = n;
    for (i = 0; i < v.n; i++) {
        k = v.p[i] == '&' ? 0 : v.p[i] == '<' ? 1 : v.p[i] == '>' ? 2
            : v.p[i] == '"' ? 3 : v.p[i] == '\'' ? 4 : -1;
        if (k < 0)
            *s++ = v.p[i];
        else
            for (e = ents[k]; *e; e++)
                *s++ = *e;
    }
    return r;
}
""")

_helper("jxmlattr", ("jitems", "jfirst", "jnext", "jitem", "jmember", "jsv", "hesc",
                     "valloc", "alloc"), r"""
/* Jinja's xmlattr of v (space: autospace) as a string in scratch: of each
 * member of an object, a dict (else Python's error, see P_jitems: the error
 * flag) but of the value none, undefined: the key (one of ASCII whitespace,
 * '/', '>', '=': Jinja's error, the error flag) and Python's str of the
 * value (see P_jsv), escaped (see P_hesc), as key="value", joined by a
 * space; a space before (space, not empty). */
static struct P_v P_jxmlattr(struct P_out *o, struct P_v v, bool space)
{
    struct P_v r = {"", 0, 2}, key, val, *items;
    size_t n = P_jitems(o, v), m = 0, len, i, j;
    const char *c;
    char *s;
    if (n == 0)
        return r;
    items = P_valloc(o, 2 * n);
    if (items == NULL)  /* (scratch full) */
        return r;
    for (i = 0, c = P_jfirst(v); i < n; i++, c = P_jnext(v, c)) {
        val = P_jmember(o, v, c);
        if (val.k == 0 || val.k == 1)
            continue;
        key = P_jitem(o, v, c);
        for (j = 0; j < key.n; j++)
            if (key.p[j] == ' ' || (key.p[j] >= '\t' && key.p[j] <= '\r')
                    || key.p[j] == '/' || key.p[j] == '>' || key.p[j] == '=') {
                o->err = true;
                return r;
            }
        items[2 * m] = P_hesc(o, key);
        items[2 * m + 1] = P_hesc(o, P_jsv(o, val));
        m++;
    }
    if (m == 0 || o->err)
        return r;
    for (len = space ? m : m - 1, i = 0; i < 2 * m; i += 2)  /* (the spaces) */
        len += items[i].n + items[i + 1].n + 3;
    s = P_alloc(o, len);
    if (s == NULL)
        return r;
    r.p = s;
    r.n = len;
    for (i = 0; i < 2 * m; i += 2) {
        if (space || i > 0)
            *s++ = ' ';
        for (j = 0; j < items[i].n; j++)
            *s++ = items[i].p[j];
        *s++ = '=';
        *s++ = '"';
        for (j = 0; j < items[i + 1].n; j++)
            *s++ = items[i + 1].p[j];
        *s++ = '"';
    }
    return r;
}
""")

_helper("urlq", ("alloc",), r"""
/* Jinja's urlencode of the string v (urllib's quote of its bytes, "/"
 * safe): a byte not an ASCII letter, digit, _ . - ~ / as %XX (upper case
 * hex), in scratch (none of them: v itself). */
static struct P_v P_urlq(struct P_out *o, struct P_v v)
{
    static const char hex[] = "0123456789ABCDEF";
    struct P_v r = {"", 0, 2};
    size_t i, n = 0;
    unsigned char c;
    char *s;
    for (i = 0; i < v.n; i++) {
        c = (unsigned char)v.p[i];
        n += (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
             || c == '_' || c == '.' || c == '-' || c == '~' || c == '/' ? 1 : 3;
    }
    if (n == v.n)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return r;
    r.p = s;
    r.n = n;
    for (i = 0; i < v.n; i++) {
        c = (unsigned char)v.p[i];
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')
            || c == '_' || c == '.' || c == '-' || c == '~' || c == '/') {
            *s++ = (char)c;
        } else {
            *s++ = '%';
            *s++ = hex[c >> 4];
            *s++ = hex[c & 15];
        }
    }
    return r;
}
""")

_helper("jrev", ("jslice",), r"""
/* Jinja's v | reverse (not iterated) of a value of the tools: of a string
 * its code points last to first (P_jslice); of another value (a list, an
 * object: Jinja's reversed iterator, as a string its address; a number,
 * none, undefined: Python's error) the error flag. */
static struct P_v P_jrev(struct P_out *o, struct P_v v)
{
    struct P_v r = {"", 0, 2};
    if (v.k != 2) {
        o->err = true;
        return r;
    }
    return P_jslice(o, v, 0L, 0, 0L, 0, -1L, 1);
}
""")

_helper("imin", (), r"""
/* Python's min of ints a, b: the first of equal ones. */
static long P_imin(long a, long b)
{
    return b < a ? b : a;
}
""")

_helper("imax", (), r"""
/* Python's max of ints a, b: the first of equal ones. */
static long P_imax(long a, long b)
{
    return b > a ? b : a;
}
""")

_helper("lcat", ("lv",), r"""
/* Python's a + b of lists (of the tools' arrays too); of another value
 * Python's error (the error flag).  Items in scratch are never written
 * again: one list empty, the other; b right after a (a literal appended:
 * what its items allocate at the top, see P_list), a view of both; a ending
 * at the bottom of scratch's end, b copied after it; else both copied (an
 * append in a for: linear in scratch, not quadratic). */
static struct P_v P_lcat(struct P_out *o, struct P_v a, struct P_v b)
{
    struct P_v l = {0, 0, 4};
    struct P_v *v;
    size_t i;
    if (!P_lv(o, a, &a) || !P_lv(o, b, &b)) {
        o->err = true;
        return l;
    }
    if (a.n == 0 || b.n == 0)
        return a.n == 0 ? b : a;
    if (P_vitems(a) + a.n == P_vitems(b)) {
        a.n += b.n;
        return a;
    }
    if (!o->lit && (const char *)(P_vitems(a) + a.n) == o->sp + o->sn
            && b.n <= (o->sc - o->sn) / sizeof(struct P_v)) {
        v = P_valloc(o, b.n);  /* (no padding: at an item's end) */
        for (i = 0; i < b.n; i++)
            v[i] = P_vitems(b)[i];
        a.n += b.n;
        return a;
    }
    v = P_valloc(o, a.n + b.n);
    if (v == NULL)
        return l;
    for (i = 0; i < a.n; i++)
        v[i] = P_vitems(a)[i];
    for (i = 0; i < b.n; i++)
        v[a.n + i] = P_vitems(b)[i];
    l.p = (const char *)(const void *)v;
    l.n = a.n + b.n;
    return l;
}
""")

_helper("lrep", ("lv", "valloc", "vitems"), r"""
/* Python's v * n of the list v (an array of the tools too) and the int n:
 * n copies of its items in scratch (n <= 0: none; one: v itself); of
 * another value Python's error (the error flag).  Serial (rule 9): the
 * items copied in turn. */
static struct P_v P_lrep(struct P_out *o, struct P_v v, long n)
{
    struct P_v l = {0, 0, 4};
    struct P_v *items;
    size_t i, k;
    if (!P_lv(o, v, &v)) {
        o->err = true;
        return l;
    }
    if (n <= 0 || v.n == 0)
        return l;
    if (n == 1)
        return v;
    if ((unsigned long)n > (size_t)-1 / sizeof(struct P_v) / v.n) {  /* (beyond any scratch) */
        o->n = (size_t)-1;
        return l;
    }
    k = v.n * (size_t)n;
    items = P_valloc(o, k);
    if (items == NULL)
        return l;
    for (i = 0; i < k; i++)  /* (n copies of v's items) */
        items[i] = P_vitems(v)[i % v.n];
    l.p = (const char *)(const void *)items;
    l.n = k;
    return l;
}
""")

_helper("jadd", ("lcat", "jint", "jlong", "alloc", "vitems"), r"""
/* Python's a + b of values: of lists (an array of the tools too) see
 * P_lcat; of strings both joined (b right after a: a view, else in
 * scratch); of numbers and bools their int sum (see P_jint: a decimal not
 * translated; beyond [-2147483647, 2147483647] the render fails), its JSON
 * text in scratch; else Python's error (the error flag). */
static struct P_v P_jadd(struct P_out *o, struct P_v a, struct P_v b)
{
    struct P_v r = {"", 0, 2};
    char *s;
    size_t i;
    long x, y;
    if (a.k == 4 || b.k == 4 || (a.k == 3 && a.p[0] == '[') || (b.k == 3 && b.p[0] == '['))
        return P_lcat(o, a, b);
    if (a.k == 2 && b.k == 2) {
        if (a.n == 0 || b.n == 0)
            return a.n == 0 ? b : a;
        if (a.p + a.n == b.p) {
            a.n += b.n;
            return a;
        }
        s = P_alloc(o, a.n + b.n);
        if (s == NULL)
            return r;
        for (i = 0; i < a.n; i++)
            s[i] = a.p[i];
        for (i = 0; i < b.n; i++)
            s[a.n + i] = b.p[i];
        r.p = s;
        r.n = a.n + b.n;
        return r;
    }
    if (a.k != 3 || b.k != 3 || a.p[0] == '{' || b.p[0] == '{' || a.p[0] == 'n' || b.p[0] == 'n') {
        o->err = true;
        return r;
    }
    x = P_jint(o, a);
    y = P_jint(o, b);
    if (o->err || (y > 0 ? x > 2147483647L - y : x < -2147483647L - y)) {
        o->err = true;
        return r;
    }
    return P_jlong(o, x + y);
}
""")

_helper("join", ("jlist", "vitems", "jput", "alloc"), r"""
/* Jinja's join of v with sep (a string): Python's str of each item of
 * Python's list of v (see P_jlist: a string's characters, an object's, a
 * dict's keys; none "None", undefined "", a number, a bool, a list, a
 * dict, an array, an object: Python's repr), in scratch (one string item:
 * itself); of undefined "".  Of none, a number Python's error: the error
 * flag. */
static struct P_v P_join(struct P_out *o, struct P_v v, struct P_v sep)
{
    struct P_v r = {"", 0, 2}, l;
    struct P_out w = {0, 0, 0, false, 0, 0, 0, 0};
    size_t i;
    int pass;
    if (v.k == 0)
        return r;
    l = P_jlist(o, v);
    if (o->err)  /* (none, a number) */
        return r;
    if (l.n == 1 && P_vitems(l)[0].k == 2)
        return P_vitems(l)[0];
    for (pass = 0; pass < 2; pass++) {
        for (i = 0; i < l.n; i++) {
            if (i)
                P_put(&w, sep.p, sep.n);
            P_jput(&w, P_vitems(l)[i]);
        }
        if (w.err) {
            o->err = true;
            return r;
        }
        if (pass == 1)
            break;
        if (w.n == (size_t)-1) {
            o->n = (size_t)-1;
            return r;
        }
        r.p = P_alloc(o, w.n);
        if (r.p == NULL) {
            r.p = "";
            return r;
        }
        r.n = w.n;
        w.p = (char *)r.p;
        w.cap = w.n;
        w.n = 0;
    }
    return r;
}
""")

_helper("sjoin", ("join", "jlist", "vitems"), r"""
/* Python's str.join of the separator sep and v: the items of Python's list
 * of v (see P_jlist: a string's characters, a dict's, an object's keys; of
 * undefined none), each a string (else Python's TypeError: the error
 * flag), sep between them (P_join).  Of v none, a number Python's error;
 * of sep none, undefined Jinja's error (the error flag). */
static struct P_v P_sjoin(struct P_out *o, struct P_v sep, struct P_v v)
{
    struct P_v r = {"", 0, 2}, l;
    size_t i;
    bool str = true;
    if (sep.k != 2) {
        o->err = true;
        return r;
    }
    l = P_jlist(o, v);
    if (o->err)  /* (none, a number) */
        return r;
    for (i = 0; i < l.n; i++)  /* (each a string: a reduction) */
        str = str && P_vitems(l)[i].k == 2;
    if (!str) {
        o->err = true;
        return r;
    }
    return P_join(o, l, sep);
}
""")

_helper("jsnext", ("jitem", "jfirst", "jnext"), r"""
/* Jinja's dictsort of the object (dict) v of n members: the member after
 * the one at prev (NULL: the first) in the order of its key (unless cs
 * lowered: Python's str.lower of ASCII; keys first differing in another
 * character: the error flag) then its position (Python's sort is stable,
 * also reversed by rev). */
static int P_kcmp(struct P_out *o, struct P_v a, struct P_v b, bool cs)
{
    size_t i;
    int x, y;
    for (i = 0; i < a.n || i < b.n; i++) {
        if (i == a.n || i == b.n)
            return i == a.n ? -1 : 1;
        x = (unsigned char)a.p[i];
        y = (unsigned char)b.p[i];
        if (!cs && x >= 'A' && x <= 'Z')
            x += 'a' - 'A';
        if (!cs && y >= 'A' && y <= 'Z')
            y += 'a' - 'A';
        if (x != y) {
            if (!cs && (x >= 0x80 || y >= 0x80))  /* (lowered maybe otherwise) */
                o->err = true;
            return x < y ? -1 : 1;
        }
    }
    return 0;
}

static const char *P_jsnext(struct P_out *o, struct P_v v, size_t n, const char *prev,
                            bool cs, bool rev)
{
    const char *s, *best = NULL;
    struct P_v pk = {"", 0, 2}, k, bk = {"", 0, 2};
    size_t i, sn = o->sn, sc = o->sc;  /* (the keys' scratch given back) */
    int c;
    if (prev != NULL)
        pk = P_jitem(o, v, prev);
    for (i = 0, s = P_jfirst(v); i < n; i++, s = P_jnext(v, s)) {
        k = P_jitem(o, v, s);
        if (prev != NULL) {
            c = rev ? P_kcmp(o, pk, k, cs) : P_kcmp(o, k, pk, cs);
            if (c < 0 || (c == 0 && s <= prev))
                continue;
        }
        if (best != NULL) {
            c = rev ? P_kcmp(o, bk, k, cs) : P_kcmp(o, k, bk, cs);
            if (c > 0 || (c == 0 && s > best))
                continue;
        }
        best = s;
        bk = k;
    }
    o->sn = sn;
    o->sc = sc;
    return best != NULL ? best : P_jfirst(v);  /* (keys not decoded: the render fails) */
}
""")


def closure(used: set[str]) -> set[str]:
    """*used* and the helpers they call (also of the general ones: put, eq,
    put_v)."""
    out = set(used)
    stack = [n for n in used if n in _C]
    while stack:
        for dep in _C[stack.pop()][1]:
            if dep not in out:
                out.add(dep)
                if dep in _C:
                    stack.append(dep)
    return out


_helper("segs_str", ("alloc",), r"""
/* The string of the segments s[0, ns) of a growing string (see P_seg,
 * P_seg_v) as one, copied to scratch (it may be set again or grow
 * later); an empty one where scratch is too small (the render returns
 * (size_t)-1). */
static struct P_v P_segs_str(struct P_out *o, const struct P_chat *st,
                             const struct P_seg *s, size_t ns)
{
    size_t n = P_seg_n(st, s, ns), t, j, m = 0;
    struct P_v v, r = {"", 0, 2};
    char *d;
    for (t = 0; t < n; t++) {
        v = P_seg_v(st, s, ns, t);
        if (v.n > (size_t)-1 - m) {
            o->n = (size_t)-1;
            return r;
        }
        m += v.n;
    }
    d = P_alloc(o, m);
    if (d == NULL)
        return r;
    r.p = d;
    r.n = m;
    for (t = 0; t < n; t++) {
        v = P_seg_v(st, s, ns, t);
        for (j = 0; j < v.n; j++)
            *d++ = v.p[j];
    }
    return r;
}
""")

_helper("grow", ("join", "alloc"), r"""
/* The string of the n strings at a (a + b of them) as one: in scratch
 * past a[0] where a[0] ends at the bottom of scratch (what was allocated
 * last: a string grown by itself + strings, linear), else joined (see
 * P_join). */
static struct P_v P_grow(struct P_out *o, const struct P_v *a, size_t n)
{
    struct P_v r = a[0];
    size_t i, j, m = 0;
    char *s;
    for (i = 0; i < n; i++)
        if (a[i].k != 2)
            break;
    if (i < n || o->lit || o->sp == NULL || a[0].p + a[0].n != o->sp + o->sn)
        return P_join(o, (struct P_v){(const char *)(const void *)a, n, 4},
                      (struct P_v){"", 0, 2});
    for (i = 1; i < n; i++)
        m += a[i].n;
    s = P_alloc(o, m);
    if (s == NULL)
        return r;
    for (i = 1; i < n; i++)
        for (j = 0; j < a[i].n; j++)
            *s++ = a[i].p[j];
    r.n += m;
    return r;
}
""")


def _c_bytes(s: str) -> str:
    """The UTF-8 of *s* as escapes of a C string literal."""
    return "".join(f"\\x{b:02X}" for b in s.encode())


def _arr(ctype: str, name: str, vals: list[str]) -> str:
    """A static const C array of *vals*."""
    rows = [", ".join(vals[i:i + 8]) for i in range(0, len(vals), 8)]
    return f"static const {ctype} {name}[{len(vals)}] = {{\n    " + ",\n    ".join(rows) + "\n};\n"


def _special_table(tag: str, special: tuple[tuple[int, str], ...]) -> str:
    """The C tables P_<tag>_sc / _so / _ss of code points mapped to strings
    (code point, bytes so[i] to so[i + 1] of ss)."""
    offs = [0]
    for _, to in special:
        offs.append(offs[-1] + len(to.encode()))
    assert offs[-1] < 1 << 16
    strs = "\n".join(f'    "{_c_bytes(to)}"' for _, to in special)
    return (_arr("uint32_t", f"P_{tag}_sc", [f"0x{c:04X}" for c, _ in special])
            + _arr("uint16_t", f"P_{tag}_so", [str(o) for o in offs])
            + f"static const char P_{tag}_ss[{offs[-1] + 1}] =\n{strs};\n")


def _case_tables(tag: str, runs: tuple[tuple[int, int, int, int], ...],
                 special: tuple[tuple[int, str], ...]) -> str:
    """The C tables P_<tag>_* of a case mapping (see case_data), struct of
    arrays: runs (first, last, step, delta), specials (see _special_table)."""
    assert all(st < 256 for _, _, st, _ in runs)
    return (_arr("uint32_t", f"P_{tag}_first", [f"0x{f:04X}" for f, _, _, _ in runs])
            + _arr("uint32_t", f"P_{tag}_last", [f"0x{la:04X}" for _, la, _, _ in runs])
            + _arr("uint8_t", f"P_{tag}_step", [str(st) for _, _, st, _ in runs])
            + _arr("int32_t", f"P_{tag}_delta", [str(d) for _, _, _, d in runs])
            + _special_table(tag, special))


def _range_table(name: str, ranges: tuple[tuple[int, int], ...]) -> str:
    """The C tables P_<name>_first / _last of code point ranges."""
    return (_arr("uint32_t", f"P_{name}_first", [f"0x{f:04X}" for f, _ in ranges])
            + _arr("uint32_t", f"P_{name}_last", [f"0x{la:04X}" for _, la in ranges]))


_helper("casemap", ("utf8",), r"""
/* The last index of t[0..n) (sorted, n > 0) whose value is at most c (0 if
 * none is): a branchless binary search, its trip count of n alone. */
static size_t P_upfind(const uint32_t *t, size_t n, unsigned long c)
{
    size_t base = 0, half;
    for (; n > 1; n -= half) {
        half = n / 2;
        base = t[base + half] <= c ? base + half : base;
    }
    return base;
}

/* The code point at p (n > 0 bytes left) in *c, *k the bytes it takes
 * (UTF-8's, RFC 3629); false (*k 1) of a byte not starting one: a
 * continuation byte, a byte 0xF8 or above, a lead byte whose code point the
 * end cuts off or a byte not continuing breaks, an overlong form, a
 * surrogate's, one beyond U+10FFFF (rule 8: no read past the end). */
static bool P_cpdec(const char *p, size_t n, unsigned long *c, size_t *k)
{
    unsigned char x = (unsigned char)p[0];
    size_t i;
    *k = x < 0x80 ? 1 : x < 0xE0 ? 2 : x < 0xF0 ? 3 : 4;
    *c = *k == 1 ? x : *k == 2 ? x & 0x1FUL : *k == 3 ? x & 0x0FUL : x & 0x07UL;
    if (*k > n || (x & 0xC0) == 0x80 || x >= 0xF8) {
        *k = 1;
        return false;
    }
    for (i = 1; i < *k; i++) {
        if (((unsigned char)p[i] & 0xC0) != 0x80) {
            *k = 1;
            return false;
        }
        *c = *c << 6 | ((unsigned char)p[i] & 0x3FUL);
    }
    if (*k > 1 && (*c < (*k == 2 ? 0x80UL : *k == 3 ? 0x800UL : 0x10000UL)
                   || (*c >= 0xD800 && *c <= 0xDFFF) || *c > 0x10FFFF)) {
        *k = 1;
        return false;
    }
    return true;
}

/* Code point c of the specials sc, so, ss (m > 0 of them: c to bytes so[i]
 * to so[i + 1] of ss, not empty): its string in b (at most 12 bytes), its
 * length; 0 if c is none of them. */
static size_t P_spfind(unsigned long c, char *b, const uint32_t *sc, const uint16_t *so,
                       const char *ss, size_t m)
{
    size_t i = P_upfind(sc, m, c), j;
    if (sc[i] != c)
        return 0;
    for (j = so[i]; j < so[i + 1]; j++)
        b[j - so[i]] = ss[j];
    return (size_t)(so[i + 1] - so[i]);
}

/* Code point c in the case mapping of runs (first, last, step, delta: n of
 * them) and specials (sc, so, ss: m of them): its UTF-8 in b (at most 12
 * bytes), its length. */
static size_t P_casechar(unsigned long c, char *b, const uint32_t *first, const uint32_t *last,
                         const uint8_t *step, const int32_t *delta, size_t n,
                         const uint32_t *sc, const uint16_t *so, const char *ss, size_t m)
{
    size_t i = P_spfind(c, b, sc, so, ss, m);
    if (i > 0)
        return i;
    i = P_upfind(first, n, c);
    if (first[i] <= c && c <= last[i] && (c - first[i]) % step[i] == 0)
        c = (unsigned long)((long)c + delta[i]);
    return P_utf8(c, b);
}
""")

_helper("uptab", ("casemap",), r"""
/* Python's str.upper of Unicode """ + UNICODE_VERSION + r""" (the full case mapping: a code
 * point of a run (first, first + step, ... last) its delta added, a special
 * one (P_up_sc) its string, bytes P_up_so[i] to P_up_so[i + 1] of P_up_ss). */
""" + _case_tables("up", UPPER_RUNS, UPPER_SPECIAL) + r"""
/* The upper of the code point at p (n > 0 bytes left, valid UTF-8) in b
 * (at most 12 bytes), its length; *k the bytes it takes.  A byte not
 * starting a code point (see P_cpdec): itself. */
static size_t P_upone(const char *p, size_t n, char *b, size_t *k)
{
    unsigned long c;
    if (!P_cpdec(p, n, &c, k)) {
        b[0] = p[0];
        return 1;
    }
    return P_casechar(c, b, P_up_first, P_up_last, P_up_step, P_up_delta,
                      sizeof P_up_first / sizeof P_up_first[0], P_up_sc, P_up_so, P_up_ss,
                      sizeof P_up_sc / sizeof P_up_sc[0]);
}
""")

_helper("srep", ("alloc",), r"""
/* Python's v * n of the string v and the int n: n copies of v in scratch
 * (n <= 0: ""; one: v itself). */
static struct P_v P_srep(struct P_out *o, struct P_v v, long n)
{
    struct P_v r = {"", 0, 2};
    char *s;
    size_t i, k;
    if (n <= 0 || v.n == 0)
        return r;
    if (n == 1)
        return v;
    if ((unsigned long)n > (size_t)-1 / v.n) {  /* (beyond any scratch) */
        o->n = (size_t)-1;
        return r;
    }
    k = v.n * (size_t)n;
    s = P_alloc(o, k);
    if (s == NULL)
        return r;
    for (i = 0; i < k; i++)  /* (n copies of v) */
        s[i] = v.p[i % v.n];
    r.p = s;
    r.n = k;
    return r;
}
""")

_helper("upper", ("alloc", "uptab"), r"""
/* Jinja's upper of the string v (valid UTF-8): Python's str.upper, in
 * scratch (no code point changed: v itself).  Serial (rule 9): a step per
 * code point, of varying length in UTF-8 and in its upper. */
static struct P_v P_upper(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_upone(v.p + i, v.n - i, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0; i < v.n; i += k) {
        w = P_upone(v.p + i, v.n - i, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("lotab", ("casemap",), r"""
/* Python's str.lower of Unicode """ + UNICODE_VERSION + r""" (the full case mapping, as
 * upper's: P_lo_*; the capital sigma not in it, see P_loone); the cased
 * code points (P_cased_*) and the case-ignorable ones (P_ign_*, cased or
 * not) its final sigma reads, ranges (first, last). */
""" + _case_tables("lo", LOWER_RUNS, LOWER_SPECIAL) + _range_table("cased", CASED)
    + _range_table("ign", CASE_IGNORABLE) + r"""
/* Code point c is in the ranges first[i]..last[i] (n > 0 of them). */
static bool P_inranges(const uint32_t *first, const uint32_t *last, size_t n, unsigned long c)
{
    size_t i = P_upfind(first, n, c);
    return first[i] <= c && c <= last[i];
}

#define P_LOIGN(c) P_inranges(P_ign_first, P_ign_last, \
                              sizeof P_ign_first / sizeof P_ign_first[0], c)
#define P_LOCASED(c) P_inranges(P_cased_first, P_cased_last, \
                                sizeof P_cased_first / sizeof P_cased_first[0], c)

/* The capital sigma at p[i..i + 2) of p[0..n) is final: a cased code point
 * before it, none after it, case-ignorable ones between skipped (CPython's
 * handle_capital_sigma); a byte not of a code point (see P_cpdec) neither.
 * Each scan stops at a code point not case-ignorable (a sigma too): of the
 * string's sigmas, its code points read at most twice. */
static bool P_lofinal(const char *p, size_t n, size_t i)
{
    unsigned long c = 0;
    size_t j = i, m, k;
    bool cased = false;
    while (j > 0) {  /* back: the code point ending at j */
        for (m = j - 1; m > 0 && j - m < 4 && ((unsigned char)p[m] & 0xC0) == 0x80; m--)
            ;
        if (!P_cpdec(p + m, j - m, &c, &k) || k != j - m)
            return false;
        if (!P_LOIGN(c)) {
            cased = P_LOCASED(c);
            break;
        }
        j = m;
    }
    if (!cased)
        return false;
    for (j = i + 2; j < n; j += k) {
        if (!P_cpdec(p + j, n - j, &c, &k))
            return true;
        if (!P_LOIGN(c))
            return !P_LOCASED(c);
    }
    return true;
}

/* The lower of the code point at p[i] (of p[0..n), i < n, valid UTF-8) in
 * b (at most 12 bytes), its length; *k the bytes it takes.  A byte not
 * starting a code point (see P_cpdec): itself. */
static size_t P_loone(const char *p, size_t n, size_t i, char *b, size_t *k)
{
    unsigned long c;
    if (!P_cpdec(p + i, n - i, &c, k)) {
        b[0] = p[i];
        return 1;
    }
    if (c == 0x3A3)  /* the capital sigma: final or small */
        return P_utf8(P_lofinal(p, n, i) ? 0x3C2 : 0x3C3, b);
    return P_casechar(c, b, P_lo_first, P_lo_last, P_lo_step, P_lo_delta,
                      sizeof P_lo_first / sizeof P_lo_first[0], P_lo_sc, P_lo_so, P_lo_ss,
                      sizeof P_lo_sc / sizeof P_lo_sc[0]);
}
""")

_helper("lower", ("alloc", "lotab"), r"""
/* Jinja's lower of the string v (valid UTF-8): Python's str.lower, in
 * scratch (no code point changed: v itself).  Serial (rule 9): a step per
 * code point, of varying length in UTF-8 and in its lower. */
static struct P_v P_lower(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_loone(v.p, v.n, i, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0; i < v.n; i += k) {
        w = P_loone(v.p, v.n, i, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("titab", ("uptab", "lotab"), r"""
/* The title case of a code point of Unicode """ + UNICODE_VERSION + r""" (its upper
 * (P_upone) but of P_ti_sc: bytes P_ti_so[i] to P_ti_so[i + 1] of
 * P_ti_ss), as Python's str.capitalize of its first code point and
 * str.title of a code point not after a cased one read it (P_caone at 0);
 * P_caone past 0: the lower (P_loone, of the whole string: a capital
 * sigma's context too). */
""" + _special_table("ti", TITLE_SPECIAL) + r"""
/* The capitalize of the code point at p[i] (of p[0..n), i < n) in b (at
 * most 12 bytes), its length; *k the bytes it takes. */
static size_t P_caone(const char *p, size_t n, size_t i, char *b, size_t *k)
{
    unsigned long c;
    size_t t;
    if (i > 0)
        return P_loone(p, n, i, b, k);
    if (P_cpdec(p, n, &c, k)) {
        t = P_spfind(c, b, P_ti_sc, P_ti_so, P_ti_ss, sizeof P_ti_sc / sizeof P_ti_sc[0]);
        if (t > 0)
            return t;
    }
    return P_upone(p, n, b, k);
}
""")

_helper("casefold", ("alloc", "casemap"), r"""
/* Python's str.casefold of Unicode """ + UNICODE_VERSION + r""" (the full case folding of
 * each code point, no context; tables as upper's: P_fo_*). */
""" + _case_tables("fo", FOLD_RUNS, FOLD_SPECIAL) + r"""
/* The casefold of the code point at p (n > 0 bytes left) in b (at most 12
 * bytes), its length; *k the bytes it takes.  A byte not starting a code
 * point (see P_cpdec): itself. */
static size_t P_foone(const char *p, size_t n, char *b, size_t *k)
{
    unsigned long c;
    if (!P_cpdec(p, n, &c, k)) {
        b[0] = p[0];
        return 1;
    }
    return P_casechar(c, b, P_fo_first, P_fo_last, P_fo_step, P_fo_delta,
                      sizeof P_fo_first / sizeof P_fo_first[0], P_fo_sc, P_fo_so, P_fo_ss,
                      sizeof P_fo_sc / sizeof P_fo_sc[0]);
}

/* Python's str.casefold of the string v (valid UTF-8), in scratch (no code
 * point changed: v itself).  Serial (rule 9): a step per code point, of
 * varying length in UTF-8 and in its casefold. */
static struct P_v P_casefold(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_foone(v.p + i, v.n - i, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0; i < v.n; i += k) {
        w = P_foone(v.p + i, v.n - i, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("swapcase", ("alloc", "uptab", "lotab"), r"""
/* Python's str.swapcase of Unicode """ + UNICODE_VERSION + r""" (CPython's do_swapcase): the
 * Uppercase code points (P_swup_*) and the Lowercase ones (P_swlo_*), ranges
 * (first, last), as str.isupper, str.islower read them. */
""" + _range_table("swup", CASES["upper"]) + _range_table("swlo", CASES["lower"]) + r"""
/* The swapcase of the code point at p[i] (of p[0..n), i < n) in b (at most
 * 12 bytes), its length; *k the bytes it takes: an Uppercase one its lower
 * (P_loone: a capital sigma's context too), a Lowercase one its upper, any
 * other (a titlecase one, a byte not starting a code point) itself. */
static size_t P_swone(const char *p, size_t n, size_t i, char *b, size_t *k)
{
    unsigned long c;
    size_t j;
    if (P_cpdec(p + i, n - i, &c, k)) {
        if (P_inranges(P_swup_first, P_swup_last, sizeof P_swup_first / sizeof P_swup_first[0],
                       c))
            return P_loone(p, n, i, b, k);
        if (P_inranges(P_swlo_first, P_swlo_last, sizeof P_swlo_first / sizeof P_swlo_first[0],
                       c))
            return P_upone(p + i, n - i, b, k);
    }
    for (j = 0; j < *k; j++)
        b[j] = p[i + j];
    return *k;
}

/* Python's str.swapcase of the string v (valid UTF-8), in scratch (no code
 * point changed: v itself).  Serial (rule 9): a step per code point, of
 * varying length in UTF-8 and in its swapcase. */
static struct P_v P_swapcase(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_swone(v.p, v.n, i, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0; i < v.n; i += k) {
        w = P_swone(v.p, v.n, i, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("capitalize", ("alloc", "titab"), r"""
/* Jinja's capitalize of the string v (valid UTF-8): Python's
 * str.capitalize, in scratch (no code point changed: v itself).  Serial
 * (rule 9): a step per code point, of varying length in UTF-8 and in its
 * capitalize. */
static struct P_v P_capitalize(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_caone(v.p, v.n, i, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0; i < v.n; i += k) {
        w = P_caone(v.p, v.n, i, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("ptitle", ("alloc", "titab"), r"""
/* The case-ignorable code points cased too (str.title's cased: P_cased_*
 * and these), ranges (first, last). */
""" + _range_table("cig", CASED_IGNORABLE) + r"""
/* Python's str.title of the string v (valid UTF-8), in scratch (no code
 * point changed: v itself): a code point after a cased one (P_LOCASED,
 * P_cig_*) its lower (P_loone, of the whole string: a capital sigma's
 * context too), else its title case (P_caone of it first).  Serial (rule
 * 9): a step per code point, its case by the one before it. */
static size_t P_ptone(struct P_v v, size_t i, bool *cased, char *b, size_t *k)
{
    unsigned long c;
    size_t m, w = *cased ? P_loone(v.p, v.n, i, b, k) : P_caone(v.p + i, v.n - i, 0, b, k);
    *cased = P_cpdec(v.p + i, v.n - i, &c, &m)
        && (P_LOCASED(c) || P_inranges(P_cig_first, P_cig_last,
                                       sizeof P_cig_first / sizeof P_cig_first[0], c));
    return w;
}

static struct P_v P_ptitle(struct P_out *o, struct P_v v)
{
    char b[12], *s;
    size_t i, j, k, w, n = 0;
    bool same = true, cased = false;
    for (i = 0; i < v.n; i += k) {  /* its length */
        w = P_ptone(v, i, &cased, b, &k);
        for (j = 0; same && j < w; j++)
            same = w == k && b[j] == v.p[i + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0, cased = false; i < v.n; i += k) {
        w = P_ptone(v, i, &cased, b, &k);
        for (j = 0; j < w; j++)
            *s++ = b[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("title", ("alloc", "uptab", "lotab"), r"""
/* A code point of Jinja's title's word separators at s[0, n) (n > 0):
 * whitespace (P_space: str.isspace, re's \s), '-', '(', '{', '[', '<'; its
 * length, else 0. */
static size_t P_titlesep(const char *s, size_t n)
{
    return *s == '-' || *s == '(' || *s == '{' || *s == '[' || *s == '<' ? 1 : P_space(s, n);
}

/* One step of Jinja's title of v at v.p[*i] (i < v.n): the code point's
 * bytes in t (at most 12), their length; *i past it; *word the end of the
 * word it is in (a separator (P_titlesep): itself, *word *i; a word's first
 * code point: its upper (P_upone), *word its end; the rest of a word: its
 * lower (P_loone) in v.p[start of the rest, *word) alone, a capital sigma's
 * context too, as do_title's item[1:].lower()). */
static size_t P_titleone(struct P_v v, size_t *i, size_t *word, size_t *rest, char *t)
{
    size_t k, w = P_titlesep(v.p + *i, v.n - *i);
    if (w > 0) {  /* a separator: itself */
        for (k = 0; k < w; k++)
            t[k] = v.p[*i + k];
        *i += w;
        *word = *i;
        return w;
    }
    if (*i >= *word) {  /* a word's first code point */
        w = P_upone(v.p + *i, v.n - *i, t, &k);
        *i += k;
        for (*word = *i; *word < v.n && P_titlesep(v.p + *word, v.n - *word) == 0; ++*word)
            ;  /* (a separator starts at a byte < 0x80 or a lead byte) */
        *rest = *i;
        return w;
    }
    w = P_loone(v.p + *rest, *word - *rest, *i - *rest, t, &k);
    *i += k;
    return w;
}

/* Jinja's title of the string v (valid UTF-8): do_title, in scratch (no
 * code point changed: v itself).  Serial (rule 9): a step per code point,
 * of varying length in UTF-8 and in its title. */
static struct P_v P_title(struct P_out *o, struct P_v v)
{
    char t[12], *s;
    size_t i, j, k, w, word = 0, rest = 0, n = 0;
    bool same = true;
    for (i = 0; i < v.n;) {  /* its length */
        k = i;
        w = P_titleone(v, &i, &word, &rest, t);
        for (j = 0; same && j < w; j++)
            same = w == i - k && t[j] == v.p[k + j];
        n += w;
    }
    if (same)
        return v;
    s = P_alloc(o, n);
    if (s == NULL)
        return v;
    for (i = 0, word = 0; i < v.n;) {
        w = P_titleone(v, &i, &word, &rest, t);
        for (j = 0; j < w; j++)
            *s++ = t[j];
    }
    v.p = s - n;
    v.n = n;
    return v;
}
""")

_helper("rcount", ("jint",), r"""
/* v (an int, a bool or none) as replace's count: none -1 (all), a bool 1
 * or 0, an int its value (see P_jint). */
static long P_rcount(struct P_out *o, struct P_v v)
{
    return v.k == 1 ? -1L : P_jint(o, v);
}
""")

_helper("indent", ("alloc", "lline"), r"""
/* d[n] = c where d is not NULL; n + 1, at most (size_t)-1 (beyond: P_alloc
 * of it fails). */
static size_t P_iput(char *d, size_t n, const char *p, size_t k)
{
    size_t j;
    for (j = 0; d != NULL && j < k; j++)  /* Serial (rule 9): a copy */
        d[n + j] = p[j];
    return n <= (size_t)-1 - k ? n + k : (size_t)-1;
}

/* Jinja's indent of the string v (of none, undefined Jinja's error: the
 * error flag): the lines of Python's splitlines of v and "\n" (those of v
 * (see P_lline), then an empty one where v is empty or ends in a break but
 * a lone "\r", one break with the "\n") joined by "\n", a line after the
 * first (blank: an empty one too; first: the first too) after ind; in
 * scratch.  Serial (rule 9): two passes, its length, then its text. */
static struct P_v P_indent(struct P_out *o, struct P_v v, struct P_v ind, bool first,
                           bool blank)
{
    struct P_v r = {"", 0, 2};
    char *d = NULL;
    size_t pass, i, a, b = 0, n = 0, k;
    bool extra;
    if (v.k != 2) {
        o->err = true;
        return r;
    }
    for (pass = 0; pass < 2; pass++) {
        n = 0;
        i = 0;
        k = 0;
        while (i < v.n) {  /* the lines of v */
            a = i;
            i = P_lline(v.p, v.n, i, false, &b);
            if (k > 0)
                n = P_iput(d, n, "\n", 1);
            if (k == 0 ? first : blank || b > a)
                n = P_iput(d, n, ind.p, ind.n);
            n = P_iput(d, n, v.p + a, b - a);
            k++;
        }
        extra = v.n == 0 || (b < v.n && !(v.n - b == 1 && v.p[b] == '\r'));
        if (extra) {  /* the empty line */
            if (k > 0)
                n = P_iput(d, n, "\n", 1);
            if (k == 0 ? first : blank)
                n = P_iput(d, n, ind.p, ind.n);
        }
        if (pass == 0) {
            if (n == 0)
                return r;
            d = P_alloc(o, n);
            if (d == NULL)  /* (scratch full) */
                return r;
        }
    }
    r.p = d;
    r.n = n;
    return r;
}
""")

_helper("replace", ("alloc",), r"""
/* n + w, at most (size_t)-1 (beyond: P_alloc of it fails). */
#define P_ADDSAT(n, w) ((n) <= (size_t)-1 - (w) ? (n) + (w) : (size_t)-1)

/* The places Python's s.replace(a, b, count) replaces (count < 0: all; of
 * an empty a each place between code points and both ends: UTF-8, a byte
 * not a continuation byte starts one), up to count: *k of them; d (NULL:
 * none) gets the result; its length.  A comparison of a at each place of s:
 * of a's length times s's.  Serial (rule 9). */
static size_t P_replaces(struct P_v s, struct P_v a, struct P_v b, long count, char *d,
                         size_t *k)
{
    size_t i = 0, j, n = 0;
    *k = 0;
    while ((count < 0 || *k < (unsigned long)count) && (a.n == 0 ? i <= s.n : i + a.n <= s.n)) {
        for (j = 0; j < a.n && s.p[i + j] == a.p[j]; j++)
            ;
        if (j == a.n) {  /* a at i: b for it */
            for (j = 0; d != NULL && j < b.n; j++)
                d[n + j] = b.p[j];
            n = P_ADDSAT(n, b.n);
            ++*k;
            i += a.n;
            if (a.n > 0)
                continue;
            if (i == s.n)
                break;
        }
        do {  /* a byte (of an empty a: a code point) kept */
            if (d != NULL)
                d[n] = s.p[i];
            n = P_ADDSAT(n, 1);
            i++;
        } while (a.n == 0 && i < s.n && ((unsigned char)s.p[i] & 0xC0) == 0x80);
    }
    for (; i < s.n; i++) {  /* the rest */
        if (d != NULL)
            d[n] = s.p[i];
        n = P_ADDSAT(n, 1);
    }
    return n;
}

/* Jinja's replace of the string s (old a, new b, count; see P_replaces), in
 * scratch (none replaced: s itself; too small: the render fails). */
static struct P_v P_replace(struct P_out *o, struct P_v s, struct P_v a, struct P_v b,
                            long count)
{
    size_t n, k;
    char *d;
    if (count == 0 || a.n > s.n)
        return s;
    n = P_replaces(s, a, b, count, NULL, &k);
    if (k == 0)
        return s;
    d = P_alloc(o, n);
    if (d == NULL)
        return s;
    P_replaces(s, a, b, count, d, &k);
    s.p = d;
    s.n = n;
    return s;
}
""")

_helper("pad", ("alloc",), r"""
/* Python's str.ljust (mode 0), rjust (1), center (2) of v to width code
 * points, filled with the code point f[0, fn); zfill (3, f "0"): its zeros
 * after a leading sign.  As wide or wider: v itself; else in scratch.  Of
 * none, undefined Jinja's error (the error flag). */
static struct P_v P_pad(struct P_out *o, struct P_v v, long width, const char *f, size_t fn,
                        int mode)
{
    size_t i, j, n = 0, pad, left;
    char *s;
    if (v.k != 2) {
        o->err = true;
        return v;
    }
    for (i = 0; i < v.n; i++)  /* its code points */
        n += ((unsigned char)v.p[i] & 0xc0) != 0x80;
    if (width <= 0 || (unsigned long)width <= n)
        return v;
    pad = (size_t)width - n;
    if (pad > o->sc - o->sn) {  /* (scratch too small; fn * pad then fits) */
        o->n = (size_t)-1;
        return v;
    }
    left = mode == 0 ? 0 : mode == 2 ? pad / 2 + (pad & (size_t)width & 1) : pad;
    s = P_alloc(o, v.n + pad * fn);
    if (s == NULL)
        return v;
    for (i = 0; i < pad; i++)  /* (pad i: left of v, or right of it) */
        for (j = 0; j < fn; j++)
            s[i * fn + (i < left ? 0 : v.n) + j] = f[j];
    for (i = 0; i < v.n; i++)
        s[left * fn + i] = v.p[i];
    if (mode == 3 && v.n != 0 && (v.p[0] == '+' || v.p[0] == '-')) {
        s[0] = v.p[0];
        s[left] = '0';
    }
    v.p = s;
    v.n += pad * fn;
    return v;
}
""")

_helper("etabs", ("alloc",), r"""
/* Python's str.expandtabs(ts) of v: a tab spaces up to the next column a
 * multiple of ts (ts <= 0: none), the column in code points since the
 * last \n or \r; in scratch (no tab: v itself; too wide for scratch: the
 * render returns (size_t)-1).  Of none, undefined Jinja's error (the
 * error flag).  Serial (rule 9): a column depends on every code point
 * before it; two passes, the length, then the bytes. */
static struct P_v P_etabs(struct P_out *o, struct P_v v, long ts)
{
    size_t i, col, n = 0, room = o->sc - o->sn;
    unsigned long k;
    char *s = NULL;
    int pass;
    if (v.k != 2) {
        o->err = true;
        return v;
    }
    for (i = 0; i < v.n && v.p[i] != '\t'; i++)
        ;
    if (i == v.n)
        return v;
    for (pass = 0; pass < 2; pass++) {
        for (i = 0, col = 0, n = 0; i < v.n; i++) {
            if (v.p[i] == '\t') {
                k = ts > 0 ? (unsigned long)ts - (unsigned long)col % (unsigned long)ts : 0;
                if (n > room || k > (unsigned long)(room - n)) {  /* (n + k: no overflow) */
                    o->n = (size_t)-1;
                    return v;
                }
                col += (size_t)k;
                for (; k > 0; k--, n++)  /* (at most room: see above) */
                    if (pass == 1)
                        s[n] = ' ';
                continue;
            }
            if (pass == 1)
                s[n] = v.p[i];
            n++;
            if (v.p[i] == '\n' || v.p[i] == '\r')
                col = 0;
            else if (((unsigned char)v.p[i] & 0xc0) != 0x80)
                col++;
        }
        if (pass == 0) {
            s = P_alloc(o, n);
            if (s == NULL)
                return v;
        }
    }
    v.p = s;
    v.n = n;
    return v;
}
""")

_helper("mreplace", ("replace",), r"""
/* Python's str.replace of the string s (old a, new b, count; see
 * P_replace); of none, undefined (any of them) Jinja's, Python's error:
 * the error flag. */
static struct P_v P_mreplace(struct P_out *o, struct P_v s, struct P_v a, struct P_v b,
                             long count)
{
    if (s.k != 2 || a.k != 2 || b.k != 2) {
        o->err = true;
        return s;
    }
    return P_replace(o, s, a, b, count);
}
""")

_helper("mpart", (), r"""
/* A part of an attribute path: a key (k, kn bytes; codes: its attribute's,
 * see P_jattr) or (k NULL) an int index i. */
struct P_mpart {
    const char *k;
    size_t kn;
    long i;
    unsigned codes;
};
""")

_helper("jmapattr", ("mpart", "jtrue", "jlist", "valloc", "jattr", "jidx"), r"""
/* Jinja's map(attribute=..., default=d) of v as a list: per item of
 * Python's list of v (see P_jlist) Jinja's getitem of each of the np parts
 * pt (undefined: d where dflt, after each part; of undefined Jinja's
 * error), in scratch; of v false (none, 0, "", empty) an empty list. */
static struct P_v P_jmapattr(struct P_out *o, struct P_v v, const struct P_mpart *pt,
                             size_t np, struct P_v d, bool dflt)
{
    struct P_v l = {0, 0, 4}, *items, x;
    const struct P_v *s;
    size_t i, j;
    if (!P_jtrue(v))
        return l;
    l = P_jlist(o, v);
    s = (const struct P_v *)(const void *)l.p;
    if (l.n == 0)
        return l;
    items = P_valloc(o, l.n);
    if (items == NULL) {  /* (scratch full) */
        l.n = 0;
        return l;
    }
    for (i = 0; i < l.n; i++) {
        x = s[i];
        for (j = 0; j < np; j++) {
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
            if (dflt && x.k == 0)
                x = d;
        }
        items[i] = x;
    }
    l.p = (const char *)(const void *)items;
    return l;
}
""")

_helper("jstrmod", ("jstr",), r"""
/* Python's s % n of the string s (kind 2; JSON text of one: decoded) and
 * the int n: where it raises the error flag (else its result a string,
 * never equal to an int).  Its format: "%%" or a conversion ("(" a key:
 * of an int Python's TypeError; flags of "-+ #0", a width of digits, "."
 * and digits, one of "h", "l", "L", a type of "diouxXeEfFgGcrsa"; "*" an
 * argument more; "c" of n in [0, 0x10ffff]); exactly one conversion, else
 * Python's TypeError, ValueError, OverflowError.  A width, a precision of
 * more than 9 digits not translated (Python's string of it gigabytes;
 * beyond its range its error): the error flag. */
static bool P_jstrmod_in(char c, const char *set)
{
    for (; *set != '\0'; set++)
        if (*set == c)
            return true;
    return false;
}

static void P_jstrmod(struct P_out *o, struct P_v s, long n)
{
    size_t i, k = 0, d;
    if (s.k == 3)
        s = P_jstr(o, s.p);
    for (i = 0; i < s.n; i++) {
        if (s.p[i] != '%')
            continue;
        if (++i < s.n && s.p[i] == '%')
            continue;
        while (i < s.n && P_jstrmod_in(s.p[i], "-+ #0"))
            i++;
        for (d = 0; i < s.n && s.p[i] >= '0' && s.p[i] <= '9'; d++)
            i++;
        if (d > 9)
            goto fail;
        if (i < s.n && s.p[i] == '.') {
            for (d = 0, i++; i < s.n && s.p[i] >= '0' && s.p[i] <= '9'; d++)
                i++;
            if (d > 9)
                goto fail;
        }
        if (i < s.n && P_jstrmod_in(s.p[i], "hlL"))
            i++;
        if (i >= s.n || !P_jstrmod_in(s.p[i], "diouxXeEfFgGcrsa"))
            goto fail;  /* (also "(", "*": an argument more) */
        if (s.p[i] == 'c' && (n < 0 || n > 0x10ffffL))
            goto fail;
        k++;
    }
    if (k == 1)
        return;
fail:
    o->err = true;
}
""")

_helper("jmodeq", ("jint", "mod", "jstrmod"), r"""
/* Python's v % n == r of v (a template value of the tools) and the ints n,
 * r: of a string false (its % format a string, see P_jstrmod: or its
 * error); else the remainder of an int, a bool (see P_jint: of another
 * value, of n 0 the error flag). */
static bool P_jmodeq(struct P_out *o, struct P_v v, long n, long r)
{
    if (v.k == 2 || (v.k == 3 && v.n > 0 && v.p[0] == '"')) {
        P_jstrmod(o, v, n);
        return false;
    }
    return P_mod(o, P_jint(o, v), n) == r;
}
""")

_helper("jselattr", ("mpart", "jtrue", "jlist", "valloc", "jattr", "jidx", "jeq", "jeqc",
                     "jhasv", "jtest", "jcmpv", "jmodeq"), r"""
/* Jinja's selectattr (rej: rejectattr) of v as a list: the items of
 * Python's list of v (see P_jlist) whose attribute (Jinja's getitem of each
 * of the np parts pt, see P_jmapattr; of undefined Jinja's error) passes
 * the test (rej: fails it): 0 its truth, 1 == w, 2 != w, 3 defined, 4
 * undefined, 5 none, 6 string, 7 in w (w: a string, none, or an int's or a
 * bool's JSON text, kind 3; of in a list of them: Python's in); of w any
 * value: 8 == w, 9 != w (see P_jeq), 10 in w (see P_jhasv); 11 to 19
 * P_jtest's type test test - 11 (mapping 0, ..., false 8); 20 to 23 >,
 * >=, <, <= w (Python's ordering, see P_jcmpv); 24 odd, 25 even, 26
 * divisibleby (long)w.n (Python's %, see P_jmodeq); in scratch;
 * of v false (none, 0, "", empty) none; lim items at most (Jinja's
 * generator iterated up to the lim-th: no item after it tested). */
static struct P_v P_jselattr(struct P_out *o, struct P_v v, const struct P_mpart *pt,
                             size_t np, int test, struct P_v w, bool rej, size_t lim)
{
    struct P_v l = {0, 0, 4}, *items, x;
    const struct P_v *s;
    size_t i, j, n = 0;
    bool ok;
    if (!P_jtrue(v))
        return l;
    l = P_jlist(o, v);
    s = (const struct P_v *)(const void *)l.p;
    if (l.n == 0)
        return l;
    items = P_valloc(o, l.n);
    if (items == NULL) {  /* (scratch full) */
        l.n = 0;
        return l;
    }
    for (i = 0; i < l.n && n < lim && !o->err; i++) {  /* (Jinja's error: ends it) */
        x = s[i];
        for (j = 0; j < np; j++)
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
        switch (test) {
        case 0: ok = x.k != 0 && x.k != 1 && P_jtrue(x); break;
        case 1: case 2:
            ok = w.k == 3 ? P_jeqc(x, w.p, w.n) : P_jeq(o, x, w);
            ok = ok != (test == 2);
            break;
        case 3: ok = x.k != 0; break;
        case 4: ok = x.k == 0; break;
        case 5: ok = x.k == 1; break;
        case 7:
            ok = false;
            for (j = 0; !ok && j < w.n; j++) {
                struct P_v c = ((const struct P_v *)(const void *)w.p)[j];
                ok = c.k == 3 ? P_jeqc(x, c.p, c.n) : P_jeq(o, x, c);
            }
            break;
        case 8: case 9: ok = P_jeq(o, x, w) != (test == 9); break;
        case 10: ok = P_jhasv(o, x, w); break;
        case 6: ok = x.k == 2; break;
        case 20: ok = P_jcmpv(o, x, w) > 0; break;
        case 21: ok = P_jcmpv(o, x, w) >= 0; break;
        case 22: ok = P_jcmpv(o, x, w) < 0; break;
        case 23: ok = P_jcmpv(o, x, w) <= 0; break;
        case 24: case 25: case 26:  /* (see P_jmodeq) */
            ok = P_jmodeq(o, x, test == 26 ? (long)w.n : 2L, test == 24);
            break;
        default: ok = P_jtest(x, test - 11); break;
        }
        if (ok != rej)
            items[n++] = s[i];
    }
    l.p = (const char *)(const void *)items;
    l.n = n;
    return l;
}
""")

_helper("jhead", ("jtrue", "jlist"), r"""
/* Python's list of v (see P_jlist) up to its first item (a generator over
 * it iterated up to its first: no later item read); v false (none, 0, "",
 * empty, undefined) itself (the generator's own case). */
static struct P_v P_jhead(struct P_out *o, struct P_v v)
{
    struct P_v l;
    if (!P_jtrue(v))
        return v;
    l = P_jlist(o, v);
    if (l.n > 1)
        l.n = 1;
    return l;
}
""")

_helper("jdict", ("valloc", "vitems", "jcount", "jfirst", "jnext", "jitem", "jmember",
                  "eq"), r"""
/* Python's dict(b, k=v, ...) (the n key, value pairs at s, built as a
 * literal's, see P_list; none: s a null pointer): the members of b (a dict,
 * an object; else not translated or Python's error, of undefined Jinja's
 * (its keys): the error flag), each key of s replacing
 * its value in place, else appended; in scratch.  Serial (rule 9): each key
 * looked up among those before it (Python's dict as a scan: m (m - 1) / 2
 * comparisons at most; of an object a key twice: its last value, json's). */
static struct P_v P_jdict(struct P_out *o, struct P_v b, const struct P_v *s, size_t n)
{
    struct P_v d = {0, 0, 5}, *v, key;
    const char *c;
    size_t m = 0, nb = 0, i, j;
    if (s != NULL)
        o->lit--;
    if (b.k == 5 || (b.k == 3 && b.p[0] == '{'))
        nb = b.k == 5 ? b.n : P_jcount(b);
    else {
        o->err = true;
        return d;
    }
    v = P_valloc(o, 2 * (nb + n));
    if (v == NULL)  /* (scratch full) */
        return d;
    d.p = (const char *)(const void *)v;
    for (j = 0, c = nb && b.k == 3 ? P_jfirst(b) : 0; j < nb + n; j++) {
        if (j >= nb) {
            key = s[2 * (j - nb)];
        } else if (b.k == 5) {
            key = P_vitems(b)[2 * j];
        } else {
            key = P_jitem(o, b, c);
        }
        for (i = 0; i < m && !P_eq(v[2 * i], key); i++)
            ;
        if (i == m)
            v[2 * m++] = key;
        if (j >= nb)
            v[2 * i + 1] = s[2 * (j - nb) + 1];
        else if (b.k == 5)
            v[2 * i + 1] = P_vitems(b)[2 * j + 1];
        else {
            v[2 * i + 1] = P_jmember(o, b, c);
            c = P_jnext(b, c);
        }
    }
    d.n = m;
    return d;
}
""")

_helper("jdcmp", ("jdec", "numcmp"), r"""
/* Python's order of two JSON numbers or bools (s, n bytes; t, m bytes;
 * see P_jdec, P_numcmp): -1, 0, 1 by value. */
static int P_jdcmp(const char *s, size_t n, const char *t, size_t m)
{
    struct P_num a, b;
    (void)P_jdec(s, n, &a);
    (void)P_jdec(t, m, &b);
    return P_numcmp(&a, &b);
}
""")

_helper("jsum", ("mpart", "jlist", "vitems", "jattr", "jidx", "jint"), r"""
/* Jinja's sum of v (a value of the template, built at the render) from s
 * (within [-2147483647, 2147483647]): Python's sum of Python's list of v
 * (see P_jlist), of each item's attribute (Jinja's getitem of the np parts
 * pt, see P_jattr, P_jidx; none: the item), left to right: of ints, bools
 * an int (see P_jint: of floats not translated; another item Python's
 * error: the error flag, 0); a sum beyond [-2147483647, 2147483647] not
 * translated (the error flag, 0), partial sums beyond it as Python's (the
 * sum s + c * 2^31, c counting the carries).  Scratch full: the render
 * returns (size_t)-1. */
static long P_jsum(struct P_out *o, struct P_v v, long s, const struct P_mpart *pt,
                   size_t np)
{
    struct P_v l = P_jlist(o, v), x;
    const struct P_v *a;
    size_t i, j;
    long y, c = 0;
    if (o->err)  /* (Python's error: not iterated) */
        return 0;
    a = P_vitems(l);
    for (i = 0; i < l.n; i++) {  /* Serial (rule 9): Python's, item by item */
        x = a[i];
        for (j = 0; j < np; j++)  /* Serial (rule 9): the parts in turn */
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
        y = P_jint(o, x);
        if (o->err)
            return 0;
        if (y > 0 && s > 2147483647L - y) {  /* (s + y - 2^31, a carry up) */
            s = (s - 2147483647L - 1) + y;
            c++;
        } else if (y < 0 && s < -2147483647L - y) {  /* (s + y + 2^31, down) */
            s = (s + 2147483647L + 1) + y;
            c--;
        } else {
            s += y;
        }
    }
    if (c == 1 && s < 0)
        return (s + 2147483647L) + 1;
    if (c == -1 && s > 0)
        return (s - 2147483647L) - 1;
    if (c != 0) {  /* (beyond ours) */
        o->err = true;
        return 0;
    }
    return s;
}
""")

_helper("skcmp1", ("jdec", "jdcmp", "jeq", "jfor", "jfirst", "jnext", "jitem"), r"""
/* Python's order of two sort keys a, b (Python's list compare of [a] and
 * [b]: equal (==) 0, else a < b): strings by code point (UTF-8 bytes),
 * numbers and bools by value, none and none, undefined and undefined, two
 * lists or dicts P_jeq finds equal equal; else Python's error (the error
 * flag; 0): a string and a number, none and another; two unequal dicts
 * (two unequal lists: see P_skcmp). */
static int P_skcmp1(struct P_out *o, struct P_v a, struct P_v b)
{
    size_t i;
    struct P_num m;
    if (a.k == 2 && b.k == 2) {
        for (i = 0; i < a.n && i < b.n && a.p[i] == b.p[i]; i++)
            ;
        if (i < a.n && i < b.n)
            return (unsigned char)a.p[i] < (unsigned char)b.p[i] ? -1 : 1;
        return a.n == b.n ? 0 : a.n < b.n ? -1 : 1;
    }
    if (a.k == 3 && b.k == 3 && P_jdec(a.p, a.n, &m) && P_jdec(b.p, b.n, &m))
        return P_jdcmp(a.p, a.n, b.p, b.n);
    if (a.k == b.k && (a.k == 0 || a.k == 1))
        return 0;
    if (a.k >= 3 && b.k >= 3 && P_jeq(o, a, b))  /* (equal containers: ==) */
        return 0;
    o->err = true;
    return 0;
}

/* Whether v is an array, a list. */
static bool P_skarr(struct P_v v)
{
    return v.k == 4 || (v.k == 3 && v.p[0] == '[');
}

/* P_skcmp1, but of two lists Python's: the first elements not == (P_jeq)
 * compared by P_skcmp1 (of them two unequal lists, dicts: not translated,
 * the error flag), else the shorter first.  Serial (rule 9): the
 * elements in turn, up to the first unequal pair. */
static int P_skcmp(struct P_out *o, struct P_v a, struct P_v b)
{
    size_t na, nb, i;
    const char *sa, *sb;
    struct P_v x, y;
    if (!P_skarr(a) || !P_skarr(b) || P_jeq(o, a, b))
        return P_skcmp1(o, a, b);
    na = P_jfor(o, a);
    nb = P_jfor(o, b);
    sa = na ? P_jfirst(a) : NULL;
    sb = nb ? P_jfirst(b) : NULL;
    for (i = 0; i < na && i < nb; i++) {
        x = P_jitem(o, a, sa);
        y = P_jitem(o, b, sb);
        if (!P_jeq(o, x, y))
            return P_skcmp1(o, x, y);
        sa = P_jnext(a, sa);
        sb = P_jnext(b, sb);
    }
    return na == nb ? 0 : na < nb ? -1 : 1;
}
""")

_helper("jsort", ("mpart", "jlist", "vitems", "valloc", "jattr", "jidx", "skcmp1",
                  "jeq", "lower", "jfor", "jfirst", "jnext", "jitem"), r"""
/* Jinja's sort of v: Python's sorted of Python's list of v (see P_jlist)
 * by the key of each item (Jinja's getitem of the np parts pt, see
 * P_jattr, P_jidx; without cs a string's key its lower, P_lower), stable,
 * by descending keys where rev (equal keys in their order); keys Python
 * cannot order: Python's error (see P_skcmp).  In scratch.  Serial (rule
 * 9): a merge sort, runs of 1, 2, 4, ... merged in turn (n log n
 * comparisons). */
static struct P_v P_jsort(struct P_out *o, struct P_v v, bool rev, bool cs,
                          const struct P_mpart *pt, size_t np)
{
    struct P_v l = P_jlist(o, v), r = {0, 0, 4}, x, *k, *it, *k2, *it2, *t;
    const struct P_v *a;
    size_t i, j, w, lo, mid, hi, p, q;
    int c;
    if (l.k != 4 || l.n == 0)
        return l;
    a = P_vitems(l);
    k = P_valloc(o, l.n);
    it = P_valloc(o, l.n);
    k2 = P_valloc(o, l.n);
    it2 = P_valloc(o, l.n);
    if (k == NULL || it == NULL || k2 == NULL || it2 == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < l.n; i++) {
        x = a[i];
        for (j = 0; j < np; j++)
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
        k[i] = !cs && x.k == 2 ? P_lower(o, x) : x;
        it[i] = a[i];
    }
    for (w = 1; w < l.n; w *= 2) {
        for (lo = 0; lo < l.n; lo += 2 * w) {
            mid = lo + w < l.n ? lo + w : l.n;
            hi = mid + w < l.n ? mid + w : l.n;
            for (i = lo, p = lo, q = mid; i < hi; i++) {
                c = p < mid && q < hi ? P_skcmp(o, k[q], k[p]) : 0;
                if (q == hi || (p < mid && (rev ? c <= 0 : c >= 0))) {  /* (stable) */
                    k2[i] = k[p];
                    it2[i] = it[p++];
                } else {
                    k2[i] = k[q];
                    it2[i] = it[q++];
                }
            }
        }
        t = k;
        k = k2;
        k2 = t;
        t = it;
        it = it2;
        it2 = t;
    }
    r.p = (const char *)(const void *)it;
    r.n = l.n;
    return r;
}
""")

_helper("jgroupby", ("mpart", "jlist", "vitems", "valloc", "jattr", "jidx", "skcmp1",
                      "jeq", "lower"), r"""
/* Python's order of two keys of groupby a, b (Python's a < b, not of lists
 * [a], [b] as P_skcmp1's): none, undefined, a dict, a method Python's error
 * (the error flag; 0); two lists P_skcmp's (Python's list compare); else
 * P_skcmp1's (a list and another: the error flag). */
static int P_gkcmp(struct P_out *o, struct P_v a, struct P_v b)
{
    if (a.k <= 1 || b.k <= 1 || a.k >= 5 || b.k >= 5
            || (a.k == 3 && a.p[0] == '{') || (b.k == 3 && b.p[0] == '{')) {
        o->err = true;
        return 0;
    }
    return P_skarr(a) && P_skarr(b) ? P_skcmp(o, a, b) : P_skcmp1(o, a, b);
}

/* Jinja's groupby of v (case sensitive cs): Python's sorted of Python's
 * list of v (see P_jlist) by the key of each item (Jinja's getitem of the
 * np parts pt, see P_jattr, P_jidx; without cs a string's key its lower),
 * stable; keys Python cannot order (of two items or more, see P_gkcmp):
 * Python's error.  The runs of equal keys (P_jeq) its groups, each a list
 * (grouper, list): the attribute of its first item, its items.  In
 * scratch.  Serial (rule 9): a merge sort as P_jsort's, then one pass. */
static struct P_v P_jgroupby(struct P_out *o, struct P_v v, bool cs,
                             const struct P_mpart *pt, size_t np)
{
    struct P_v l = P_jlist(o, v), r = {0, 0, 4}, x, *k, *it, *k2, *it2, *t, *rows, *row, *items;
    const struct P_v *a;
    size_t i, j, w, lo, mid, hi, p, q, m, g, start;
    int c;
    if (l.k != 4 || l.n == 0)
        return l;
    a = P_vitems(l);
    k = P_valloc(o, l.n);
    it = P_valloc(o, l.n);
    k2 = P_valloc(o, l.n);
    it2 = P_valloc(o, l.n);
    if (k == NULL || it == NULL || k2 == NULL || it2 == NULL)  /* (scratch full) */
        return r;
    for (i = 0; i < l.n; i++) {
        x = a[i];
        for (j = 0; j < np; j++)
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
        k[i] = !cs && x.k == 2 ? P_lower(o, x) : x;
        it[i] = a[i];
    }
    for (w = 1; w < l.n; w *= 2) {
        for (lo = 0; lo < l.n; lo += 2 * w) {
            mid = lo + w < l.n ? lo + w : l.n;
            hi = mid + w < l.n ? mid + w : l.n;
            for (i = lo, p = lo, q = mid; i < hi; i++) {
                c = p < mid && q < hi ? P_gkcmp(o, k[q], k[p]) : 0;
                if (q == hi || (p < mid && c >= 0)) {  /* (stable) */
                    k2[i] = k[p];
                    it2[i] = it[p++];
                } else {
                    k2[i] = k[q];
                    it2[i] = it[q++];
                }
            }
        }
        t = k;
        k = k2;
        k2 = t;
        t = it;
        it = it2;
        it2 = t;
    }
    if (o->err)
        return r;
    for (m = 1, i = 1; i < l.n; i++)
        m += !P_jeq(o, k[i], k[i - 1]);
    rows = P_valloc(o, m);
    if (rows == NULL)
        return r;
    for (g = 0, start = 0, i = 1; i <= l.n; i++) {
        if (i < l.n && P_jeq(o, k[i], k[i - 1]))
            continue;
        row = P_valloc(o, 2);
        if (row == NULL)
            return r;
        items = it + start;  /* (its items: a run of the sorted ones) */
        x = items[0];
        for (j = 0; j < np; j++)
            x = pt[j].k == NULL ? P_jidx(o, x, pt[j].i)
                                : P_jattr(o, x, pt[j].k, pt[j].kn, true, pt[j].codes);
        row[0] = x;
        row[1].p = (const char *)(const void *)items;
        row[1].n = i - start;
        row[1].k = 4;
        rows[g].p = (const char *)(const void *)row;
        rows[g].n = 2;
        rows[g++].k = 4;
        start = i;
    }
    r.p = (const char *)(const void *)rows;
    r.n = m;
    return r;
}
""")

_helper("jrange", ("valloc", "jlong", "range"), r"""
/* Python's list of range(a, b, step) (step not 0; its ints, see P_jlong),
 * in scratch (each item a P_v and its digits); more than the sandbox's
 * MAX_RANGE items (see P_range): Jinja's error (the error flag) and none. */
static struct P_v P_jrange(struct P_out *o, long a, long b, long step)
{
    struct P_v l = {0, 0, 4}, *items;
    size_t n = P_range(o, a, b, step), i;
    if (n == 0)
        return l;
    items = P_valloc(o, n);
    if (items == NULL)  /* (scratch full) */
        return l;
    for (i = 0; i < n; i++)
        items[i] = P_jlong(o, (long)((unsigned long)a + i * (unsigned long)step));
    l.p = (const char *)(const void *)items;
    l.n = n;
    return l;
}
""")

# The filters map translates (see analyze.map_filter): of item s[i], the C
# (of a string filter: of Python's str of it), the helpers it uses.
MAP_FILTERS = {"upper": "P_upper(o, P_jsv(o, s[i]))", "lower": "P_lower(o, P_jsv(o, s[i]))",
               "capitalize": "P_capitalize(o, P_jsv(o, s[i]))",
               "title": "P_title(o, P_jsv(o, s[i]))",
               "trim": "P_trim(P_jsv(o, s[i]))",
               # (Jinja's length of the item itself, an int: see P_jlen)
               "length": "P_jlong(o, P_jlen(o, s[i]))",
               "count": "P_jlong(o, P_jlen(o, s[i]))"}
_MAP_USES = {"length": ("jlen", "jlong"), "count": ("jlen", "jlong")}
_MAP_OF = {"length": "Jinja's length (an int, see P_jlen)",
           "count": "Jinja's length (an int, see P_jlen)"}

for _name, _call in MAP_FILTERS.items():
    _helper(f"jmap_{_name}", ("jtrue", "jlist", "valloc",
                              *_MAP_USES.get(_name, ("jsv", _name))), r"""
/* Jinja's map('NAME') of v as a list, in scratch: OF
 * of each item of Python's list of v (see P_jlist); of v false (none, 0,
 * "", empty) an empty list, as Jinja's. */
static struct P_v P_jmap_NAME(struct P_out *o, struct P_v v)
{
    struct P_v l = {0, 0, 4}, *items;
    const struct P_v *s;
    size_t i;
    if (!P_jtrue(v))
        return l;
    l = P_jlist(o, v);
    s = (const struct P_v *)(const void *)l.p;
    if (l.n == 0)
        return l;
    items = P_valloc(o, l.n);
    if (items == NULL) {  /* (scratch full) */
        l.n = 0;
        return l;
    }
    for (i = 0; i < l.n; i++)
        items[i] = CALL;
    l.p = (const char *)(const void *)items;
    return l;
}
""".replace("OF", _MAP_OF.get(_name, "NAME of Python's str"))
            .replace("NAME", _name).replace("CALL", _call))


def helpers(p: str, used: set[str]) -> list[str]:
    """The JSON helpers named in *used* (closed: see :func:`closure`), each
    after those it calls."""
    order: list[str] = []
    seen: set[str] = set()
    for name in _C:  # (dependencies first: visit them before)
        stack = [(name, False)]
        while stack:
            n, done = stack.pop()
            if done:
                if n not in seen:
                    seen.add(n)
                    order.append(n)
                continue
            if n in seen or n not in _C:
                continue
            stack.append((n, True))
            stack.extend((d, False) for d in reversed(_C[n][1]) if d not in seen)
    msgs = "msgv" in used  # (a message as a value: see P_jeq)
    return [_C[n][0].replace("P_JEQ_MSGS 0", f"P_JEQ_MSGS {int(msgs)}").replace("P_", f"{p}_")
            for n in order if n in used]
