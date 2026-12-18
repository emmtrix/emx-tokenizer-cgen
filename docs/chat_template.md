# Chat templates

`generate(..., chat_template=...)` translates a Jinja chat template to the C
function `<prefix>_chat_render` (the [C API](../README.md#c-api)).  The
render follows jinja2 as transformers' `apply_chat_template` runs it: the
same text, and a failing render (`TOK_CHAT_ERROR`) where Jinja raises an
error.  What is not translated raises `UnsupportedError("chat template:
...")` at generation; a template reading the tools in a way not translated
is translated without them (rendering with tools then fails,
`TOK_CHAT_TOOLS_REFUSED`).

Scratch below means the rest of the caller's text buffer; where it is too
small the render returns `(size_t)-1`.

## Contents

- [Inputs](#inputs)
- [Statements](#statements)
- [Macros](#macros)
- [Namespaces](#namespaces)
- [Expressions](#expressions)
- [Filters](#filters)
- [String methods](#string-methods)
- [Tests](#tests)
- [Values of the tools](#values-of-the-tools)
- [Lists and dicts built at render time](#lists-and-dicts-built-at-render-time)
- [Not translated](#not-translated)
- [Golden example](#golden-example)

## Inputs

- **Messages:** the fields `role`, `content`, `reasoning_content`
  (`tok_chat_add`); other string fields by `tok_chat_set`; JSON fields
  (`tool_calls`) by `tok_chat_set_json`, read as the tools.
- **Tools:** the caller's JSON text per render (NULL: none), validated,
  then read in place (see [Values of the tools](#values-of-the-tools)).
- **`add_generation_prompt`**, the special tokens (`bos_token`, ...),
  `raise_exception`.
- **`strftime_now`** of a constant format (`%Y %y %m %d %e %j %b %B %a %A
  %%`) of the caller's date.
- **Other names** the template does not set (nor transformers passes, e.g.
  `custom_tools`, `date_string`): undefined.

## Statements

- **`for` over the messages**, also over `messages[k:]`, `messages[a:b]`
  and `messages[::-1]`.
- **`for` over `range(...)`:** ints, also values of the tools as Python's
  int; a constant step; more than 100000 items: the render fails.
- **`range(...)` where only its items are taken** (`in`, `not in`, an
  index, the operand of `list`, `join`, `sum`, `length`, `max`, `first`,
  `reverse`, `sort`, ...): Python's list of its ints, its arguments as of
  the `for` above, in scratch (each int a value and its digits: up to
  100000 of them, also for its `length`, `in`); elsewhere (output, `==`,
  `string`, `~`, `tojson`, set to a variable: Jinja's range object, its
  repr) not translated, but its tests (`is sequence`, ...) and where the
  range fails (no int, a step 0: the render fails).
- **`for ... else`:** the else block where no iteration reached the end of
  the body (Jinja's iteration indicator: a `break`, a `continue` skip it;
  no items, none passing the test), of any `for` translated; its sets local
  to it (Jinja's inner frame: a name read before its set there the outer
  value); a macro defined in it not translated, as in a `for` body.
- **`for ... if`:** a test of the item and of the outer scope; `loop`
  counts the items it passes (`length`, `last`, `revindex`: counted before
  the loop, the scratch of that count freed after it).
- **`for` over `x | selectattr(attr, test, args)` / `rejectattr`:** as
  `for ... if` of the test of the item's `attr` (Jinja's getitem per part
  of the path).  Of none or a false value of the tools (`0`, `false`,
  `""`, `[]`) no items; of a template's int or bool not translated.
  The test's arguments are evaluated once, before the first item (Jinja's
  filter call; also over no items, an argument's error fails the render);
  of `x` that may call (a method) with an argument other than a constant,
  a name (not the target's), a list or tuple of them: not translated.
- **`loop`:** `index`, `index0`, `first`, `last`, ...; of a `for` over the
  messages also `previtem` / `nextitem` (the message before / after,
  undefined at the first / last); of a `for ... if` `previtem` is the item
  it passed before, `nextitem` is not translated; of a `for` over a value of
  the tools (not `for ... if`, not of `items()` / `| items` / `dictsort`)
  the item before / after.
  `cycle(a, ...)`: its argument at `index0` modulo their count, all of
  them evaluated first (Jinja's call: an argument's error fails the render
  also where another is taken; an `a ~ b` joined first; a list, the
  messages, a split's pieces whose evaluation may fail not translated); of
  arguments of different kinds as `a if c else b`; of no arguments, of
  keywords, of `*` / `**` arguments not translated.
  `changed(a, ...)`: whether its arguments differ (`!=` of the list of
  them) from those of the loop's last call (none at the start of each run
  of the `for`; calls anywhere in its body share them), they then the
  last; where always evaluated in its statement (in a `for`'s test `loop`
  is undefined: the render fails); in a branch of `a if c else b`, the
  right of `and` / `or`, an `elif`'s test, a statement calling a macro,
  of a message as a value (also in a list or a dict), of keywords, of
  `*` / `**` arguments, of a recursive loop not translated.
- **`if` / `elif` / `else`:** a test narrows what the branches know of a
  variable or a message's field, also of `a if c else b` (a `get`: as of
  either branch where `c` holds), e.g. `is string` narrows the else to
  undefined; so do the left operand of `and` / `or` the right one and the
  test of `a if c else b` its branches (`x and x.a`: x truthy, not none).
- **`set`:** Jinja's scoping; an int set in a branch is undefined where
  unset.  A string variable set to a value of the tools (or a message's JSON
  field) is that value from there (read as a string before); so is one
  set to a bool or an int (its JSON text: `false`, digits; Python's
  `False` printed).  A `set`
  never read is removed where it cannot fail (e.g. `messages |
  selectattr(...) | list`).
- **`set x` ... `endset`:** the body's output, as a macro's without
  parameters called there (its sets end with it).  A body of `for`s or
  namespace attribute sets (also `set x = f(...)` of such a macro) runs in
  place, its output in the rest of the output buffer (too small: the render
  returns `(size_t)-1`), then in scratch.  `set x | f(...) | g`: x the
  filters of the body's output (of any kind: `length`, `list`, ...); a
  filter's argument reading a name the body sets or a macro it defines
  (Jinja's: read after the body, in its scope) not translated; one read
  only there (Jinja's compiler fails) refused as a syntax error.
- **`with a = x, ...` ... `endwith`:** the values evaluated in order in
  the scope around (`b = a`: the outer `a`), the body as a macro's of the
  targets as parameters called there (its sets end with it); a target not
  a name, twice or `loop`, a value `namespace(...)`, a value reading a namespace
  attribute the body sets, values of macro calls setting namespace
  attributes (but the first), a macro defined in the body, leaving its
  loop (`break`, `continue`) not translated.
- **`filter f(...) | g` ... `endfilter`:** the filters of the body's
  output (the body as a `set` block's, its sets its own), written.  The
  outermost filter one of a string's always a string (`upper`, `lower`,
  `trim`, `replace`, `center`, `indent`, `title`, `capitalize`, `string`,
  `escape` / `e` / `forceescape`, `safe`, `reverse`, `join`, `urlencode`;
  of another Jinja's render fails where it is not a string: not
  translated); an argument reading a name the body sets or a macro it
  defines (Jinja's: read after the body, in its scope), a macro defined in the body, leaving its
  loop (`break`, `continue`) not translated.

## Macros

- **Expanded at each call;** the output is a string: texts, outputs and
  `if`s left after folding, a `set` in the body.  Defaults and keyword
  arguments.
- **Called as an output of its own:** also `for`s and a `set` in a branch,
  in place.
- **Call blocks** (`{% call(x, y=1) f(a) %}...{% endcall %}`): the output
  of the call of `f`, its `caller(...)` (each call) the block's body as a
  macro of the block's parameters (defaults, keyword arguments) seeing the
  scope of the block (a `for`'s item, its sets its own).  Of a macro not
  reading `caller` (Jinja's: before a `set` of it) the render fails
  (Jinja's error); a `caller`, `kwargs` or `varargs` in the block's body
  or as a parameter, a macro reading `kwargs` or `varargs`, calling
  itself or maybe not defined, a `caller` read but called not translated.
- **Called in an expression** (of an output, a `set`, an `if`; an `elif`'s
  where reached): evaluated first and captured before it, as a `set`
  block, where it is the operand of a filter, a test, an attribute, a
  method, the left operand, the right operand after a left one constant
  in the template (not a variable set to one), the right operand after a
  left one reading a variable (an attribute of one, a `for`'s item) where
  the call sets no namespace attribute but of a namespace it makes itself
  (the read the same before and after it), the first item of a list, a
  macro call's first argument not a constant (evaluated before its body),
  or any argument the macro never reads (the call made, its effects kept,
  its text unread):
  `f(x) | trim`, `f(x) ~ '.'`, `'\n' ~ f(x)`, `ns.l + [f(x)]`, `g(f(x))`.
- **Arguments:** a value of the tools is read as one (its output Python's
  `str`); a message argument that may fail is evaluated at the call.
- **A `set` in the body** of a list, a dict, a value of the tools: the
  value, built once per call (`{% set x = ['a', 'b'] %}{{ x }}`: Jinja's
  `['a', 'b']`; the body translated as statements: an output of the call
  alone, a `set` of it, the call evaluated first in an expression (see
  above)).  Of a call not evaluated first (`f(a) ~ f(b)`, `x if c else
  f(a)`) a list or a dict built in the body not translated (a value of
  the tools read in it is).
- **Template variables:** read (an attribute of a namespace set) as
  Jinja's: the top level's binding at the call (not a `for`'s around it;
  an `if`'s at the top level is one), a `set` in the macro starting from
  it.  `caller`, `kwargs`, `varargs` read in a macro before any `set` of
  them are its own (Jinja's special parameters), never a template
  variable of the name: not translated but `caller()` of a call block.
- **A template Jinja cannot compile** (its code generator's error, e.g.
  a parameter `caller` without a default the body reads, or Python's,
  e.g. 21 nested loops): refused as a syntax error (every render fails).
- **A name both a macro and a template variable** (at the top level):
  Jinja's one name, bound in the order written: called where the macro is
  bound (also in a macro called there), read where the variable is
  (`{{ g(1) }}{% set g = 'v' %}{{ g }}`; a `set` in a `for`: its own).
- **Defined in an `if`:** called in its branch; called where the
  definition maybe did not run (in an output): the render fails where it
  did not.
- **Calling itself** (directly or through others): a C function; its
  arguments are values as of the tools, its defaults constants, its output
  written in place or as a string in scratch (rendered twice: a call
  counting 8 calls).  At most 64 calls deep (the generated C has no other
  recursion); deeper, the render fails.

## Namespaces

- **Attributes:** flags, ints (`+` / `-`; checked at run time where the
  analysis cannot bound them to 32 bits), strings.  Attributes may also be
  set after `namespace()` at the top level, or in an `if` there (a string,
  an int, a value of the tools: undefined where not set).  An attribute set to
  a list, a dict or a value of the tools anywhere (also in a macro's body)
  is a value at each of its sets (`a ~ b` of strings: the string, joined).
- **Scopes:** a `namespace()` in a `for` or `if` is a new one each time;
  one name in more than one scope (a macro's at each call, a for body's,
  the template's) is one each; a symbol set again at the top level
  (outside any `for` or `if`) is a new one from there on (an attribute of
  the old one only undefined).
- **Growing strings** (set to `a + b`, also in `namespace()`; in a macro
  also of itself: a new string in scratch; of itself + strings past it
  where it was allocated last: linear):
  - in the `for` over the messages: kept as references in the caller's
    messages;
  - in a `for` over a value of the tools (at the top level): its parts per
    item in scratch;
  - set again to a string (at the top level, also in an `if`; also to
    another growing string; in the `for` over the messages at the top
    level, also in an `if`, to a string not growing): its value from there
    on;
  - a part of `a + b` (set, written), or set to a variable or another
    attribute: its value as of there, copied to scratch;
  - in its own append past the first part (`ns.s + x + ns.s`): its value
    before the set, as in Jinja;
  - its truth value, compared, tested, also of `a + b` with it and of `a
    if c else b` with it (a branch maybe not a string: its use per
    branch); `in` of it (either side).
  - the operand of a filter (`upper`, `length`, `trim`, `tojson`, ...),
    a str method, an index, a slice or a `for`: its value as of there,
    copied to scratch (each use its copy: read in the `for` that grows it,
    scratch quadratic in its length).
  - a for's item, a macro's parameter (a value not a string: of the
    tools, a number, a list) set to `a + b` of strings: joined in scratch,
    a value; where not set the value it starts with.

## Expressions

- **Tuple literals** (`(a, b)`, `()`): where only their items are taken (a
  `for`'s iterable, the right of `in` / `not in`, the operand of `list`,
  `join`, `first`, `last`, `length` / `count`, `min`, `max`, `sum`,
  `sort`, `unique`, `batch`, `slice`, `map`, `select`, `reject`,
  `selectattr`, `rejectattr`, `tojson`, `reverse`; indexed): as a list of their items
  (Python's, in order), translated where such a list is; elsewhere
  (output, `==`, `string`, `~`, a slice: a tuple's repr, Python's `==` not
  a list's) and a tuple inside a tuple (`((a, 1), (b, 2))`) not
  translated; but the items of a `for` unpacking them (`for a, b in [(x,
  1), (y, 2)]`): as lists.  A variable `set` to a tuple literal (`{% set
  roles = ('user', 'assistant') %}`) as well: read where only its items
  are taken (as above, also the test `in`: `x is in(t)`, a selection's) a
  list of them; the variable read elsewhere (output, `==`, set to another
  name, `with`, a macro's argument, `is defined`, other tests) anywhere in
  the template (also where that `set` is in an `if` branch never taken)
  not translated.
- **Comparisons:** `==`, `!=`, `<`, `<=`, `>`, `>=`.
  - `in` / `not in` of a list or tuple of constants: `==` of each.
  - `in` / `not in` the messages (also a slice) of a number, a string, a
    bool (built at render time or a constant, a float constant too; not of
    the tools, not maybe undefined): never (a message is a dict, equal to
    none of them; the left operand evaluated); a float constant in a
    message (its keys) or a split's pieces: never.
  - A bool against an int (built at render time, a constant): as Python's,
    the bool an int 0 / 1 (`(messages | length > 1) == 1`, `loop.first <
    2`); `==` / `!=` against a value of the tools: Python's `==` of numbers
    (`True == 1`, `1.0`); against a string, none, undefined, a message or
    the messages: never equal (both operands evaluated).
  - An int (built at render time, a constant) `==` / `!=` a string, `a ~
    b`, a split's piece, none, undefined, a message or the messages: never
    equal (Python's), both operands evaluated; so also `x in ['a', 1,
    none]` of a string `x` (an item `==` each). A number maybe undefined
    (`set` in a branch) against these but a message: equal only undefined
    to undefined (Jinja's); against a message (maybe beyond the end:
    undefined) not translated.
  - `==` / `!=` of two messages: the same one is equal, two differing in a
    string field the template reads (or in one set or not) are not equal;
    else the render fails (a field the C API drops, a JSON field's value).
  - `==` / `!=` of two lists or dicts (built at render time, of the
    tools, mixed): Python's, deep: two lists of as many items, each equal
    to the other's at its index (`[1, 2] == tools[0].l`, nested), two dicts
    of the same keys (in any order), each key's value equal to the other's
    (`{'a': 1} == tools[0].d`); the items by Python's `==` (`1 == 1.0`,
    `True == 1`, strings decoded: `"\u00e9" == 'é'`, undefined equal to
    undefined); a list never equal to a dict, one against a string, an int,
    a float (of the tools; a float constant: one of the tools against it),
    a bool, none or undefined not equal. The first unequal item decides;
    compared more than 80 non-empty lists or dicts deep (with those of the
    tools, at most 64), the render fails. A message as a value (in a list
    or a dict) is a dict of the fields the template reads (the C API drops
    the others): against another dict, not itself, the render fails. A
    value of the tools `==` / `!=`, `in` / `not in` a message, the messages
    (also from an index on; and they in it): Python's (a scalar never equal
    to a message, a list of another length never equal to the messages: no
    scratch; a key of a message a field it sets of those the C API carries;
    `in` the messages each message's dict in turn; else the message's
    dict, the messages' list in scratch, given back after the comparison);
    `in` undefined: false. As
    `in` of a list of them: true at an equal item, also after one it cannot
    compare (two methods, nested too deep); no equal item and one it cannot
    compare: the render fails.
  - A string built of parts (`a + b`, `a ~ b`) `==` / `!=`, `in` / `not
    in` a list, a dict, a value of the tools (also a split's pieces as a
    list): Python's (a substring of a string, an equal item of a list, a
    key of a dict; a list, a dict never equal to it); against a string,
    none, undefined by its parts, else joined in scratch (given back after
    the comparison).
  - `<`, `<=`, `>`, `>=` of strings (built at render time, constants, a
    message's fields) and values of the tools, mixed: Python's; two strings
    by code point (`messages[0].role < 'b'`, `"\ud83d\ude00" > "\uffff"`),
    two numbers or bools by value, two lists by their first unequal items
    (by `==`, as above), else by their lengths (`[1] < [1, 2]`, nested);
    else Python's error, the render fails (a string and a number, none,
    undefined, a dict, a list and a string). The scratch a comparison
    takes (the items of arrays) is freed after it. A split's pieces
    (`s.split(',') < l`): not translated.
- **`and` / `or` / `not`, `a if c else b`:** of operands of one kind, of
  strings and values: the operand, a value; of other kinds (strings, ints
  also maybe undefined, bools) the operand as a value; of ints and ints
  maybe undefined such an int; of others (the messages, a message) only
  its truth value, also set to a variable (also set to a bool before or
  after: before the set read as a bool).  A branch of `a if c else b` that
  always fails (Jinja's error: `-'a'`, `1 // 0`, ...): the other branch
  (a string, an int, a bool, a value), the render failing where the failing
  one is taken (the other a message or the messages: not translated); so
  too the right operand of `and` / `or` that always fails (`c and 'a' < 1`):
  the left, the render failing where Jinja evaluates the right one; a list
  or dict literal of an item that always fails (`[1, none + 1]`; so too
  `dict(base, k=...)`, `namespace(k=...)`): Jinja's error where it is
  evaluated.
- **A message or none** (a variable set to both, `m if c else none`): its
  truth value, `is none` / `defined` / `mapping`, its attributes (of none
  undefined); narrowed to a message (`x and x.a`) a message.
- **`+`:**
  - of strings: a concatenation (also of an int with a count or a checked
    operation in it: its decimal once, in scratch);
  - of ints: a sum; `+` / `-` of a value of the tools (also maybe none or
    undefined: a `get`, a conditional) and an int: Python's int of an int
    or a bool; of a decimal or an int beyond 32 bits the render fails;
  - of values of the tools (also maybe ints, bools, none: of a
    conditional, a `get`): Python's `+` by their kinds, of numbers as for
    ints;
  - of an operand of any other kind (maybe a list, maybe a string):
    Python's `+` by the kinds at the render (written: Python's str of the
    result);
  - of lists: see [below](#lists-and-dicts-built-at-render-time), also
    written (`{{ [a] + [b] }}`: Python's str of the list).
- **`*` of ints:** also of a value of the tools as for `+`; beyond 32 bits
  or of a value of the tools a string or list repetition: the render
  fails; of a value maybe a string, maybe a number not translated.
- **`*` of a string and an int** (either order; a bool as 1 / 0): Python's
  repetition (`n <= 0`: `""`), in scratch; a string none, an int
  undefined (Jinja's error): the render fails; a variable surely undefined
  not translated.
- **`*` of a list and an int** (either order: a list literal, one built at
  render time, the messages from a start on as their dicts; a bool as
  1 / 0; the int also a value of the tools, not an int: the render
  fails): Python's repetition of its items (`n <= 0`: none), in scratch;
  of a split's pieces, a slice of the messages with an end, `messages |
  list`, a selection of them, a value maybe a list (not surely one) not
  translated.
- **`%`, `//`, unary `-`** of ints (`//`: Python's, toward minus
  infinity; `%`, `//` by 0: the render fails); `%`, `//` also of a value of
  the tools as for `*` (a string's `%` format, a float: the render fails;
  but compared, `x % n == r`, `r == x % n`, `!=`, of a constant int, bool
  r and n an int, a bool: of a string its format a string, never equal,
  see the tests `even` ...; of another n the render fails),
  unary `-` too (of a string, none, a list, a dict, a float, an int beyond
  32 bits: the render fails); unary `-` of a value surely not a number (a
  string, none, undefined, a list, the messages, a message, a selection of
  them, a range): Jinja's error
  where it is reached; so too `+ - * % // **` and an order (`<` ...) of
  values whose kinds surely make Python's TypeError (none, undefined, a
  string and an int or a float, a list and a string, the messages and an
  int, a message; a string's `%` is its format);
  a bool in int arithmetic (`+`, `-`, `*`, `%`, `//`, `**`, unary `-`) is
  Python's 1 / 0.
- **`**` of ints** of an exponent surely not negative: Python's int (known
  ones folded, up to 14000 bits; of values known only at the render
  beyond 32 bits: the render fails); a base also a value of the tools as
  for `*`; as Jinja compiles it, a constant negative base of an exponent
  not constant is Python's `-2 ** x`, i.e. `-(2 ** x)`; an exponent maybe
  negative (Python's float) not translated (of the tools: rendering with
  tools fails, `TOK_CHAT_TOOLS_REFUSED`).
- **Tests `even`, `odd`, `divisibleby(n)`:** as Jinja's, `x % 2 == 0`,
  `x % 2 == 1`, `x % n == 0` (Python's `%`, as above: a negative value
  odd; `divisibleby(0)`: the render fails; of a value of the tools a
  string: Python's `%` format of it (exactly one conversion, a string:
  false; another format the render fails; see `selectattr`), a float, an
  int beyond 32 bits not translated: the render fails).
- **Tests `lower`, `upper`:** as Jinja's, Python's `str(x).islower()` /
  `isupper()` (as `(x | string).islower()`; of the messages not translated).
  **`sameas(none)`** (`true`, `false`): Python's identity, as `is none`
  (`is true`, `is false`); `sameas` of another value, its keyword form
  (`sameas(other=none)`) not translated.
- **Floats:** the template's float constants where known at the translation
  (a variable of one, a macro's, an undefined variable's default): folded
  as Python's float (its `str`, written; `+ - * / // %`, unary `-`, `/` of
  ints; `<` ... and `==` with ints; its truth; `abs`, `float`, `int`,
  `round`, `string`, `~`; `is float` / `number`); `==` / `!=` of one and a
  value of the tools: Python's `==` of numbers (`2.0 == 2`, `True == 1.0`;
  an int of the tools beyond 2^53 by the float's exact value), never equal
  to a string, none, a list or a dict; of one and an int, a bool built at
  render time by value (`(messages | length) == 2.0`, `True == 1.0`), and a
  string, a message, the messages, none, undefined: never equal (the
  operand still evaluated); against a list or dict built at render time not
  translated; `<`, `<=`, `>`, `>=` of one and a value of the tools, an int,
  a bool built at render time: Python's, by value (`t.e < 0.001`,
  `(messages | length) > 0.5`; of the tools not a number, undefined:
  Python's error, the render fails; of only undefined Jinja's error where
  it is reached); one as
  an item of a list or a dict built at render time: a value as one of the
  tools (its repr, `tojson`, `==`, order, `sort`, `in`, tests: `[1.5, 2.0]
  == tools[0].l`; in `+`, `-`, `*` as a decimal of the tools: the render
  fails); so also `in` / `not in` of a list of constants with one (`x in
  [2.5, 'a']`, x a value of the tools or one of these; x a value of the
  tools also in a list built at render time) and one `in` a value of the
  tools or a list built at render time (an item equal by value; of an
  object: its keys, never; of a string: Python's error).
- **`~` and `| string`:** Python's `str`: of an int a constant only; of a
  value of the tools or of operands of different kinds a number as Python
  prints it, `True`, `False`, `None`; of an array, an object, a list or
  dict built at render time Python's `repr` (also written, joined;
  printable as `str.isprintable` of the generating Python says).
- **`'...' % x` of a constant format of `%s` and `%%`:** Python's, each
  argument its `str` (as `~`), of a tuple of them or of one (one `%s`); of
  a wrong count Python's TypeError (its arguments evaluated first); an
  argument a message, a format without `%s` of one not a tuple: not
  translated.
- **`'...' | format(a, ...)`** (Jinja's `'...' % (a, ...)`): as `%` of a
  tuple of its arguments above (of one a dict, a list: a tuple of it); of
  arguments and keywords both Jinja's error (FilterArgumentError, all
  evaluated first); of keywords only (`%` of a mapping), of a format not a
  constant not translated.
- **`'...'.format(a, ..., k=v)` of a constant format of fields `{}`,
  `{0}`, `{name}`:** Python's, each field its argument's `str` (as `~`;
  the arguments evaluated first, once, in order); of a field without its
  argument, a bad format Python's error (a field of digits not ASCII:
  Python's, an index of decimal digits, else a keyword's name); of a spec,
  a conversion, an attribute or item of a field, a keyword not ASCII or
  repeated: not translated.
- **Indexing:**
  - `messages[k]`: k an int (< 0 from the end), a bool as 0 / 1, undefined
    (an undefined message); k a value of the tools or a list's item as
    Jinja's getitem (an int, also negative; a bool as 0 / 1; out of range,
    a decimal, none, undefined, a list, a dict: undefined; a string as
    Jinja's getattr: a name the list lacks undefined, a method's name or
    one starting with `_`: the render fails; the message's fields as
    of an int's, `messages[ns.k[0]].content`);
  - `messages[a:b]`, `messages[k:]`, `messages[:k]` (a bound an int, a
    bool, none; undefined: the render fails; < 0 from the end, as
    Python's), also of a slice of them, and a conditional of two of them
    (`messages[1:] if c else messages`; of an end only both of one
    expression), its `| list`; a variable of one set again in an if or a
    for (`messages = messages[:-1]`);
  - a string's `[k]` (its code point; out of range undefined; k as for
    `messages[k]`) and slice `[a:b]` (code points; int bounds; the slice
    also of an `a + b` of strings), also with a step `[a:b:c]` (an int,
    negative backwards, also iterated by a `for`; a step 0 fails the
    render); an attribute a string lacks is undefined;
  - a list or tuple of constants (`[c, ...][i]`): i evaluated once (but a
    string of parts), Python's index of an int or a bool, else undefined;
    of ints, an index the analysis bounds to the list.

## Filters

- **`length`, `count`** (Jinja's same filter: `count` translated as
  `length`, a refusal names it `length`): of the messages; of a
  string its code points (of `a ~ b` the whole string, in scratch); of
  lists, dicts and values of the tools.
- **`default` / `d`:** `x if x is defined else d`; with a constant
  `boolean` true `x if x else d`; d evaluated as Jinja does.
- **`safe`:** a Markup of the string: written, `~`, compared, joined as it.
- **`escape` / `e` / `forceescape`:** markupsafe's: a Markup (as `safe`'s)
  of the string of it (as `| string`; of a value of the tools Python's
  `str`) with `&`, `<`, `>`, `"`, `'` as `&amp;`, `&lt;`, `&gt;`, `&#34;`,
  `&#39;`; escape of `safe`'s, `escape`'s, `forceescape`'s Markup that
  Markup; of a value maybe a Markup (else not) not translated.  A list,
  a dict maybe holding a Markup (of `safe`, `escape`) written, its string
  taken (its repr `Markup('...')`): not translated.
- **`trim`:** of `a + b` part by part; of another value Python's `str` of
  it (as `| string`).
- **`upper`:** Python's `str.upper` of the string of it (as `| string`):
  the full case mapping of Unicode 15.1, e.g. `ß` to `SS`, in scratch.
- **`lower`:** Python's `str.lower` as there: e.g. `İ` to `i̇`, a capital
  sigma final (a cased letter before it, none after it, case-ignorable ones
  skipped) `ς`.
- **`capitalize`:** Python's `str.capitalize` as there: the first code
  point's title case (e.g. `ǆ` to `ǅ`, `ß` to `Ss`), the rest as `lower`.
- **`title`:** Jinja's: per word (split at whitespace, `-`, `(`, `{`, `[`,
  `<`) its first code point's `upper`, the rest's `lower` of it alone.
- **`indent(width, first, blank)`** (arguments scalar constants, not a
  Markup (Jinja escapes the lines then): the width an int up to 4000 (a
  bool too) or a string of up to 4000 bytes): Jinja's of a string: the lines of
  Python's `splitlines` of it and `"\n"` joined by `"\n"` (`\r\n`, `\r`,
  `\v`, U+2028 ... each one `"\n"`), a line after the first (blank: an
  empty one too; first: the first too) after the indention; of none,
  undefined Jinja's error; of another value (a value of the tools too) not
  translated.
- **`center(width)`:** Jinja's: of the value as a string (as `string`:
  none `None`, undefined empty) Python's `center(width)`, `width` 80 if
  not given (see the method); of the messages, a message (`string` of
  them) and other arguments not translated.
- **`urlencode`:** Jinja's: of a string, an int, a bool, none (a float
  a constant) its string (as `string`) quoted as urllib's `quote` (of its
  UTF-8 bytes, but ASCII letters and digits, `_ . - ~` and `/`, `%XX`; of
  a string not UTF-8 each byte); of undefined `""`; of a list, a dict,
  the messages, a message, a value of the tools (a query string of its
  items), a float built at render time and arguments not translated.
- **`wordcount`:** Jinja's: of the value as a string (as `string`) the
  count of Python's `\w+` runs (`\w`: a code point of `str.isalnum`, Unicode 15.1
  as `isalnum()`, or `_`; a byte not of a code point not one, see a
  string not UTF-8);
  of a constant folded; of the messages, a message, a partition, a float
  built at render time and arguments not translated.
- **`truncate(length, killwords, end, leeway)`** (arguments constants,
  `length` and `leeway` ints or bools, `end` a string; `leeway` Jinja's
  policy 5 if none): Jinja's of the value itself (no string of it, the
  value evaluated once): the value if its `length` is at most `length +
  leeway` (a list, a dict short enough too), else its first `length -
  len(end)` code points (`killwords` false: up to its last space,
  `rsplit(" ", 1)[0]`) and `end`; of undefined undefined, of none, a
  number, a bool Jinja's error; of a safe string (Markup) not translated;
  arguments failing Jinja's asserts (`length < len(end)`, `leeway < 0`)
  not translated.
- **`abs`:** Python's (of a constant folded): of an int built at render
  time an int, of a bool 0 / 1; of a number of the tools (also maybe an int
  or a bool built at render time) its decimal without its sign (a float
  stays a float: `-2.5` 2.5, `-0.0` 0.0); of a string, none, a list, a
  dict, undefined Python's error, the render fails.
- **`int`** (no arguments, or a default `int(d)` / `int(default=d)` of a
  constant int d of 32 bits): of a string (also `a ~ b`) or none Python's
  int of it, else of its float, else 0 (d); of a value of the tools (also in a
  list built at render time, also maybe an int or a bool built at render
  time): of a number its int (a float truncated toward 0, exactly:
  `2.5` 2, `-2.5` -2, `1e-7` 0), of a bool 1 / 0, of a string or none as
  of a string, of a list or a dict 0 (d); of undefined Jinja's error; beyond
  32 bits (Python's ints are unbounded) the render fails.
- **`float`** (no arguments, or a default `float(d)` / `float(default=d)` of
  a constant int d of 32 bits or a finite float d): of a constant folded; of
  a value of the tools (also maybe another value built at render time): of
  a float itself, of an int below 10^16 of at most 15 significant digits
  its float (its decimal and `.0`, exactly; `-0` 0.0), of a bool 1.0 / 0.0,
  of none, a list or a dict the default (0.0, or d itself, not as a float:
  `float(7)` 7); of undefined Jinja's error; of a string (also with a
  default) or a larger int not translated, the render fails; of a generator
  (`map`, `select`) not translated.
- **`round(precision, method)`:** of a constant folded (Jinja's: also
  `ceil` / `floor`); its arguments known, the method `common`, the
  precision at least 0: of an int itself, of a bool 1 / 0; of a float of
  the tools (also maybe another value built at render time) Python's: its
  decimal (the repr's digits) rounded to the precision, a tie to the even
  digit (`2.5` 2.0, `0.125` 0.12, `-0.4` -0.0), exactly where the double is
  the tie, else by the double's side of it (`2.675` 2.67: the double below
  it; of more than 27 digits after the point not translated, the render
  fails); of none, a string, a list, a dict, undefined Python's error, the
  render fails; else not translated.
- **`sum(attribute, start)`** (attribute a constant, see `sort`; start
  left out 0; of `| items` as a value, its pairs, not translated): of a
  list literal of known items, a known start folded
  (Jinja's); start an int: of a list literal, a list built at the render
  (`ns.l + [x]`, a generator: its list; of messages as values with an
  attribute not translated; its floats, also constants of the template,
  as below), a value of the tools, a
  string, undefined: Jinja's, Python's sum of Python's list of it (of each
  item's attribute) from start, left to right: of ints, bools an int; of an
  empty list, of undefined start itself; of items Python does not add (a
  string, none, a list, a dict's keys, undefined) its error, the render
  fails; of floats (not known), of a sum beyond ±(2^31 − 1) not
  translated, the render fails; of a call `sum` does not take (more
  arguments, others, one twice) Python's error, the render fails; of a
  start of another kind, other operands not translated.
- **`min(case_sensitive, attribute)` / `max`** (constants, positional
  or keywords; attribute see `sort`) of a list literal of ints: Python's; of
  an empty list undefined; of known items folded (Jinja's: strings by their
  lower case); of a value of the tools, of a list built at render time
  (of `map`, `selectattr`, `unique` of such a value: its items, see a
  generator; of no tools undefined; of `| items` not translated), of a
  dict view (`keys()`, `values()`: its list), of a
  string, of a list literal of such values,
  strings, numbers, bools, none: Jinja's, Python's min (max) of Python's
  list of it (of a string its characters, of a dict its keys)
  by the key of each item (its attribute, Jinja's getitem; of a string
  its lower case, Python's `str.lower`, unless case_sensitive; else
  itself: numbers by value, lists by their items, see the comparisons),
  the first of equal keys, the item itself; of an empty list
  or undefined undefined; of a list literal of one undefined undefined, of
  more with undefined its error; of none, a number, a bool, of keys Python
  does not order (a string and a number, none, dicts, undefined) its error,
  of a call `min` does not take Python's error, the render fails; of a
  message, a list of messages, of the tools themselves, of other arguments
  not translated.
- **`replace(old, new, count)`:** Python's `str.replace` of the strings of
  them (as `| string`); `count` an int (a bool as one; none or left out:
  all; of mixed kinds beyond ±(2^31 − 1) the render fails); in scratch, a
  comparison of `old` at each place (its length times the string's).
- **`map(attribute='a.b', default=d) | list`:** per item Jinja's getitem
  of each part (ASCII digits an int index); missing: undefined, with a
  constant default the default; of undefined the render fails; of a false
  value no items; an item's part a dict's method (`items`, `get`): the
  render fails; in scratch.  Of the messages (also from a start on,
  `messages[1:]`) and of a list holding messages as values: per message
  its field (Jinja's getitem of its dict, the fields set, as for
  `selectattr` of a value); of a selection of the messages
  (`selectattr` / `rejectattr` of them, its `| list`) per message passing
  the test; a selection otherwise held (a variable, a conditional) or of
  a slice of the messages with an end not translated.
- **`map('upper')` / `'lower'` / `'capitalize'` / `'title'` / `'trim'` as
  a `| list`:** the filter of Python's `str` of each item of Python's
  iteration of it (a list's, an array's items, an object's keys, a
  string's characters); of a false value (none, undefined, `0`, `""`) no
  items; an item a method: the render fails; in scratch; of the messages,
  a selection of them (a message as a value) not translated.
- **`map('length')` / `map('count')` as a `| list`:** as above, Jinja's
  length of each item itself (an int: a string's code points, an array's,
  an object's items); of an item without one (a number, none, a bool)
  Python's error, the render fails; of a Markup item its length; in
  scratch; of the messages, a selection not translated (as above); of
  pairs (`items()`, `| items`, `dictsort` of a value of the tools: Python's
  tuples, see Not translated) the render fails.
- **`unique` as a `| list`:** Jinja's `do_unique` without `attribute`: an
  item is kept where no item before it had the same key (as Python's
  `set`: `1`, `1.0`, `True` one key); without `case_sensitive` (a
  constant) a string's key is its `str.lower`; an item a list or dict: the
  render fails; another argument (more than two, an unknown keyword, one
  given twice): Python's error of the call, the render fails (also of its
  truth, its tests: see a generator).
- **`batch(n, fill_with)`:** Jinja's `do_batch` (`n` a constant int from
  1 to 65536): lists of `n` items in turn (of a string its characters, of a dict
  its keys), the last one of the rest, filled up to `n` with `fill_with`
  where given (the constant `none`: not given); of the operand none, a
  number the render fails; in scratch; a generator (see below).
- **`slice(n, fill_with)`:** Jinja's `do_slice` (`n`, `fill_with` as for
  `batch`): `n` lists of the items in turn, the first `len % n` of them
  one item longer, each other one with `fill_with` appended where given
  (Jinja's: also each one of an even split); of the operand none, a number
  the render fails; in scratch (`n` lists, also of a short operand: a
  large `n` the render -1); a generator (see below).
- **`groupby(attribute, case_sensitive=c)`** (constants; `attribute` as
  for `sort`) as a `for`'s iterable: `for g in x | groupby('a')` (`g`
  read only as `g.grouper`, `g.list`, `g[0]`, `g[1]`) or `for k, l in x |
  groupby('a')`: Jinja's `do_groupby`, Python's `sorted` of the items by
  the attribute (without `c` a string's `str.lower`, stable), the runs of
  equal keys its groups, a group's grouper its first item's attribute; of
  two items or more keys Python cannot order (none, undefined, a dict, a
  string and a number, a list and another; two lists: Python's list
  compare, of two unequal lists or dicts in them not translated) and of
  the operand none, a number the render fails; in scratch.
- **`xmlattr(autospace)`** (`autospace` absent or a constant) of a dict,
  a dict of the tools: Jinja's `do_xmlattr`, per item but of the value
  none or undefined `key="value"` of the key and Python's `str` of the
  value escaped as markupsafe's `escape`, joined by a space, a space before
  where `autospace` and not empty; of a key of ASCII whitespace, `/`, `>`,
  `=` and of another operand (a list, a string, none, undefined, a bool,
  an int, a value of the tools) the render fails; in scratch.
- **A generator** (`map`, `selectattr` / `rejectattr`, `select` /
  `reject`, `unique`, `batch`, `slice` of a value, also of another
  generator) as the operand of `map`, `selectattr` / `rejectattr`,
  `select` / `reject`, `unique`, `batch`, `slice`, `sort`, `list`, `join`, `min` / `max`, of a
  `for`: as its list (Jinja iterates it once: its items); of `in` (Jinja's
  stops at the first equal item: a later item's error not raised), of a
  `for` with `break` (Jinja's stops there; also a break of a nested for),
  of `first`: Jinja's `next(iter(...))`, evaluated only up to its first
  item (a later item's error not raised; of a generator of a generator not
  translated); of `length` / `count`, `last` (any generator: also `select`
  / `reject`, of the messages; Python's `len`, `reversed` of a generator)
  the render fails where reached; its truth (`if`, `not`, a conditional's
  test): true, also of no items, not iterated (its operand, its arguments
  evaluated: their error the render's); its tests as well (`is defined`,
  `is iterable` true; `is undefined`, `none`, `string`, `number`, `integer`, `float`,
  `boolean`, `mapping`, `sequence`, `callable`, `true`, `false` false); of
  others (`| items` as a value) and as a `set` variable's value (Jinja's:
  iterated once, by its first use) not translated.
- **`sort(reverse, case_sensitive, attribute)`** (constants, positional or
  as keywords): Jinja's `do_sort`, a stable sort over Python's iteration
  of it; `attribute` a path as for `map`; keys compared as Python does
  (strings by code points, numbers and bools by value, lists by their
  first elements not `==`, else the shorter first); keys Python cannot
  compare (a string and a number, none and another): the render fails;
  lists whose first unequal elements are lists or dicts: the render fails
  (not translated).
- **`reverse`** as the iterable of a `for` (`for m in messages | reverse`):
  of the messages (also a slice of them), a list, a split's pieces its
  items last to first,
  as `[::-1]` (Jinja's reversed iterator; loop variables, a test, a break
  as of any for); of undefined no items; of none the render fails
  (Python's `list(None)`); of a string, a value of the tools (maybe
  undefined, none) Python's list of it last to first (a string's
  characters, an array's elements, an object's keys; of undefined no
  items; of none, a number, a bool the render fails), in scratch.
- **`reverse`** elsewhere (`{{ m.content | reverse }}`): of a string its
  code points last to first (`value[::-1]`, also of `a + b`, then a string
  as any); of none the render fails (Python's error); of a value maybe
  undefined, undefined at the render (Jinja's reversed iterator, as a
  string its address; also `| reverse | reverse`) the render fails;
  printed or an operand of `~` (Jinja's str of it), of a value of the
  tools (also a JSON field, an item of a list literal) a string's code
  points last to first, else (a list, an object: Jinja's iterator, its
  address; a number, none, undefined: Python's error) the render fails;
  of undefined alone and of anything else (the messages, a list, a value
  of the tools where the iterator is used: a test, `in`, a filter of it,
  set) not translated, but see below.  Invalid
  UTF-8: its bytes kept, a code point a lead byte with the continuation
  bytes after it (continuation bytes first: one of their own; `length`
  counts lead bytes).
- **`reverse`** as the operand of a filter that iterates it (`list`,
  `join`, `first`, `map`, `select` / `reject`, `selectattr` /
  `rejectattr`, `sort`, `unique`, `batch`, `slice`, `min` / `max`, `sum`:
  `l | reverse | join(',')`): as of `[::-1]` (Jinja iterates its reversed
  iterator), of a list, a split's pieces, of a string as above; of a
  value of the tools (maybe undefined, none) as for a `for` above; of the messages as their
  slice with a step (not translated); of `length`, `last`, `tojson`, an
  item, `==` (where an iterator differs from a list) not translated.
- **`first` / `last`:** of the messages (also a slice of them) the first /
  the last message, of a split's pieces the first / the last piece, of a
  string its first / last code point (also of `a ~ b`); of an empty one,
  of undefined undefined; of none the render fails (Python's `iter`,
  `reversed`).  Of a value of the tools, a list, a dict: its first / last
  item (of an object, a dict its first / last key, of a string its code
  point; of an empty one, of undefined undefined; of a number, a bool,
  none, a method the render fails); of a message as a value (a dict:
  its fields' order not kept), also of a list, a dict holding one, `first`
  of a selection: not translated (`last` of one: see A generator).
- **`dictsort`, `items`, `tojson`, `join`, `list`:** see the tools and the
  lists below.
- **`selectattr` / `rejectattr`** of the messages (of a string field: a
  test of `equalto`, `ne`, `defined`, `undefined`, `none`, `string`, `in`
  of a list or tuple of constants (strings, ints, bools, none; Python's
  `in`: `==` of each; other arguments: see below), a type test (`number`,
  `integer`, `float`, `boolean`, `true`, `false`, `mapping`, `iterable`,
  `sequence`: Jinja's, of undefined `iterable`, `sequence` true) or its
  truth) as
  a list (`| list`; of the generator itself `length` the render
  fails, see A generator): indexed, its `length` and truth; its `first`
  (also of the generator), its `last` (of the generator Python's error):
  its message, of an empty one undefined; as the
  iterable of a `for` see [Statements](#statements).
  Of a list built at the render (of messages as values too), of a value
  of the tools as a `| list`: the items of Python's iteration of it
  whose attribute (a path as for `map`; Jinja's getitem of each part, of
  undefined the render fails) passes the test (`equalto` as Python's
  `==`: `1 == True`); of a false value no items; in scratch. Of a
  string (none, undefined) and a test false of undefined (its characters
  lack the attribute): no items, also as its `| list` put (`[]`).
  Of `equalto` / `eq` / `==`, `ne` / `!=`, `in` of another argument (one
  known only at the render, a float, `in` of a string): as of a value,
  also of the messages (as their dicts), Python's `==`, `!=`, `in` of the
  attribute and the argument (evaluated once, at the call: of `in` of a
  string a substring, of a dict a key, of undefined false; a value Python
  cannot compare, hash or iterate the render fails). Of `gt` / `>` /
  `greaterthan`, `ge` / `>=`, `lt` / `<` / `lessthan`, `le` / `<=` of any
  argument alike: Python's ordering of the attribute and the argument
  (strings by code point, case-sensitive; numbers, bools by value; lists
  by their first unequal items; a pair it cannot order, undefined among
  them, the render fails). Of `odd`, `even`, `divisibleby` (its argument
  a constant int, a bool, within 32 bits) as of a value: Python's `%` of
  the attribute: of an int, a bool its remainder (of a divisor 0 the
  render fails; a float, an int beyond 32 bits not translated, the render
  fails); of a string Python's `%` format of it (exactly one conversion,
  a string: the test false; another format the render fails; a width, a
  precision of more than 9 digits not translated, the render fails); of
  another value the render fails. Of an argument maybe
  a message or holding one (also the messages, a selection of them), of a
  generator, of a message compared (by `select`, `reject`, an attribute
  holding one) with an argument not known a scalar (a string, a number,
  none: also of a list of them, a dict) not translated.
  Of a selection of the messages written in place (`messages |
  selectattr(...) [| list] | selectattr(...)`; of one held in a
  variable, of a reversed one, of a slice with an end not translated): as
  of a list of them as values (its dicts: the fields the C API sets), the
  attribute's first part a field of the messages.
- **`select` / `reject`** (a test as for `selectattr`, of the item
  itself) of a list built at the render, a value of the tools, a split's
  pieces, a string's characters: as `selectattr` of a value above (a
  generator: `| list`, `| join`, a `for` over it, ...).

## String methods

Of a string (also of `a ~ b` / `a + b` of strings: joined, in scratch; of
a variable set to one or to none, or not set: none, undefined, not
`"None"` or `""`, as also for `| first` / `| last` / `| length`; of a
value of the tools: of a string its string, of any other value Jinja's
error):

- `startswith` / `endswith` of a constant (or a tuple of them: Python's,
  one of them an affix, tried in order);
- `count` of a constant (positional, no start / end): Python's count of
  its non-overlapping occurrences, left to right; of `''` the code points
  + 1 (of a value of the tools not translated: of a list Python's
  `list.count`);
- `find` / `rfind` / `index` / `rindex` of a constant (positional, no
  start / end): Python's index in code points of its first (last)
  occurrence (of `''`: 0, the length); none: `find` / `rfind` -1, `index`
  / `rindex` Python's ValueError (the render fails); of none, undefined
  Jinja's error (`index` of a value of the tools not translated: of a list
  Python's `list.index`);
- `isspace()` / `isalpha()` / `isdecimal()` / `isdigit()` / `isnumeric()` /
  `isalnum()` / `isascii()`: Python's, each code point in the class
  (Unicode 15.1, Python 3.12 / 3.13; `class_data`), of `''` false
  (`isascii` true); of none, undefined Jinja's error;
- `islower()` / `isupper()` / `istitle()`: Python's (CPython's, of the
  case classes Lowercase, Uppercase, titlecase Lt; Unicode 15.1,
  `class_data`): a cased code point and none of another case (`istitle`:
  upper / title case only after one not cased, lower case only after a
  cased one); of none, undefined Jinja's error;
- **A string not UTF-8** (passed by the C API): of the classes above
  (`isspace()` ... `isascii()`, `islower()` / `isupper()` / `istitle()`),
  `wordcount`, the case mappings (`upper`, `lower`, `title`, `capitalize`,
  `swapcase`, ...) and `int` / `float` of a string a code point is
  UTF-8's (RFC 3629): a byte of an overlong form, of a surrogate's, of one
  beyond U+10FFFF, a byte 0xF8 or above not of one (in no class, not
  cased, kept as it is, not a digit); `length`, slices, indexing and a
  `for` over a string count lead bytes (see `reverse`);
- `removeprefix` / `removesuffix` of a constant (positional): Python's,
  the string without it if it starts (ends) with it, else the string;
  of none, undefined Jinja's error;
- `upper()` / `lower()` / `capitalize()`: as the filters (Python's, see
  Filters), but of none, undefined Jinja's error (a method of them), not
  the string of it;
- `title()`: Python's `str.title`, not Jinja's `title` filter: a code
  point after a cased one (Unicode's Cased, case-ignorable ones too, e.g.
  `ʰ`) its lower (a capital sigma's context too), else its title case
  (`they're` to `They'Re`); of none, undefined Jinja's error;
- `swapcase()`: Python's `str.swapcase`: an Uppercase code point its lower
  (a capital sigma's context too), a Lowercase one its upper (`ß` to `SS`),
  any other (a titlecase one, `ǅ`) itself; of none, undefined Jinja's
  error;
- `casefold()`: Python's `str.casefold`: Unicode's full case folding of
  each code point, no context (`ß` to `ss`, a final sigma to `σ`); of none,
  undefined Jinja's error;
- `join(iterable)`: Python's `str.join`: the iterable's items (a list's,
  a string's characters, a dict's keys; of undefined none) with the
  separator between them; an item not a string (a number, none, a list),
  an iterable none or a number of the input, a separator none or
  undefined: Jinja's error (not translated: an iterable a constant number,
  a keyword or other than one argument);
- `strip` / `lstrip` / `rstrip` of whitespace or constant ASCII characters;
- `split` of a constant separator (and a constant int `maxsplit` of
  32 bits, positional or keyword: at most that many pieces split off left to
  right, the last the rest; negative: every separator): indexed (a piece;
  out of range undefined), in a `for` (its pieces) and its `length`
  (their count);
- `split()` / `split(None)` (and a `maxsplit` as above): Python's split of
  whitespace (`str.isspace`'s; a run of it one separator, none at the
  ends; of a string of whitespace no pieces; the rest after `maxsplit`
  pieces without the whitespace before it), as the above (indexed, in a
  `for`, its `length`);
- `rsplit(sep)` / `rsplit()` (and a `maxsplit` as above): Python's split
  from the right: the separators found right to left (not overlapping:
  `'aaa'.rsplit('aa')` is `['a', '']`), at most `maxsplit` pieces split
  off from the end, the first the rest (of whitespace: its whitespace
  before kept), as the above (indexed, in a `for`, its `length`);
- `splitlines()` / `splitlines(keepends)` (a constant bool or int,
  positional or keyword): Python's lines (at `\n`, `\r`, `\r\n`, `\v`,
  `\f`, `\x1c` to `\x1e`, U+0085, U+2028, U+2029; none after the last
  break, of `""` none), their breaks kept if `keepends`, as the above
  (indexed, in a `for`, its `length`);
- `partition(sep)` / `rpartition(sep)` (a constant, not empty): Python's
  three pieces, before the first (last) `sep`, `sep`, after it (none
  found: the string and two empty ones; `rpartition`: two empty ones and
  the string), as the above (indexed, in a `for`, its `length`);
- a split's pieces (of each of the above) as the operand of a filter (but
  `length`, `count`, `first`, `last`: as above), of `join` or an item of a
  list, a dict: a list of the pieces, built in scratch (too small: the render
  returns `(size_t)-1`), e.g. `| join(',')`, `| list`, `| tojson`, `| sort`,
  `| unique`, `| map('upper')`, `', '.join(s.split())`, `[s.split(',')]`;
  of `partition` / `rpartition` (Python's tuple, its repr not a list's)
  only of `join`, `list`, `tojson`, `sort`, `unique`, `map`; `| items` of
  them: the render fails (Jinja renders a generator's address); sliced
  (`s.split(',')[1:]`, a step too: Python's subscript of their list, a
  bound not an int nor none, a step 0 its error; a constant string bound
  not translated) and reversed where iterated (see `reverse`): a list too
  (of a partition a tuple: where its repr is not taken, as above,
  iterated, indexed, its first / last, a `for` over them with `else` too);
  of none, undefined Jinja's error;
- `x in` / `not in` a split's pieces (of each of the above, of a partition
  too): Python's membership, a string equal to a piece (each compared as
  the pieces are found, the pieces in no scratch; of a slice of them its
  list in scratch); a number, a bool, none, a list, a dict never equal to
  one; of none, undefined Jinja's error;
- a split's pieces `==` / `!=` a list (a constant, a value of the tools,
  another split's pieces): Python's, piece by piece (the pieces as a list
  in scratch, given back after the comparison); a string, a number, a
  bool, none, undefined, a message, the messages never equal; of a
  partition (a tuple) never equal to a list (two partitions: not
  translated); of none, undefined Jinja's error;
- `ljust` / `rjust` / `center(width[, fillchar])`, `zfill(width)`
  (positional; `width` an int or a bool, `fillchar` a constant code
  point): Python's padding to `width` code points (as wide or wider: the
  string itself; `center`'s extra one left where the margin and `width`
  are odd; `zfill`'s zeros after a leading `+` / `-`), in scratch (too
  small: the render returns `(size_t)-1`); of none, undefined Jinja's error
  (a width never an int or a bool too, also `expandtabs`'s; a width of
  the tools not translated);
- `expandtabs([tabsize])` (positional; an int or a bool, 8 if none
  given): Python's, a tab spaces up to the next column a multiple of
  `tabsize` (`tabsize` <= 0: the tab removed), the column in code points
  since the last `\n` or `\r`; in scratch (too small: the render returns
  `(size_t)-1`); of none, undefined Jinja's error; a `tabsize` known
  only as another kind (Python's error at the render), by keyword: not
  translated;
- `replace(old, new[, count])` (positional): Python's `str.replace` of
  strings, as `| replace`; `count` an int or a bool; arguments also values
  of the tools, by their kind at the render; of none, undefined, an
  argument not a string (a count not an int): the render fails.

## Tests

- `defined` / `undefined`, `none`, `string`, `number` (an int, a bool; of a
  value of the tools a number, a bool), `boolean`, `integer`, `float`,
  `mapping`, `iterable` (undefined: iterable), `sequence` (as Jinja's: a
  string, undefined, the messages, a message, a list, a dict; not a loop),
  `true` / `false` (Python's identity: a bool, a JSON true / false of the
  tools; an int 1 / 0, anything else not).
- The tests of a comparison (`eq` / `equalto` / `==`, `ne`, `lt`, `le`,
  `gt`, `ge` and their aliases, `in`): as the comparison.

## Values of the tools

The tools (a JSON array, at most 64 containers deep; the render validates
it; a number with a fraction or an exponent Python's float, `json.loads`:
written as Python's repr, `1e+20`, `1.5e-07`, `100.0`, compared by value)
and the messages' JSON fields (`tool_calls`) are read in place:

- `tojson` with `indent` / `ensure_ascii` / `separators` (a constant tuple
  or list of two strings) / `sort_keys` as `json.dumps` (sorted: each
  object's members by the decoded key, by code point; each member a scan
  of the object's text, its members' values too: its members × its
  length);
- `for` over an array (an object's keys); `for k, v in x.items()` and `x |
  items` (its members; of undefined `| items` none).  `x.items()` of a
  template's string, none or undefined and `x | items` of a string or none:
  the render fails (Jinja's error); `for k, v in x |
  dictsort` (by the key; `case_sensitive`, `reverse` constants; keys first
  differing in a character not ASCII, not case sensitive: the render fails;
  each item a scan of the members: quadratic in them; of a non-mapping the
  render fails);
- `for a, b, ... in x` (a tuple of names) over an array, a list or tuple
  literal: each item unpacked as Python's (an array's, a list's, a
  tuple's elements, an object's keys, a string's characters; of an item
  with another count of elements or not iterable the render fails; a
  name twice: the last); not `loop.previtem` / `nextitem` of it, not a
  nested target (`a, (b, c)`);
- `x.keys()` / `x.values()` of an object in a `for`, `in`, `length`,
  `list`, `join`; `x.items() | length` (its members' count; of another
  value the render fails; not `x.items() | list`, a list of Python's
  tuples); `x.get(k, d)` as Python's `dict.get` (also of a message and a
  dict built at render time);
- `.attr` / `['key']` / `[k]` (of a string: its code point; k a string or
  int known at the render: the member, the item, of a method's name the
  method, as Jinja's getitem);
- truth, `length`, `==` with a string, `<` / `<=` / `>` / `>=` with an int
  (numbers, bools by value), `in` (a key, an item equal to a value (also
  not a constant; an int, a bool by value), a substring);
- `a or b` / `a and b` of them (a value); the tests above; `set`;
- `x | items` as a value (Hermes-3: a macro's argument): Jinja's generator,
  of any `x`: its attributes and items undefined (also `gi_frame`,
  `gi_code`: the sandbox's) but its methods (`send`, `throw`, `close`;
  `gi_running`, `gi_suspended`, `gi_yieldfrom` not translated: the render
  fails), true, `iterable` (not `sequence`, `mapping`, `string`, `none`);
  `length`, `count`, `tojson`, `last` fail (Python's error); iterated
  (`sum`, `first`, `reverse`, `list`, `join`, `in`, a `for`, `min` /
  `max`, ...; Jinja's: its pairs) not translated;
- a string with escapes and a kept `tojson` are written to scratch; so is
  `tojson` of a string (also `a ~ b`, none, undefined: the render fails) as
  a value (a list's item, `a ~ b`, set), not written, and with
  `ensure_ascii` true (`sort_keys` of it: no keys).

## Lists and dicts built at render time

- **Literals** of strings, none, int and bool constants, values of the
  tools, lists, dicts, messages (a dict of the fields set: the keys the
  template reads of a value are fields the C API sets; what reads all its
  keys, its `length`, `tojson`, `for`, `repr`, is not translated).
- **`dict(k=v, ...)`** (Jinja's global, not set again): a dict literal;
  **`dict(base, k=v, ...)`** Python's: the members of base (a dict, an
  object of the tools, a message as a value) in their order, a keyword
  replacing a member's value in place, else appended; in scratch.  Of a
  list or `| items` (Python's pairs), of `*args` / `**kwargs` or two
  positional arguments not translated; of another value (a string, a
  number, undefined: Jinja's error of its keys; a value of the tools not
  an object, an array of pairs too: not translated) the render fails.
- **Slices** of a list (`l[a:b:c]`, Python's): a list, of messages as
  values too (a for over it, also `[::-1]`, its length, `+`).
- **`+` of lists**, also of an array of the tools or the messages, a
  conditional, a variable (also one set to the messages elsewhere: a list
  of dicts there) or a namespace attribute.
- **Filters:** `join` (of strings, numbers, bools; of a string its
  characters, of a dict, an object its keys; a separator of any value:
  Python's `str` of it), `list` (items, keys, characters), `tojson` (with
  `indent` / `ensure_ascii` / `separators` / `sort_keys`), `length`.
- **Else:** truth, tests, `for` (`items()`), `keys()` / `values()` (as of
  the tools), `.attr` / `['key']` / `[k]` (of a string: its code point),
  `'key' in`, `in` of an item (an int, a bool by value; an int known at the
  render in no scratch).
- **Storage:** their items views in scratch (a list appended to in a
  `for`: linear in its items, also of dicts and lists); an int known only
  at the render as a value (an item, a macro's argument) its JSON text
  there.

## Not translated

Raises `UnsupportedError` at generation, or the render fails where noted:

- **Values:** dict keys other than string constants; `messages[k:]` with
  k a value of the tools; a slice of the messages with a step (but a
  `for` over `[::-1]`); a slice of the messages with an end as a value,
  in `selectattr` / `rejectattr`; a slice with an end of a slice not in a
  variable (`messages[1:][:1]`: set it first); ints beyond ±(2^31 −
  1) (the render fails); a float known only at the render (of a
  condition of the messages; from 2^53 one not exactly its repr's value
  as an item of a list or a dict: `[1e23]`); JSON floats of more than
  15 significant digits, beyond the normal range of a double ([1e-307,
  1e308)), from 1e16 not exactly a double (`1e23`, `1.5e300`: an exact
  one is an odd int times 5^p below 2^53 (so p ≤ 22) times a power of 2, so
  below 1e37; Python compares it with an int by the double's
  value; the render fails); content parts; a
  message or none (not narrowed) written, compared, as a value, its
  methods, and its tests and attributes but of a variable.
- **Attributes of a number:** an attribute of Python's int / float / bool
  (`real`, `imag`, `numerator`, `is_integer`, ...: they differ by Python
  version), also in `selectattr` / `map` / `sort` / ...
  (`[0, 1] | selectattr('real')`, `range(3) | map(attribute='imag')`): of
  an item of a list or a value of the tools the render fails, of an int,
  a float or a bool known at generation not translated; likewise of a
  string or a list an attribute that is not one of its translated methods
  (of a string literal not translated), of a generator one that is not a
  method.
- **Strings:** a string with a lone surrogate (Python's, not UTF-8: a
  literal's escape `'\ud800'`, the template's text, a special token of the
  config) where the C gets it (not where folded away: `| length`, a branch
  never taken, a token not read); other string methods; `split` / `rsplit` /
  `splitlines` /
  `partition` / `rpartition` but indexed, in a `for`, the operand of a
  filter or of `join`, an item of a list, sliced, reversed where iterated,
  `x in` them (e.g. a namespace attribute set to them), of a
  `maxsplit` not a constant int of 32 bits (a `keepends` not a constant
  bool or int, a separator of `partition` not a constant string); `+` of
  a `| safe` string or its methods with arguments (Markup escapes the
  other operand).
- **Namespaces:** a growing string attribute of a `namespace()` in a `for`
  or `if`; a `namespace()` set in more than one place of one scope (an
  `if`'s branches); a growing string attribute of a name more than one
  `namespace()` sets; an attribute not in its `namespace()` set in a `for`,
  or in an `if` to other than a string, an int or a value of the tools (a
  flag, a list, ...) or to a growing string; a growing string attribute
  set again in a nested `for`, a `for` other than over the messages, or in
  a `for` to a growing string.
- **Macros:** one with a `for`, a namespace attribute set or a `set` in a
  branch left after folding, in an expression where not evaluated first
  (`x ~ f(x)`, a branch of `a if c else b`, `and` / `or`); setting a
  growing string attribute; recursive ones reading the tools, the date or
  `add_generation_prompt`, with a default not a constant, defined in more
  than one branch, or calling one defined in an `if` inside the one of
  their definition or reading a template variable; `caller` but in a
  call block's macro (see above); a call of an argument reading a
  namespace attribute the body (or a macro it calls) sets (Jinja's the
  value at the call); a macro
  named like a global; a macro's name as a value after its definition in
  its block (`j is defined`, `if j`, `{{ j }}`: Jinja's Macro object;
  before it and after the block undefined, as Jinja's), in a macro calling
  itself a macro's of the template anywhere; a macro and a variable of one
  name: the macro defined in an `if`, its name called or read where a
  `set` in an `if` maybe bound it to the variable; a variable of a `for`,
  a macro, a `set` block starting as a macro's name (Jinja's Macro
  object) or a global not translated as a value (`range`, `dict`, ...)
  read where its `set` maybe did not run.
- **Statements:** leaving its loop (`break`,
  `continue`) in a `set` block; a variable set to `a and b` / `a or b` of
  which only the truth value is known (of the messages and a bool) printed,
  compared or set again to another kind than a bool; a variable set to a
  bool or an int, then to a string; `*` of a string variable set again to
  a bool or an int (Python repeats the string), `+` of it but with a string
  (Python's of strings or of ints); a namespace attribute set
  to a string and to a bool or an int.
- **`strftime_now`** of other conversions (`%H`, ...) or of a format not
  constant.
- **Filters:** most others; `first` of a selection, `first` / `last` of a
  message as a value (also a value holding one); a `selectattr` of a JSON
  field but in a `for`; of the tools `items()` but in a `for` and
  `length` (as a value, also `| list`: Python's tuples); `| items` as a
  value iterated (but `for k, v in x | items`: `list`, `join`, `in`, a
  `for` of one target, also through a variable or a macro's argument) or
  an item of a list or dict literal, as a string (Jinja's: its address)
  the render fails; `unique` with `attribute` or other than as a `| list`;
  `batch`, `slice` with `n` not a constant int from 1 to 65536, a
  `fill_with` maybe none, undefined, a value of the tools, a message, a
  Markup or holding one, of the messages, a split's pieces or another
  operand than a list, a string, a dict, a value of the tools; `groupby`
  other than as a `for`'s iterable (Python's tuples: their repr), a group
  as a value (output, `tojson`, iterated, `loop.previtem` / `nextitem`),
  with a `default`, other arguments, of the messages, in a `for` of
  another target, `recursive`, binding its target's name in the body (`set`, a
  `for`, `with`, a macro's or `call`'s parameter, even in their own scope);
  `sort` with an `attribute` of a comma or a negative int, arguments not
  constants or too many arguments; `xmlattr` of a message, of an operand
  not translated as a value (a float or its `int` known only at the
  render, a split's pieces, `range`, a tuple, `loop`, a namespace), of a
  dict of a message (also one maybe undefined: skipped) or of a Markup
  (not escaped), with an `autospace` not a constant.

## Golden example

[`tests/golden/chat_template.c`](../tests/golden/chat_template.c) is the
C code of one template ([`golden_cases.py`](../tests/golden_cases.py);
prompts:
[`chat_template.chat.json`](../tests/golden/chat_template.chat.json))
with a case per feature:

- for over the messages
- if / elif / else
- ==, !=, and, or, not
- + of strings
- loop.first / last / index0
- is defined
- bos_token / eos_token
- add_generation_prompt
- raise_exception
- set (in if / else, in the for body; of a + b)
- messages[0] / [-1] / [1:] / [loop.index0 - 1]
- for over messages[::-1], over messages | reverse
- a string reversed (`| reverse`)
- a list reversed, joined (`| reverse | join`)
- messages | length
- namespace (a flag set after namespace(), a counter + 1 per message, a sum
  of loop.index (checked: beyond 32 bits the render fails), a string growing
  in the for, also in a reversed for; compared, a part of a + b, its truth
  value, a + b of it compared, two of them compared, a if c else b of it: a
  part of a + b, tested per branch; in of it)
- a if c else b (a part of a + b)
- a if c else b of a branch that always fails
- is string narrowing the else to undefined (its [0] failing)
- %, // and unary - of ints
- ** of ints
- is even, is odd, is divisibleby of ints
- is odd, % n == r of a string of the tools (its % format)
- is lower, is upper, is sameas none of a message's fields
- * of a string and an int
- * of a list and an int
- unary - of a value of the tools
- unary - of a value surely not a number (Jinja's error where reached)
- arithmetic, an order of values surely Python's TypeError (Jinja's error where reached)
- and / or of a right operand that always fails (Jinja's error where evaluated)
- a list or dict literal of an item that always fails (Jinja's error where evaluated)
- first / last of a selection of the messages
- startswith / endswith of a tuple of strings
- '%s' % x of a constant format of %s and %%
- '%s' | format(a, b) (as % of a tuple)
- sum of a list built at the render (a namespace's list of ints)
- str.format of a constant format of {}, {0}, {name}
- int of a string with a default
- float of a value of the tools with a default
- indent of a string
- center of a string, of an int
- wordcount of a string
- urlencode of a string
- truncate of a string
- reverse of a string of the tools
- escape of a string
- a growing string appended with itself (ns.s + x + ns.s)
- filters, a method, a slice and a for over a growing string
- trim (of a + b: part by part; of another value Python's `str` of it, as
  `| string`)
- is iterable (undefined: iterable)
- a variable set to a tuple, read for its items
- map('length') of the messages' contents
- range(...) as a list of its ints (index, in, join)
- is sequence (as Jinja's: a string, undefined, the messages, a message, a
  list, a dict; not a loop)
- is mapping
- [k] of a string (its code point; out of range undefined)
- a string's slice [a:b] (code points; of int bounds)
- a string's slice with a step ([::2], [::-1])
- an attribute a string lacks (undefined)
- tojson in an output (of a string, none, a bool; an operand of its a + b)
- string (of a string, none, undefined, a bool)
- safe (~ of it)
- a string's startswith / endswith / count / find / rfind / index /
  rindex / removeprefix / removesuffix / isspace / isalpha / isdecimal /
  isdigit / isnumeric / isalnum / isascii / islower / isupper / istitle /
  upper / lower / capitalize / title / swapcase / casefold / strip / lstrip / rstrip (of
  whitespace, of ASCII characters), join, expandtabs
- split(sep)[k] (a piece, out of range undefined), split()[k] (of whitespace),
  rsplit(sep, m)[k], rsplit(None, m) | last, splitlines() | length,
  splitlines(True)[-1], partition(sep)[2], rpartition(sep) | first,
  split(sep) | join(sep2), split(sep)[1:] | join, split(sep) | reverse | join,
  'a' in split(sep), a ~ b in split(sep) | list,
  center(10, '*'), zfill(12)
- split(sep, 1)[-1], | length, in a for of split(sep, maxsplit=1) (the last
  piece the rest)
- a macro (a default, a keyword argument, a set in it, a set of its output
  of several parts; its if kept: content maybe undefined; one with a for;
  one of a value of the tools)
- strftime_now (defined; of a constant format, the caller's date)
- names the template does not set (custom_tools, date_string: undefined)
- the tools (tojson with indent, a for, an attribute, in; set from
  custom_tools in a branch folded away)
- a set of selectattr of the messages never read (removed: it cannot fail)
- a list of rejectattr of messages[1:] (its truth, length, [-1])
- selectattr / select of the test in (a list of constants)
- selectattr of the messages, select of a list with a test argument known
  only at the render
- selectattr / select of a type test (mapping, number) of the messages, a
  list
- select / reject of an order test (>, le) of a list
- select / reject of a remainder test (odd, divisibleby) of a list
- the truth of a generator of the tools (if, not)
- the tests of a generator (is iterable, is sequence)
- rejectattr of a selection of the messages (a field it does not test)
- for over selectattr, its test's argument evaluated once (a namespace attribute set in the body)
- select / reject of a list (| join, a for over it)
- map(attribute=) of the messages (| join)
- map(attribute=) of a selection of the messages (| join)
- in of a message (its keys: the fields set) and of strings
- == of two messages
- not in of a list of constants
- reasoning_content (set, left out)
- min / max of a list of ints
- a macro defined in an if (also one calling itself)
- a call block (`caller()` with arguments, in a for)
- with in a for (its targets, a set of one in the body)
- a filter block of two filters (a for in its body)
- a set block with filters (trim | length of a for's output)
- a list set in a macro's body (its str, its join)
- a growing string in a for over the tools
- a growing string set again
- a growing string a part of another
- tojson with separators
- tojson of `a ~ b` as a list's item (`g5`)
- a namespace attribute grown as a list in a macro (`gml`)
- a string set over a value of the tools (v = v | tojson)
- unique (case_sensitive) | list
- sort (reverse, case_sensitive, attribute)
- messages[k] and a string's [k] of a value of the tools (Jinja's getitem)
- a call of a macro defined in an if where it maybe did not run (in an
  output: the render fails where it did not)
- a macro of a message argument that may fail
- + of an operand of any kind (Python's + at the render)
- `| items` as a value (a generator: no attributes but its methods,
  iterable)
- a conditional of two slices of the messages
- a slice of the messages with an end (`[:-1]`, `[1:3]`), set again in an if
- `is true` / `is false` of a bool and of a value of the tools
- `first` / `last` of a split's pieces, of the messages, of a string, of
  a value of the tools (an array, an object's key)
- a macro reading a template variable and setting a namespace attribute
- a message or none (a variable, a conditional), narrowed by `and`
- a growing string set again in a for over the messages (in an if's else)
- a slice of a + b of strings (a variable set to one)
- a variable set to a + b of strings or to none (`is none`, its length, a method)
- a for's item set to a + b of strings in an if (elsewhere the item, a value)
- a variable set to `a and b` of the messages and a bool (its truth value)
- a variable set to a string, then to a value of the tools
- a variable set to a string, then to a bool (`g2 != false`)
- `dict(base, k=v)` of a dict literal and of a message
- a for over a slice `[:-1][::-1]` of a list of messages as values (`g3`)
- `rejectattr(...) | list` of a variable set to the messages and to a list
  of them (`g3`: messages as values)
- loop.previtem / loop.nextitem of a for over the tools
- for over items() / | items of a string (the render fails)
- loop.cycle of a constant and a message's field
- loop.changed of a message's role in an `if`
- batch of the messages' roles, filled up, joined per row
- slice of the messages' roles in two lists, filled up
- groupby of the messages' roles by their first character
- xmlattr of a dict of a message's role, the loop index and none
- for ... if ... else over the messages (none passing)
- a namespace attribute not in its namespace() set in an if (undefined where
  not set)
- a macro of a for as the right operand after a constant left one
  (`'|' ~ f(x)`: captured first)
- a macro of a for in a list as the right operand after a namespace
  attribute (`gd.l + [gp(t.type)]`: captured first)
- folded: a variable of a constant, a test the C API rules out
- a float constant folded in a macro (`gfl`)
- a dict item's namespace attribute set to `a ~ b` (`gtk`)
- `tojson(sort_keys=true)` of the tools
