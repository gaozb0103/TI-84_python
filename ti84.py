#!/usr/bin/env python3
"""TI-84 Plus CE 網頁模擬器，獨立實作。
安裝套件：python -m pip install numpy scipy
啟動方式：python ti84.py
瀏覽器開啟 http://127.0.0.1:3000/ 。按 Ctrl+C 停止。
"""
"""Bounded expression parser and numeric engine for the calculator."""
import cmath
import math
import operator
import random
import re
import time
from fractions import Fraction

import numpy as np
from scipy import integrate, optimize, special


class CalcError(Exception):
    pass


def fail(reason="SYNTAX"):
    raise CalcError(reason)


def require(cond, reason="DOMAIN"):
    if not cond:
        fail(reason)


def integer(x, low=0, high=9999):
    require(low <= x <= high and int(x) == x)
    return int(x)


def real(x):
    if np.ndim(x) or abs(complex(x).imag) > 1e-12:
        fail("NONREAL ANS")
    x = float(complex(x).real)
    require(math.isfinite(x), "UNDEFINED")
    return x


def checked(v):
    if isinstance(v, np.ndarray):
        require(v.ndim <= 2 and v.size <= 1024, "DIM MISMATCH")
        require(np.isfinite(v).all(), "DOMAIN")
    else:
        if isinstance(v, np.generic):
            v = v.item()
        if isinstance(v, complex) and v.imag == 0:
            v = v.real
        require(math.isfinite(abs(v)), "DOMAIN")
        if abs(v) >= 1e100:
            fail("OVERFLOW")
    return v


def pack(v):
    if isinstance(v, np.ndarray):
        return [pack(i) for i in v]
    if isinstance(v, complex):
        return {"re": v.real, "im": v.imag}
    return float(v)


def unpack(v):
    if isinstance(v, dict):
        return complex(v["re"], v["im"])
    if isinstance(v, list):
        return checked(np.array([unpack(i) for i in v], dtype=complex if any(isinstance(i, dict) for i in v) else float))
    return checked(float(v))


def fmt(v, opts=None, frac=False):
    opts = opts or {}
    if isinstance(v, np.ndarray):
        if v.ndim == 2:
            return "[" + "".join("[" + ",".join(fmt(a, opts) for a in row) + "]" for row in v) + "]"
        return "{" + ",".join(fmt(a, opts) for a in v) + "}"
    if isinstance(v, complex) and v.imag != 0:
        if opts.get("complex") == "REAL":
            fail("NONREAL ANS")
        if opts.get("complex") == "re^θi":
            arg = cmath.phase(v) * (180 / math.pi if opts.get("deg") else 1)
            return fmt(abs(v), opts) + "e^(" + fmt(arg, opts) + "i)"
        im = ("" if abs(v.imag) == 1 else fmt(abs(v.imag), opts)) + "i"
        return (fmt(v.real, opts) if v.real else "") + ("−" if v.imag < 0 else "+" if v.real else "") + im
    v = real(v)
    if frac:
        f = Fraction(v).limit_denominator(10000)
        if abs(v - float(f)) <= 1e-10:
            return str(f).replace("-", "−")
    places, style = int(opts.get("places", -1)), opts.get("style", "NORMAL")
    if not v:
        v = 0
    if style in ("SCI", "ENG"):
        exp = math.floor(math.log10(abs(v))) if v else 0
        if style == "ENG":
            exp -= exp % 3
        mantissa = v / 10 ** exp
        s = (f"{mantissa:.10g}" if places < 0 else f"{mantissa:.{places}f}") + "ᴇ" + str(exp)
    else:
        s = f"{v:.10g}" if places < 0 or abs(v) >= 1e10 else f"{v:.{places}f}"
        s = re.sub(r"e([+-])0*", lambda m: "ᴇ" + ("-" if m[1] == "-" else ""), s)
    return s.replace("-", "−")


def factorial(x):
    return math.factorial(integer(x, 0, 69))


def root(n, x):
    if x < 0 and n % 2 == 1:
        return -((-x) ** (1 / n))
    return x ** (1 / n)


def normalcdf(a, b, mu=0, sigma=1):
    require(sigma > 0)
    return special.ndtr((b - mu) / sigma) - special.ndtr((a - mu) / sigma)


def list_sort(a, reverse=False):
    require(np.ndim(a) == 1, "DATA TYPE")
    return np.sort(a)[::-1] if reverse else np.sort(a)


def fraction(x):
    return x - np.trunc(x)


def combinations(n, r, order=False):
    n, r = integer(n, 0, 9999), integer(r, 0, 9999)
    require(r <= n)
    if order:
        require(r <= 70, "OVERFLOW")
        return math.perm(n, r)
    return math.comb(n, r)


OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv,
       "=": operator.eq, "!=": operator.ne, ">": operator.gt, "<": operator.lt,
       "<=": operator.le, ">=": operator.ge, "and": lambda a, b: bool(a) and bool(b),
       "or": lambda a, b: bool(a) or bool(b), "xor": lambda a, b: bool(a) ^ bool(b),
       "ncr": combinations, "npr": lambda n, r: combinations(n, r, True), "xroot": root}
PRECEDENCE = {"or": 1, "xor": 1, "and": 2, "=": 3, "!=": 3, "<": 3, ">": 3, "<=": 3, ">=": 3,
              "+": 4, "-": 4, "*": 5, "/": 5, "ncr": 6, "npr": 6, "^": 8, "xroot": 8, "!": 9, "°": 9, "%": 9}
FUNCS = {
    "abs": abs, "int": np.floor, "ipart": np.trunc, "fpart": fraction, "floor": np.floor,
    "ceil": np.ceil, "round": lambda x, d=0: round(x, integer(d, 0, 10)), "sign": np.sign,
    "gcd": lambda a, b: math.gcd(integer(a, 0, 10**12), integer(b, 0, 10**12)),
    "lcm": lambda a, b: math.lcm(integer(a, 0, 10**9), integer(b, 0, 10**9)),
    "remainder": operator.mod, "not": operator.not_, "cbrt": np.cbrt, "root": root,
    "logbase": math.log, "exp": np.exp, "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
    "conj": np.conj, "real": np.real, "imag": np.imag, "ncr": combinations, "npr": OPS["npr"],
    "randint": lambda a, b: random.randint(integer(a, -10**9, 10**9), integer(b, -10**9, 10**9)),
    "min": lambda *a: np.min(a), "max": lambda *a: np.max(a), "mean": np.mean, "median": np.median,
    "stddev": lambda x: np.std(x, ddof=1), "variance": lambda x: np.var(x, ddof=1),
    "sum": lambda x: np.sum(x), "prod": lambda x: np.prod(x), "cumsum": np.cumsum,
    "sorta": list_sort, "sortd": lambda a: list_sort(a, True),
    "dim": lambda a: np.array(a.shape) if a.ndim == 2 else len(a),
    "det": np.linalg.det, "transpose": np.transpose, "identity": lambda n: np.eye(integer(n, 1, 10)),
    "inv": np.linalg.inv, "normalcdf": normalcdf,
    "normalpdf": lambda x, m=0, s=1: np.exp(-.5*((x-m)/s)**2) / (math.sqrt(2*math.pi)*s) if s > 0 else fail("DOMAIN"),
    "invnorm": lambda p, m=0, s=1: m + s * special.ndtri(p) if s > 0 else fail("DOMAIN"),
    "binomcdf": lambda n, p, x: special.bdtr(integer(x), integer(n), p),
    "binompdf": lambda n, p, x: combinations(n, x)*p**x*(1-p)**(n-x) if 0 <= p <= 1 else fail("DOMAIN"),
    "poissonpdf": lambda m, x: math.exp(-m + x*math.log(m) - special.gammaln(integer(x)+1)),
    "poissoncdf": lambda m, x: special.pdtr(integer(x), m),
    "tcdf": lambda a, b, d: special.stdtr(d, b) - special.stdtr(d, a),
    "invt": lambda p, d: special.stdtrit(d, p),
}
EXTRA = ("sin", "cos", "tan", "asin", "acos", "atan", "sqrt", "ln", "log", "angle",
         "nderiv", "fnint", "solve", "seq", "rand", "fmin", "fmax")
NAMES = sorted(set(FUNCS) | set(EXTRA) | {"ans", "pi", "ncr", "npr", "xroot", "and", "or", "xor"}, key=len, reverse=True)
TOKEN = re.compile(r"\d+\.?\d*(?:[ᴇE][+-]?\d+)?|\.\d+(?:[ᴇE][+-]?\d+)?|\[[a-j]\]|l[1-6]|y\d|" +
                   "|".join(NAMES) + r"|[a-zθπ]|<=|>=|!=|.", re.I)
REPLACE = {"×": "*", "÷": "/", "−": "-", "≥": ">=", "≤": "<=", "≠": "!=", "²": "^2", "³": "^3",
           "√": "sqrt", "∛": "cbrt", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
           "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9", "₀": "0", "·": "*"}
VAR = re.compile(r"[a-zθ]|ans|l[1-6]|\[[a-j]\]|y\d")


class Parser:
    """Pratt parser. Expressions are data only and never evaluated as Python."""
    def __init__(self, expression):
        require(len(expression) <= 512, "MEMORY")
        s = expression.replace("⁻¹", "^(-1)").translate(str.maketrans(REPLACE))
        for fn in ("sin", "cos", "tan"):
            s = s.replace(fn + "^(-1)(", "a" + fn + "(")
        self.tokens = [t for t in TOKEN.findall(s) if not t.isspace()]
        self.tokens += [")"] * (self.tokens.count("(") - self.tokens.count(")"))
        self.tokens += [""]
        self.i = 0

    @property
    def token(self):
        return self.tokens[self.i].lower()

    def pop(self):
        t = self.tokens[self.i]
        if not t:
            fail()
        self.i += 1
        return t

    def group(self, stop):
        args = []
        if self.token != stop:
            while True:
                args.append(self.expr())
                if self.token == stop:
                    break
                if self.pop() != ",":
                    fail()
        self.pop()
        return tuple(args)

    def expr(self, level=0):
        raw = self.pop()
        t = raw.lower()
        if t == "(":
            node = self.expr()
            if self.pop() != ")":
                fail()
        elif t in ("+", "-"):
            node = ("neg" if t == "-" else "pos", self.expr(7))
        elif t[0] in "0123456789.":
            node = ("num", checked(float(t.replace("ᴇ", "e"))))
        elif t == "{":
            node = ("array", *self.group("}"))
        elif t == "[":
            rows = []
            while self.pop() == "[":
                rows.append(("array", *self.group("]")))
                if self.token == "]":
                    break
                if self.token == ",":
                    self.pop()
            if self.pop() != "]" or not rows:
                fail()
            node = ("array", *rows)
        elif t == "rand" and self.token != "(":
            node = ("call", "rand")
        elif (t in FUNCS or t in EXTRA or t.startswith(("l", "[", "y")) and len(t) > 1) and self.token == "(":
            self.pop()
            node = ("call", t, *self.group(")"))
        elif t in ("π", "pi", "e", "i") and raw not in ("E", "I"):
            node = ("num", {"π": math.pi, "pi": math.pi, "e": math.e, "i": 1j}[t])
        elif VAR.fullmatch(t):
            node = ("var", raw.upper())
        else:
            fail()
        while self.token and self.token not in (")", ",", "}", "]"):
            op = self.token
            implicit = op not in PRECEDENCE
            if implicit:
                if op[0] in "0123456789." and node[0] == "num" and self.tokens[self.i-1][-1] in "0123456789.":
                    fail()
                op = "*"
            p = PRECEDENCE[op]
            if p <= level:
                break
            if not implicit:
                self.pop()
            if op in ("!", "°", "%"):
                node = ("post", op, node)
            else:
                node = ("op", op, node, self.expr(p - (op == "^")))
        return node

    def parse(self):
        node = self.expr()
        if self.token:
            fail()
        return node


def derivative(f, x, h=None):
    h = h or 1e-5 * max(1, abs(x))
    return (f(x + h) - f(x - h)) / (2 * h)


def quadrature(f, lo, hi):
    val, err = integrate.quad(f, lo, hi, limit=60)
    require(err <= max(1e-7, abs(val)*1e-5), "TOL NOT MET")
    return val


class Engine:
    def __init__(self, data):
        self.opts = data.get("options", {})
        self.deg = self.opts.get("deg")
        self.vars = {k.upper(): unpack(v) for k, v in data.get("vars", {}).items() if VAR.fullmatch(k.lower())}
        self.funcs = {}
        self.remaining = 650000
        self.deadline = time.monotonic() + 2
        self.active = set()
        for i, f in enumerate(data.get("functions", [])[:10]):
            if f.strip():
                self.funcs["Y" + str((i + 1) % 10)] = f

    def bind(self, node, var="X"):
        def bound(x):
            old = self.vars.get(var, 0)
            try:
                self.vars[var] = float(x)
                return real(self.evaluate(node))
            finally:
                self.vars[var] = old
        return bound

    def y(self, name, x):
        require(name in self.funcs and name not in self.active, "INVALID")
        self.active.add(name)
        try:
            if isinstance(self.funcs[name], str):
                self.funcs[name] = Parser(self.funcs[name]).parse()
            return self.bind(self.funcs[name])(x)
        finally:
            self.active.remove(name)

    def call(self, t, args):
        if t in ("nderiv", "fnint", "solve", "seq", "fmin", "fmax"):
            require(len(args) in (3, 4, 5) and args[1][0] == "var", "ARGUMENT")
            f = self.bind(args[0], args[1][1])
            p = [real(self.evaluate(v)) for v in args[2:]]
            if t in ("fmin", "fmax"):
                require(len(p) >= 2 and p[0] < p[1], "ARGUMENT")
                factor = -1 if t == "fmax" else 1
                return optimize.minimize_scalar(lambda z: factor*f(z), bounds=p[:2], method="bounded",
                                                options={"xatol": 1e-10}).x
            if t == "nderiv":
                return derivative(f, *p)
            if t == "fnint":
                return quadrature(f, *p)
            if t == "solve":
                root_x = optimize.newton(f, p[0], maxiter=80)
                require(abs(f(root_x)) < 1e-6, "NO SIGN CHG")
                return root_x
            a, b = p[:2]
            h = p[2] if len(p) > 2 else 1
            require(0 <= (b - a) / h <= 998, "INVALID DIM")
            return np.array([f(a + i*h) for i in range(math.floor((b-a)/h+1e-10) + 1)])
        a = [self.evaluate(v) for v in args]
        if t in FUNCS:
            return FUNCS[t](*a)
        if t == "rand":
            require(not a, "ARGUMENT")
            return random.random()
        if t.upper() in self.funcs:
            return self.y(t.upper(), real(a[0]))
        if t.upper() in self.vars and t not in EXTRA:
            v = self.vars[t.upper()]
            require(np.ndim(v) == len(a), "INVALID DIM")
            return v[tuple(integer(n, 1) - 1 for n in a)]
        if t == "log" and len(a) == 2:
            return math.log(*a)
        require(len(a) == 1, "ARGUMENT")
        x = a[0]
        unit = math.pi / 180 if self.deg else 1
        if t in ("sin", "cos", "tan"):
            x = x * unit
            if t == "tan" and np.any(np.abs(np.cos(x)) < 1e-14):
                fail("DOMAIN")
            v = getattr(np, t)(x)
            return 0 if np.isscalar(v) and abs(v) < 1e-14 else v
        if self.opts.get("complex", "REAL") != "REAL":
            x = np.asarray(x, dtype=complex) if np.ndim(x) else complex(x)
        if t in ("asin", "acos", "atan"):
            return getattr(np, "arc" + t[1:])(x) / unit
        if t == "angle":
            return np.angle(x) / unit
        if t in ("sqrt", "ln", "log"):
            return {"sqrt": np.sqrt, "ln": np.log, "log": np.log10}[t](x)
        fail("UNDEFINED")

    def evaluate(self, node):
        self.remaining -= 1
        if self.remaining < 0 or (self.remaining % 256 == 0 and time.monotonic() > self.deadline):
            fail("MEMORY")
        kind = node[0]
        if kind == "num":
            return node[1]
        if kind == "var":
            if node[1] in self.funcs:
                return self.y(node[1], self.vars.get("X", 0))
            if len(node[1]) > 1 and node[1] not in self.vars and node[1] != "ANS":
                fail("UNDEFINED")
            return self.vars.get(node[1], 0.0)
        if kind == "array":
            return checked(np.array([self.evaluate(i) for i in node[1:]], dtype=float))
        if kind == "call":
            return checked(self.call(node[1], node[2:]))
        if kind in ("neg", "pos"):
            v = self.evaluate(node[1])
            return -v if kind == "neg" else v
        op, a = node[1], self.evaluate(node[2])
        if kind == "post":
            if op == "!":
                return factorial(a)
            return a / 100 if op == "%" else a if self.deg else math.radians(a)
        b = self.evaluate(node[3])
        if op == "^":
            if np.ndim(a) == 2:
                require(a.shape[0] == a.shape[1], "INVALID DIM")
                return checked(np.linalg.matrix_power(a, integer(b, -99, 99)))
            if np.isscalar(a) and np.isscalar(b) and a == 0 and b == 0:
                fail("DOMAIN")
            if type(a) is int:
                a = float(a)
            if np.isscalar(b) and abs(b) < 2 and abs(b-1/3) < 1e-13:
                return checked(np.cbrt(a))
            return checked(a ** b)
        if np.ndim(a) == np.ndim(b) == 1:
            require(len(a) == len(b), "DIM MISMATCH")
        if op == "*" and np.ndim(a) == np.ndim(b) == 2:
            require(a.shape[1] == b.shape[0], "DIM MISMATCH")
            return checked(a @ b)
        if op == "/" and np.any(np.equal(b, 0)):
            fail("DIVIDE BY 0")
        return checked(OPS[op](a, b))

    def calc(self, expr):
        pieces = re.split("→|->", expr.strip())
        require(len(pieces) <= 2, "SYNTAX")
        s = pieces[0].strip()
        frac = s.endswith("►Frac")
        s = s.removesuffix("►Frac").removesuffix("►Dec")
        value = self.evaluate(Parser(s).parse())
        if np.iscomplexobj(value) and self.opts.get("complex", "REAL") == "REAL" and np.any(np.imag(value) != 0) and "i" not in s.replace("sin", ""):
            fail("NONREAL ANS")
        packed = pack(value)
        result = {"value": packed, "text": fmt(value, self.opts, frac)}
        self.vars["ANS"] = value
        if len(pieces) > 1:
            name = pieces[1].strip().translate(str.maketrans(REPLACE)).upper()
            require(VAR.fullmatch(name.lower()) and not name.startswith("Y") or name == "Y", "INVALID")
            require(np.ndim(value) == (2 if name.startswith("[") else 1 if len(name) == 2 else 0), "DATA TYPE")
            self.vars[name] = value
            result["store"] = name
        return result


"""Run with python app.py and visit port 3000."""
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from scipy import optimize



ASSETS = {
    'hardware.js': r'''const $ = sel => document.querySelector(sel);
const $$ = sel => [...document.querySelectorAll(sel)];
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const storage = {
  read(key, fallback) { try { return JSON.parse(localStorage.getItem('ti-ce.'+key)) ?? fallback } catch {return fallback} },
  write(key, val) { try {localStorage.setItem('ti-ce.'+key,JSON.stringify(val))} catch {} }
};
const keys = [
  ['y','Y=','STAT PLOT','F1','top'],['window','WINDOW','TBLSET','F2','top'],['zoom','ZOOM','FORMAT','F3','top'],['trace','TRACE','CALC','F4','top'],['graph','GRAPH','TABLE','F5','top'],
  ['2nd','2nd','','','blue'],['mode','MODE','QUIT'],['del','DEL','INS'],null,null,
  ['alpha','ALPHA','A-LOCK','','green'],['x','X,T,θ,n','LINK','','wide'],['stat','STAT','LIST'],null,null,
  ['math','MATH','TEST','A'],['apps','APPS','ANGLE','B'],['prgm','PRGM','DRAW','C'],['vars','VARS','DISTR'],['clear','CLEAR'],
  ['inv','x⁻¹','MATRIX','D','big'],['sin','SIN','sin⁻¹','E'],['cos','COS','cos⁻¹','F'],['tan','TAN','tan⁻¹','G'],['^','^','π','H','big'],
  ['square','x²','√','I','big'],[',',',','EE','J','big'],['(','(','{','K','big'],[')',')','}','L','big'],['/','÷','e','M','op'],
  ['log','LOG','10ˣ','N'],['7','7','u','O','num'],['8','8','v','P','num'],['9','9','w','Q','num'],['*','×','[','R','op'],
  ['ln','LN','eˣ','S'],['4','4','L₄','T','num'],['5','5','L₅','U','num'],['6','6','L₆','V','num'],['-','−',']','W','op'],
  ['sto','STO→','RCL','X'],['1','1','L₁','Y','num'],['2','2','L₂','Z','num'],['3','3','L₃','θ','num'],['+','+','MEM','"','op'],
  ['on','ON','OFF','','on'],['0','0','CATALOG','␣','num'],['.','.','i',':','num'],['neg','(−)','ANS','?','num small'],['enter','ENTER','ENTRY','SOLVE','op enter']
];
const keyMap = Object.fromEntries(keys.filter(Boolean).map(a=>[a[0],a]));
$('#keys').innerHTML=keys.map((k,i)=>{
  if(!k)return '';
  const [name,face,alt='',alpha='',classes='']=k;
  return '<button class="key" style="grid-area:'+(1+Math.floor(i/5))+'/'+(i%5+1)+'" data-key="'+name+'" aria-label="'+face+'"><span class="legend">'+alt+(alpha?'<i>'+alpha+'</i>':'')+'</span><span class="cap '+classes+'"><span class="face"><span>'+face+'</span></span></span></button>';
}).join('');
function resize() {
  let space = parseFloat(getComputedStyle($('main')).paddingTop);
  let h = window.innerHeight - space, w=window.innerWidth;
  let zoom = Math.min((w - (w<520?18:42))/440,Math.max(.66,(h-(space?27:Math.max(36,h*.065)))/844),1.55);
  if(!space && !document.fullscreenElement && !document.body.classList.contains('focused')) zoom=Math.min(zoom,(w-447)/440);
  document.documentElement.style.setProperty('--zoom',zoom);
}
addEventListener('resize',resize);
function setColor(color) {
  $('#calculator').dataset.color = color;
  $$('.palette button').forEach(b=>b.setAttribute('aria-pressed',color===b.dataset.color));
  storage.write('color',color);
}
$$('.palette button').forEach(b=>b.onclick=()=>setColor(b.dataset.color));
setColor(storage.read('color','graphite'));
let sound=storage.read('sound',true), audio;
function clickSound() {
  if(!sound || !window.AudioContext)return;
  try{
    audio ??= new AudioContext();
    if(audio.state==='suspended') audio.resume();
    const t=audio.currentTime, gain=audio.createGain(),osc=audio.createOscillator();
    osc.frequency.setValueAtTime(710,t);osc.frequency.exponentialRampToValueAtTime(120,t+.023);
    gain.gain.setValueAtTime(.055,t);gain.gain.exponentialRampToValueAtTime(.0001,t+.032);
    osc.type='triangle';osc.connect(gain).connect(audio.destination);osc.start(t);osc.stop(t+.033);
  }catch{}
}
function updateSound(){
  $('#sound').setAttribute('aria-pressed',sound);
  $('#sound').setAttribute('aria-label',sound?'關閉按鍵音':'開啟按鍵音');
}
updateSound();
$('#sound').onclick=()=>{sound=!sound;updateSound();storage.write('sound',sound);clickSound()};
function fullChanged(){
  const b=document.fullscreenElement||document.body.classList.contains('focused');
  $('#full').setAttribute('aria-label',b?'退出全螢幕':'全螢幕');
  $('#full path').setAttribute('d',b?'M4 9h5V4m6 0v5h5M4 15h5v5m6 0v-5h5':'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5');
  resize();
}
$('#full').onclick=async()=>{
  if(document.fullscreenElement) await document.exitFullscreen();
  else if(document.body.classList.contains('focused'))document.body.classList.remove('focused');
  else try{await document.documentElement.requestFullscreen()}catch{document.body.classList.add('focused')}
  fullChanged();
};
document.addEventListener('fullscreenchange',fullChanged);
resize();

const dlg=$('dialog'),panel=$('#panel');
function dialog(title,html){
  $('#dialogTitle').textContent=title;
  panel.innerHTML=html;
  if(!dlg.open)dlg.showModal();
  dlg.scrollTop=0;
}
dlg.onclick=e=>{if(e.target===dlg && (e.clientX<dlg.getBoundingClientRect().left||e.clientX>dlg.getBoundingClientRect().right||e.clientY<dlg.getBoundingClientRect().top||e.clientY>dlg.getBoundingClientRect().bottom))dlg.close()};
$('#close').onclick=()=>dlg.close();
$('#keyboard').onclick=()=>dialog('鍵盤與操作說明',
  '<p>直接輸入算式即可回到計算畫面。按 Y= 編輯函數，按 GRAPH 繪圖，按 TRACE 後用方向鍵追蹤曲線。也可以直接拖曳圖形或滾動縮放。</p>'+
  [['計算 / 確認','Enter'],['刪除 / 清除','Backspace / Esc'],['第二功能 / 字母','Shift / Alt'],['移動游標','← ↑ ↓ →'],['輸入變數','X'],['平方 / 次方','² / ^'],['圓周率','π 或 pi'],['編輯函數 / 視窗','F1 / F2'],['縮放 / 追蹤 / 繪圖','F3 / F4 / F5'],['返回計算畫面','2nd → MODE'],['查看數值表','2nd → GRAPH'],['關機 / 開機','2nd → ON / ON']].map(([label,code])=>'<div class="line">'+label+'<kbd>'+code+'</kbd></div>').join('')+
  '<p>按 2nd 選取藍字功能，按 ALPHA 輸入綠字字母。MODE 可切換角度單位、圖形種類和顯示方式。計算紀錄與設定會保留在這個瀏覽器。</p>');
const keyAliases={Enter:'enter','=':'enter',Escape:'clear',Backspace:'back',Delete:'del',ArrowUp:'up',ArrowDown:'down',ArrowLeft:'left',ArrowRight:'right',Shift:'2nd',Alt:'alpha',F1:'y',F2:'window',F3:'zoom',F4:'trace',F5:'graph',Home:'homekey',End:'endkey',x:'x',X:'x','²':'square','÷':'/','×':'*','−':'-'};
const buttons=$$('[data-key]');
function hit(k){
  clickSound();
  const btn=buttons.find(b=>b.dataset.key===k&&!b.classList.contains('padcenter'));
  if(btn){
    btn.classList.add('pushed');
    clearTimeout(btn.flash);btn.flash=setTimeout(()=>btn.classList.remove('pushed'),95);
  }
  enqueue(k);
}
let repeat;
function stopRepeat(){clearTimeout(repeat)}
buttons.forEach(b=>{
  b.addEventListener('click',e=>{if(!b.repeating||!e.detail)hit(b.dataset.key);b.repeating=false});
  b.addEventListener('pointerdown',()=>{
    b.repeating=false;
    if(['up','down','left','right','del'].includes(b.dataset.key)) {
      stopRepeat();
      const again=()=>{b.repeating=true;hit(b.dataset.key);repeat=setTimeout(again,84)};
      repeat=setTimeout(again,360);
    }
  });
  b.addEventListener('pointerleave',stopRepeat);
  b.addEventListener('contextmenu',e=>e.preventDefault());
});
addEventListener('pointerup',stopRepeat);addEventListener('pointercancel',stopRepeat);
addEventListener('keydown',e=>{
  if(dlg.open || e.metaKey || e.ctrlKey || e.isComposing)return;
  if(e.key==='Escape'&&document.body.classList.contains('focused')){document.body.classList.remove('focused');fullChanged();return}
  if((e.key==='Shift'||e.key==='Alt')){if(!e.repeat)modifier=e.key;return}
  modifier=null;
  let k=keyAliases[e.key] ?? (keyMap[e.key]&&e.key!=='y'?e.key:e.key.length===1?'text:'+e.key:null);
  if(!k)return;
  if(document.activeElement.matches('button:focus-visible')&&['Enter',' '].includes(e.key))return;
  e.preventDefault();hit(k);
});
let modifier=null;
// Pointer focus must not turn a later Enter into a repeat of the last click.
document.addEventListener('click',e=>{
  if(e.detail && e.target.closest('main button'))e.target.closest('button').blur();
},true);
addEventListener('keyup',e=>{if(modifier&&modifier===e.key){hit(keyAliases[e.key]);modifier=null}});
addEventListener('paste',e=>{
  if(!dlg.open){e.preventDefault();hit('text:'+e.clipboardData.getData('text').replace(/[\r\n]/g,'').slice(0,512))}
});
'''.encode('utf-8'),
    'icon.svg': r'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="4" y="1" width="24" height="30" rx="5" fill="#25262a"/><rect x="7" y="4" width="18" height="11" rx="1.5" fill="white"/><path d="M8 11Q10 5 13 9T18 10 24 7" stroke="#2065ee" stroke-width="1.8" fill="none"/><path d="M8 20h4m2 0h4m2 0h4M8 25h4m2 0h4m2 0h4" stroke="#fff" stroke-width="3"/></svg>
'''.encode('utf-8'),
    'index.html': r'''<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>TI-84 Plus CE · 圖形計算機</title>
<link rel="icon" href="icon.svg">
<link rel="stylesheet" href="style.css">
</head>
<body>
<main>
  <nav class="palette bar" aria-label="機身顏色">
    <button data-color="graphite" aria-label="石墨黑" style="--swatch:#33363c"></button>
    <button data-color="blue" aria-label="海洋藍" style="--swatch:#417cd3"></button>
    <button data-color="rose" aria-label="櫻花粉" style="--swatch:#eea8ba"></button>
    <button data-color="white" aria-label="珍珠白" style="--swatch:#f6f7f9"></button>
  </nav>
  <nav class="tools bar" aria-label="工具">
    <button id="history" aria-label="計算紀錄"><svg viewBox="0 0 24 24"><path d="M3.5 10a8.6 8.6 0 1 1 1.6 7M3.5 4.7V10h5.2M12 7.5V12l3 2"/></svg></button>
    <button id="keyboard" aria-label="鍵盤與操作說明"><svg viewBox="0 0 24 24"><rect x="1.5" y="5" width="21" height="14" rx="2.6"/><path d="M5 9h.1M8.5 9h.1M12 9h.1M15.5 9h.1M19 9h.1M5 12.3h.1M8.5 12.3h.1M12 12.3h.1M15.5 12.3h.1M19 12.3h.1M8.5 15.6h7"/></svg></button>
    <button id="sound" aria-label="按鍵音"><svg viewBox="0 0 24 24"><path d="M3 9h4l5-4.5v15L7 15H3z"/><path class="waves" d="M16 8.5a5 5 0 0 1 0 7M19 5.5a9.4 9.4 0 0 1 0 13"/><path class="mute" d="m16.5 10 5 5m0-5-5 5"/></svg></button>
    <span class="divider"></span>
    <button id="full" aria-label="全螢幕"><svg viewBox="0 0 24 24"><path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/></svg></button>
  </nav>
  <div class="stage">
    <section id="calculator" aria-label="TI-84 Plus CE">
      <div class="shell"></div>
      <div class="bezel">
        <div class="brand">
          <div class="ti">
            <svg viewBox="0 0 36 38" fill="currentColor" aria-hidden="true"><path d="M8 2h10v8l4.5 1.7 3-.5 5.4 1.8 1.5 8.5-7.4 5-3 4 1.1 5.5-6.1-2.8-4.5-8.4-3.2-.8-2.2 2.6L3 24 0 18h8z"/><path d="M11 12h3l1-4h3l-1 4h2l-.6 2.4h-2L15 20q-.7 2.6 1.8 1.8l-.5 2.3q-6 1.7-4.2-4.2l1.2-5.5h-2.8zM21.5 12h3l-3 12h-3zM22.4 7.5h3l-.7 3h-3z" fill="#151619"/></svg>
            <span>Texas Instruments</span>
          </div>
          <strong>TI-84 Plus CE</strong>
        </div>
        <div class="lcd-edge">
          <div id="lcd" lang="en">
            <div id="status"></div>
            <div id="screen" aria-live="polite"></div>
          </div>
        </div>
      </div>
      <div id="keys"></div>
      <div class="pad" aria-label="方向鍵">
        <div class="ring"></div>
        <button data-key="up" aria-label="上"></button>
        <button data-key="right" aria-label="右"></button>
        <button data-key="down" aria-label="下"></button>
        <button data-key="left" aria-label="左"></button>
        <button class="padcenter" data-key="enter" aria-label="確認"></button>
      </div>
    </section>
  </div>
</main>
<dialog aria-labelledby="dialogTitle">
  <header><h2 id="dialogTitle"></h2><button id="close" aria-label="關閉"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M6 18 18 6"/></svg></button></header>
  <div id="panel"></div>
</dialog>
<script defer src="hardware.js"></script>
<script defer src="ui.js"></script>
</body>
</html>
'''.encode('utf-8'),
    'noise.svg': r'''<svg xmlns="http://www.w3.org/2000/svg" width="160" height="160"><filter id="n"><feTurbulence type="fractalNoise" baseFrequency=".9" numOctaves="3" stitchTiles="stitch"/></filter><rect width="100%" height="100%" opacity=".052" filter="url(#n)"/></svg>
'''.encode('utf-8'),
    'style.css': r'''*{box-sizing:border-box}
:root{--ink:#242731;--paper:#e9edf1;--zoom:1}
body{margin:0;background:var(--paper);font:14px Arial,"Noto Sans TC",sans-serif;color:var(--ink);-webkit-tap-highlight-color:transparent}
main{min-height:100vh;min-height:100dvh;display:grid;place-items:center;position:relative;isolation:isolate;overflow:hidden;background:radial-gradient(ellipse at 42% 27%,#f6f8fb 0%,#ebeff4 58%,#e0e6ed)}
main:before{content:"";position:absolute;inset:0;z-index:-1;background-image:linear-gradient(#60749312 1px, transparent 1px),linear-gradient(90deg,#60749312 1px,transparent 1px);background-size:32px 32px;background-position:center}
button{padding:0;border:none;cursor:pointer;background:none;font:inherit;color:inherit;touch-action:manipulation;user-select:none;-webkit-user-select:none}
button:focus-visible{outline:3px solid #438dfd;outline-offset:2px}
.bar{z-index:4;position:absolute;top:26px;display:flex;align-items:center;padding:5px 7px;border-radius:24px;background:#ffffffd9;box-shadow:0 3px 10px #3544610d,0 1px 2px #3544611a,inset 0 0 0 1px white;gap:2px}
.tools{right:30px}
.bar button,#close{width:36px;height:36px;display:grid;place-items:center;border-radius:50%;position:relative;transition:background .15s,color .15s}
.bar svg,#close svg{width:21px;stroke:currentColor;stroke-width:1.85;stroke-linecap:round;stroke-linejoin:round;fill:none}
.bar button:active,#close:active{background:#d9dfe6}
.divider{height:18px;width:1px;background:#d7dce3;margin:0 4px}
#sound[aria-pressed=true] .mute,#sound[aria-pressed=false] .waves{display:none}
.palette{left:30px;padding-inline:11px;gap:4px}
.palette button{width:30px}
.palette button:before{content:"";width:22px;height:22px;border-radius:50%;background:linear-gradient(#fff2,transparent 50%,#0001),var(--swatch);box-shadow:inset 0 0 0 1px #13182121,0 1px 2px #0c162819;transition:transform .2s}
.palette button[aria-pressed=true]:before{outline:2px solid #373c44;outline-offset:2px}
@media(hover:hover){
 .tools button:hover,#close:hover{background:#e8edf4}
 .palette button:hover:before{transform:scale(1.1)}
 .bar button:hover:after{content:attr(aria-label);position:absolute;top:45px;white-space:nowrap;font-size:12px;background:#242930;color:white;border-radius:7px;padding:6px 10px;animation:tooltip .2s .35s both}
}
@keyframes tooltip{from{opacity:0;transform:translateY(-5px)}to{opacity:1}}
.stage{position:relative;width:calc(440px * var(--zoom));height:calc(844px * var(--zoom));user-select:none;-webkit-user-select:none}
#calculator{position:absolute;width:440px;height:844px;transform:scale(var(--zoom));transform-origin:top left;--case1:#393b40;--case2:#25262b;--case3:#1c1d21;--second:#72cbff;--alpha:#a5e975;--rim:#16171b;--well:#0d0e13;--shine:#ffffff20;--print:#fff}
#calculator[data-color=blue]{--case1:#2964b9;--case2:#104692;--case3:#0c3572;--second:#abe8ff;--alpha:#bdfb8b;--rim:#16316c;--well:#082350}
#calculator[data-color=rose]{--case1:#ffdae1;--case2:#efa8bb;--case3:#da849e;--second:#1d4b85;--alpha:#782256;--rim:#bd7088;--well:#b17483;--shine:#ffffff88}
#calculator[data-color=white]{--case1:#f9fafb;--case2:#e4e7eb;--case3:#ced1d8;--second:#115f9a;--alpha:#218033;--rim:#b1b7c1;--well:#9c9fa7;--shine:#ffffffaa}
.shell,.shell:before,.shell:after{position:absolute;inset:0;content:"";border-radius:37px 37px 49px 49px / 40px 40px 50px 50px}
.shell{background:var(--rim);box-shadow:0 2px 1px #15182370,2px 6px 7px #13192d4d,6px 17px 23px #1f293950,14px 29px 56px #16243735,-2px -1px 2px #fff,inset 0 -4px 4px #0005}
.shell:before{inset:1px 1px 6px;background:linear-gradient(90deg,#fff2,transparent 3%,transparent 97%,#0003),linear-gradient(130deg,var(--case1),var(--case2) 64%,var(--case3));box-shadow:inset 0 2px 1px #ffffff65,inset 1px 1px 4px #ffffff42,inset 0 -2px 3px #0008,inset -4px 0 3px #0003}
.shell:after{inset:6px 6px 12px;border-radius:32px 32px 43px 43px;box-shadow:inset 0 0 0 1.4px #0006,0 1px 0 var(--shine),0 -1px 0 #fff1,inset 1px 2px 3px var(--shine);background-image:url("noise.svg");background-size:160px}
.bezel{position:absolute;inset:11px 12px auto;height:293px;border-radius:28px 28px 12px 12px;background:linear-gradient(125deg,#24252a 0,#15161a 39%,#101114 72%,#17181c);box-shadow:0 1.5px 1px var(--shine),0 -1px 1px #000a,inset 0 0 1px 1px #0009,inset 0 2px 2px #ffffff21}
.brand{height:44px;display:flex;align-items:center;justify-content:space-between;padding:1px 25px 0 24px;color:#f4f4f5;text-shadow:0 1px 0 #000}
.brand strong{letter-spacing:-.6px;font:700 19px Arial,sans-serif}
.ti{display:flex;align-items:center;font:bold small-caps 16px "Times New Roman",serif;letter-spacing:-.35px}
.ti svg{width:25px;height:27px;margin-right:4px}
.lcd-edge{position:absolute;top:42px;left:34px;right:34px;bottom:9px;border-radius:6px;padding:5px;background:linear-gradient(#050507,#111215 50%,#38393d);box-shadow:0 0 2px 2px #07080a,inset 0 0 0 1px #010203}
#lcd{position:relative;background:#fcfdfb;color:#141721;border-radius:2px;overflow:hidden;width:100%;height:100%;font-family:"Liberation Mono","Courier New",monospace;font-size:19px;line-height:23px;font-weight:600;letter-spacing:-.65px;isolation:isolate}
#lcd:after{content:"";position:absolute;pointer-events:none;inset:0;box-shadow:inset 0 1px 5px #1623394a;background:repeating-linear-gradient(0deg,#284f8205 0 1px,transparent 1px 3px);z-index:8}
#lcd.off{background:#525856}
#lcd.off>*{visibility:hidden}
#status{height:24px;background:#e0e5eb;color:#202432;border-bottom:1px solid #a4adba;font-size:13.5px;letter-spacing:-.5px;display:flex;justify-content:space-between;align-items:center;padding:2px 8px 1px}
.battery{position:relative;width:22px;height:11px;display:block;border:1.6px solid currentColor;border-radius:1.5px;background:repeating-linear-gradient(90deg,#40ac48 0 4px,transparent 4px 5px);box-shadow:inset 0 0 0 1px #e1e5eb}
.battery:after{content:"";position:absolute;right:-3.6px;top:2px;height:5px;width:2px;background:currentColor}
#screen{height:208px;overflow:hidden;position:relative;white-space:pre-wrap;overflow-wrap:anywhere}
#keys{position:absolute;top:306px;left:22px;width:396px;display:grid;grid-template-columns:repeat(5,1fr);column-gap:11.5px;grid-template-rows:49px repeat(9,51px)}
.key{position:relative;padding:0 0 3px;display:flex;flex-direction:column;align-items:stretch;justify-content:flex-end;min-width:0;-webkit-touch-callout:none}
.legend{position:absolute;left:-4px;right:-4px;bottom:34px;height:15px;line-height:15px;display:flex;justify-content:center;gap:8px;font-size:11.5px;letter-spacing:-.12px;font-weight:600;color:var(--second);white-space:nowrap;text-shadow:0 .7px #0004}
.legend i{font-style:normal;color:var(--alpha)}
.key:has(.top) .legend{bottom:31px;font-size:11px;gap:4px}
.cap{height:29px;border-radius:7px 7px 10px 10px / 8px 8px 9px 9px;box-shadow:0 2px 0 2px var(--well),0 3.8px 1px 1.6px var(--shine),0 3px 3px #000b,0 0 1px 1.6px var(--well);position:relative;background:var(--base,#18191d)}
.face{position:absolute;inset:0 0 2.5px;display:grid;place-items:center;border-radius:inherit;font-family:Arial,sans-serif;font-weight:bold;letter-spacing:-.4px;color:#fafafa;font-size:14px;text-shadow:0 1px 1px #0009;background:linear-gradient(166deg,#ffffff0a,transparent 60%),linear-gradient(var(--key1,#474950),var(--key2,#33353b));box-shadow:inset 0 1.2px 1px #ffffff42,inset 0 -1px 1.5px #0004,inset .8px 0 1px #ffffff21,0 1px 1px #0006;transition:transform .065s,filter .09s}
.top{height:26px;border-radius:8px / 10px;--key1:#5e6066;--key2:#4a4c51;--base:#262729}
.top .face{font-size:13px}
.top .face span{transform:scaleX(.94)}
.cap.blue{--key1:#52bafa;--key2:#1d94e3;--base:#0d5897}
.cap.green{--key1:#a2df66;--key2:#74bf42;--base:#3c7a22}
.cap.green .face,.cap.blue .face{color:#071b21;text-shadow:0 .5px #fff6;font-size:14.5px}
.cap.blue .face{font-size:17px}
.cap.num{--key1:#ffffff;--key2:#e7e9e9;--base:#a1a3a8}
.cap.num .face{color:#1a1b1f;font:bold 23px Arial;text-shadow:0 1px #fff}
.cap.op{--key1:#75777e;--key2:#585a61;--base:#35363c}
.cap.op .face{font-size:23px;line-height:23px}
.cap.op.enter .face{font-size:15px}
.cap.big .face{font-size:18px}
.cap.wide .face{font-size:13px}
.cap.on{margin-inline:4px;border-radius:16px}
.cap.dim .face{font-size:16px}
.cap.small .face{font-size:17px;letter-spacing:1px}
@media(hover:hover){.key:hover .face{filter:brightness(1.13)}.num:hover .face{filter:brightness(.94)}}
.key:active .face,.key.pushed .face,.key.latched .face{transform:translateY(2.2px);filter:brightness(.85)}
.pad{position:absolute;top:363px;right:29px;width:149px;height:100px;border-radius:50%;background:linear-gradient(#16171a,#06070a);box-shadow:0 -1px 1px #000,0 1px 1px var(--shine),0 2px 2px #0006;isolation:isolate}
.ring{position:absolute;inset:4px 4px 7px;border-radius:50%;background:radial-gradient(ellipse closest-side,#27282c 36%,transparent 46%),conic-gradient(from 0deg,#585b61,#484b51 13%,#3c3f46 27%,#4b4e55 44%,#50535a 53%,#474a51 68%,#505259 87%,#585b61);box-shadow:inset .3px 1.4px 1.5px #ffffff73,inset 0 -2px 2px #1c1c20,0 2px 0 #27282c,0 3px 3px #000;overflow:hidden}
.ring:before,.ring:after{content:"";position:absolute;width:170px;height:1.5px;background:#191b20;box-shadow:0 .7px #ffffff42;top:50%;left:50%;transform:translate(-50%,-50%) rotate(34deg)}
.ring:after{transform:translate(-50%,-50%) rotate(-34deg)}
.pad button{position:absolute;width:42%;height:32%;left:29%;display:grid;place-items:center;border-radius:50%}
.pad button:not(.padcenter):after{content:"";border:8px solid transparent;border-width:0 8px 10px;border-bottom-color:#e3e4e8;filter:drop-shadow(0 1px 1px #0007)}
.pad [data-key=up]{top:2%}
.pad [data-key=down]{bottom:5%;transform:rotate(180deg)}
.pad [data-key=left],.pad [data-key=right]{width:40%;height:45%;top:26%;left:-5%;transform:rotate(-90deg)}
.pad [data-key=right]{left:auto;right:-5%;transform:rotate(90deg)}
.pad button.padcenter{background:radial-gradient(ellipse at 50% 75%,#35373c,#202126);height:39%;top:29%;width:38%;left:31%;border:2px solid #17181c;box-shadow:0 1px 1px #ffffff4f,inset 0 2px 4px #000b}
.pad button:active,.pad button.pushed{background-color:#0004;filter:brightness(.7)}
@media(max-width:810px),(max-aspect-ratio:9/10){
 main{padding-top:61px}
 .bar{top:max(11px,env(safe-area-inset-top));padding:3px 5px;gap:1px}
 .palette{left:12px;padding-inline:7px}
 .palette button{width:28px}
 .palette button:before{width:19px;height:19px}
 .tools{right:12px}.tools button{width:33px}
}
@media(max-width:340px){.tools button{width:29px}.palette button{width:25px}.divider{margin:0 2px}}
:fullscreen main,.focused main{padding-top:0}
:fullscreen .bar,.focused .bar{display:none}
:fullscreen .tools,.focused .tools{display:flex}
:fullscreen .tools>*:not(#full),.focused .tools>*:not(#full){display:none}
dialog{padding:22px 24px 24px;border:none;width:min(400px,94vw);max-height:85dvh;color:var(--ink);border-radius:22px;box-shadow:0 18px 80px #10182735;overscroll-behavior:contain}
dialog::backdrop{background:#11162742;backdrop-filter:blur(4px)}
dialog header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:15px}
h2{font-size:19px;margin:0}#close{background:#f0f3f6;width:30px;height:30px}
#panel{line-height:1.65}
#panel p{color:#555d69;margin:8px 0 16px}
#panel .line{padding:9px 0;display:flex;align-items:center;justify-content:space-between;gap:14px;border-bottom:1px solid #e7ecf3}
kbd{font:600 13px monospace;background:#eff2f6;border:1px solid #dee4ec;border-bottom-width:2px;border-radius:6px;padding:3px 6px}
#panel .past{display:block;width:100%;text-align:left;border-bottom:1px solid #ddd;padding:10px 5px;overflow-wrap:anywhere;font:16px/1.6 monospace}
.past:hover{background:#edf4ff}.past b{display:block;text-align:right;color:#275bca}
#panel .action{background:#242933;color:white;border-radius:10px;padding:9px 16px;margin-top:16px}
#panel textarea,#panel input{padding:9px 10px;border:1px solid #bfc7d3;border-radius:8px;width:100%;font:16px monospace}
#panel textarea{margin-top:12px;resize:vertical;height:210px}
#panel .danger{color:#bc3338;margin-left:24px}
@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
.tape{padding:1px 6px 0;position:relative}
.answer{text-align:right;border-bottom:1px dotted #b5becb}
.cursor{display:inline-block;min-width:10px;background:#191c28;color:white;animation:blink 1.1s steps(1) infinite}
@keyframes blink{60%{background:transparent;color:inherit}}
.lcd-head{background:#dce5fa;color:#12275a;padding:1px 6px;border-bottom:1px solid #97a7c3;line-height:25px}
.lcd-row{padding:0 5px;max-width:100%;white-space:pre;overflow:hidden;height:25px;line-height:25px}
.lcd-row[data-row],[data-tab],[data-col]{cursor:pointer}
.current{background:#e6effe}
.sel{color:white;background:#203362}
.mode{font-size:18px}
.mode .lcd-row{height:23px;line-height:23px}
.focus{box-shadow:inset 0 -2px #145af3;outline:1px solid #145af3}
.error .lcd-head{color:white;background:#b82b32;margin-bottom:6px}
#screen.graph{touch-action:none;cursor:crosshair}
.graph svg{display:block}
.readout{position:absolute;left:2px;right:2px;bottom:0;font-size:17px;line-height:22px;padding:0 3px;background:#fffffff2;white-space:nowrap}
.readout.topline{bottom:auto;top:0;overflow:hidden}
.cells{display:grid;grid-template-columns:repeat(3,1fr);font-size:17px;text-align:center}
.cell{white-space:nowrap;overflow:hidden;line-height:24px;height:25px;border-right:1px solid #697486;border-bottom:1px solid #ced6df}
.cell.h{background:#dae4fa;color:#10295e}
.cell.sel{background:#152c61;color:white}
.sheetfoot{padding:0 4px;white-space:nowrap;overflow:hidden;line-height:29px;font-size:17px}
#screen.table .cell{line-height:25px;height:26px}
#screen.table .cell:nth-child(3n+1){background:#e7ecf7;color:#192641}
#screen.table .cell.h{background:#cbd9f4}
[data-tab]:hover,.lcd-row[data-row]:hover{background:#c1d2f440}
'''.encode('utf-8'),
    'ui.js': r''''use strict';
// Persistent calculator memory. UI focus, pending keystrokes and cursors are transient.
const display = $('#screen'), lcd = $('#lcd');
const colors = ['#145af3','#e63543','#17925c','#ab32be','#e57a00','#009bb2','#752bdf','#912c41','#444','#1a8eed'];
const defaults = () => ({
  options:{style:'NORMAL',places:-1,deg:false,complex:'REAL'}, kind:'FUNC',
  hidden:{},grid:true,axes:true,labels:true,dots:false,plot:0,
  vars:{ANS:0},history:[],programs:{},table:[-3,1],
  window:[-7,7,1,-4.25,4.25,1],param:[0,2*Math.PI,Math.PI/120],
  funcs:{FUNC:['2sin(X)','0.25X²−3',...Array(8).fill('')],PAR:['3cos(T)','2sin(T)',...Array(10).fill('')],
    POL:['3cos(3θ)',...Array(5).fill('')],SEQ:['n²','','']}
});
let mem = storage.read('memory3',defaults());
let tapeCount=0;
let tableMarkup='',view='graph', second=false, alpha=0, insertMode=true, error='', menu=null;
let entry='',position=0, recall=0, row=0, col=0, buffer='', edit=false, form=null, info=null;
let graphData=[], trace=null, tableStart=0, tablePage=0, matrix='', drawing=[];
const digits='₁₂₃₄₅₆₇₈₉₀', matrices=Array.from('ABCDEFGHIJ',c=>'['+c+']');
const names=()=>({FUNC:'X',POL:'θ',PAR:'T',SEQ:'n'})[mem.kind];
const expressions=()=>mem.funcs[mem.kind];
const curveKey=i=>mem.kind+(mem.kind==='PAR'?i>>1:i);
const hidden=i=>!!mem.hidden?.[curveKey(i)];
const label=i=>({FUNC:'Y'+digits[i],PAR:(i%2?'Y':'X')+digits[i>>1]+'T',POL:'r'+digits[i],SEQ:'uvw'[i]+'(n)'})[mem.kind];
const curveColor=i=>colors[mem.kind==='PAR'?i>>1:i];
const short=(x,n=7)=>x==null?'undef':(Math.abs(x)<1e-12?'0':String(+x.toPrecision(n))).replace('-','−');
const clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const wrap=(x,n)=>(x+n)%n;
const fail=message=>{throw Error(message)};
const save=()=>storage.write('memory3',mem);
async function api(op,params={}){
  let data;
  try {
    const response=await fetch('api',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({op,options:mem.options,vars:mem.vars,functions:mem.funcs.FUNC,...params})});
    data=await response.json();
  } catch { fail('CONNECTION') }
  if(data.error)fail(data.error);
  return data;
}
async function number(expr){
  const r=await api('eval',{expr});
  if(!Number.isFinite(r.value))fail('DATA TYPE');
  return r.value;
}
function status(){
  const o=mem.options;
  lcd.classList.toggle('off',view==='off');
  $('[data-key="2nd"]').classList.toggle('latched',second);
  $('[data-key="alpha"]').classList.toggle('latched',!!alpha);
  const fields=[o.style, o.places<0?'FLOAT':'FIX '+o.places,mem.kind==='FUNC'?'AUTO':mem.kind,o.complex,
    o.deg?'DEGREE':'RADIAN',second?'2nd':alpha===2?'A-LOCK':alpha?'ALPHA':insertMode?'MP':'OVR'];
  $('#status').innerHTML=fields.map(s=>'<span>'+esc(s)+'</span>').join('')+'<b class="battery"></b>';
}
const mark=(s,on)=>'<span class="'+(on?'sel':'')+'">'+s+'</span>';
const head=s=>'<div class="lcd-head">'+esc(s)+'</div>';
const line=(s,i,sel)=>'<div class="lcd-row '+(sel?'current':'')+'" data-row="'+i+'">'+s+'</div>';
function cursor(s,pos=position){
  return esc(s.slice(0,pos))+'<span class="cursor">'+esc(s[pos]||' ')+'</span>'+esc(s.slice(pos+1));
}
function inputLine(s,prefix='',max=24){
  let start=Math.max(0,position-max+1);
  return esc(prefix)+(start?'‹':'')+cursor(s.slice(start,start+max),position-start);
}
function home(s=''){
  view='home';menu=null;trace=null;recall=0;entry=s;position=s.length;
}
function render(){
  status();
  display.className=view;
  if(view==='off'){display.innerHTML='';return}
  if(error){
    display.className='error';
    display.innerHTML=head('ERR:'+error)+line('1:Quit',0,true)+line('2:Goto',1,false)+
      (error==='CONNECTION'?'<br>Check Python server.':'');return;
  }
  if(menu){
    display.className='menu';
    const tabs=menu.tabs, start=Math.max(0,menu.index-6);
    display.innerHTML='<div class="lcd-head">'+tabs.map(([name],i)=>'<span data-tab="'+i+'">'+mark(esc(name),i===menu.tab)+'</span>').join(' ')+'</div>'+
      tabs[menu.tab][1].slice(start,start+7).map(([s],i)=>line(mark((start+i+1)+':',start+i===menu.index)+esc(s),i+start,i+start===menu.index)).join('');
    return;
  }
  if(view==='home'){
    display.innerHTML='<div class="tape">'+mem.history.slice(Math.max(0,mem.history.length-Math.min(tapeCount,5))).map(({expr,text})=>'<div>'+esc(expr)+'</div><div class="answer">'+esc(text)+'</div>').join('')+
      '<div id="entry">'+cursor(entry)+'</div></div>';
    const caret=$('.cursor');
    display.scrollTop=display.scrollHeight;
    if(caret.offsetTop<display.scrollTop)display.scrollTop=caret.offsetTop;
  } else if(view==='y'){
    const start=Math.max(0,row-6);
    display.innerHTML=head('Plot1'+(mem.plot?' On':' Off')+'     '+mem.kind+'     '+names())+
      expressions().slice(start,start+7).map((s,j)=>{
        const i=start+j;
        return line('<span data-curve="'+i+'" title="Show / hide" style="color:'+(hidden(i)?'#777':curveColor(i))+'">'+(hidden(i)?'┄':'━')+label(i)+(hidden(i)?' ':'=')+'</span>'+(i===row?inputLine(s,'',22):esc(s)),i,i===row);
      }).join('');
  } else if(view==='form'){
    const start=Math.max(0,row-6);
    display.innerHTML=head(form.title)+form.labels.slice(start,start+7).map((s,j)=>{
      const i=start+j;
      return line(esc(s)+'='+(row===i&&edit?inputLine(buffer,'',19):mark(short(form.values[i],10),i===row)),i,i===row);
    }).join('');
  } else if(view==='mode'){
    display.innerHTML=choices().map(([items,selected],i)=>line(items.map((s,j)=>
      '<span data-choice="'+j+'" class="'+(i===row&&j===col?'focus':'')+'">'+mark(esc(s),j===selected)+'</span>').join(' '),i,i===row)).join('');
  } else if(view==='graph')drawGraph();
  else if(view==='table')display.innerHTML=tableMarkup;
  else if(view==='info'){
    display.innerHTML=head(info.title)+info.lines.slice(row,row+7).map(s=>'<div class="lcd-row">'+esc(s)+'</div>').join('');
  } else if(view==='lists'||view==='matrix')drawSheet();
}
function input(s){
  if(view==='y'){
    expressions()[row]=s;
    if(mem.hidden)delete mem.hidden[curveKey(row)];
  }
  else if(view==='home')entry=s;
  else {buffer=s;edit=true}
}
function getInput(){
  return view==='y'?expressions()[row]:view==='home'?entry:buffer;
}
function type(s){
  if(!['y','home','form','lists','matrix'].includes(view))home();
  if(view==='home'&&!entry&&(['+','×','÷','^','²','³','⁻¹','!','►Frac','►Dec','→'].includes(s)||s==='−'&&tapeCount)&&mem.history.length)s='Ans'+s;
  const old=getInput();
  if(old.length+s.length>512)fail('MEMORY');
  input(old.slice(0,position)+s+old.slice(position+(insertMode?0:1)));
  position+=s.length;recall=0;
}
function recallEntry(direction){
  recall=clamp(recall+direction,0,mem.history.length);
  entry=recall?mem.history.at(-recall).expr:'';
  position=entry.length;
}
async function evaluateEntry(){
  const expr=entry.trim()||mem.history.at(-1)?.expr;
  if(!expr)return;
  const result=await api('eval',{expr});
  mem.vars.ANS=result.value;
  if(result.store)mem.vars[result.store]=result.value;
  tapeCount++;
  mem.history.push({expr,text:result.text});
  mem.history=mem.history.slice(-100);
  home();
}
function showInfo(title,lines){
  info={title,lines};view='info';row=0;
}
function choices(){
  const o=mem.options;
  return [
    [['NORMAL','SCI','ENG'],['NORMAL','SCI','ENG'].indexOf(o.style),v=>o.style=v],
    [['FLOAT',...'0123456789'],o.places+1,(_,i)=>o.places=i-1],
    [['RADIAN','DEGREE'],+o.deg,(_,i)=>o.deg=!!i],
    [['FUNC','PAR','POL','SEQ'],['FUNC','PAR','POL','SEQ'].indexOf(mem.kind),v=>mem.kind=v],
    [['CONNECTED','DOT'],+mem.dots,(_,i)=>mem.dots=!!i],
    [['REAL','a+bi','re^θi'],['REAL','a+bi','re^θi'].indexOf(o.complex),v=>o.complex=v],
    [['GRID OFF','GRID ON'],+mem.grid,(_,i)=>mem.grid=!!i],
    [['AXES OFF','AXES ON'],+mem.axes,(_,i)=>mem.axes=!!i],
    [['LABEL OFF','LABEL ON'],+mem.labels,(_,i)=>mem.labels=!!i]
  ];
}
function openMode(i=0){view='mode';row=i;col=choices()[row][1]}
function setChoice(){
  const [items,,apply]=choices()[row];apply(items[col],col);
}
function openForm(title,labels,values,apply,done){
  form={title,labels,values:[...values],apply,done};view='form';row=0;resetBuffer();
}
function resetBuffer(){buffer='';edit=false;position=0}
async function commitForm(){
  if(edit&&buffer){
    form.values[row]=await number(buffer);
    if(!form.done)form.apply(form.values);
  }
  resetBuffer();
}
function windowForm(){
  const extra=['PAR','POL'].includes(mem.kind);
  const param=names();
  openForm('WINDOW',['Xmin','Xmax','Xscl','Ymin','Ymax','Yscl',...(extra?[param+'min',param+'max',param+'step']:[])],
    [...mem.window,...(extra?mem.param:[])],v=>{
      mem.window=v.slice(0,6);
      if(extra)mem.param=v.slice(6);
    });
}
function openMenu(...tabs){menu={tabs,index:0,tab:0}}
const tokens=(...values)=>values.map(value=>Array.isArray(value)?value:[value,()=>type(value)]);
const tokenTab=(name,...values)=>[name,tokens(...values)];
function selectTab(i){
  menu.tab=wrap(i,menu.tabs.length);menu.index=0;
}
async function selectItem(i){
  const action=menu.tabs[menu.tab][1][i]?.[1];
  if(!action)return;
  menu=null;await action();
}
function moveMenu(k){
  if(k==='clear'||k==='back')menu=null;
  else if(k==='left'||k==='right')selectTab(menu.tab+(k==='left'?-1:1));
  else if(k==='up'||k==='down')menu.index=wrap(menu.index+(k==='up'?-1:1),menu.tabs[menu.tab][1].length);
  else if(k==='enter')return selectItem(menu.index);
  else if(/^[1-9]$/.test(k))return selectItem(+k-1);
}

// A curve is one expression, or an X(T),Y(T) pair. Preserve its original Y= slot.
function curves(){
  const list=[],step=mem.kind==='PAR'?2:1;
  for(let i=0;i<expressions().length;i+=step){
    const pair=expressions().slice(i,i+step);
    if(!hidden(i)&&pair.every(s=>s.trim()))list.push({i,pair,color:curveColor(i)});
  }
  return list;
}
const width=338,height=208;
const px=x=>(x-mem.window[0])*width/(mem.window[1]-mem.window[0]);
const py=y=>(mem.window[4]-y)*height/(mem.window[4]-mem.window[3]);
const xVal=p=>mem.window[0]+(mem.window[1]-mem.window[0])*p/width;
const yVal=p=>mem.window[4]-(mem.window[4]-mem.window[3])*p/height;
function checkWindow(){
  const [l,r,dx,b,t,dy]=mem.window;
  if(l>=r||b>=t||dx<0||dy<0)fail('WINDOW RANGE');
}
async function graph(shouldTrace=false){
  checkWindow();
  const [l,r]=mem.window,items=curves();
  let range=[l,r],steps=506;
  if(mem.kind==='SEQ'){
    range=[Math.ceil(l),Math.floor(r)];steps=range[1]-range[0];
  } else if(mem.kind!=='FUNC'){
    const [a,b,h]=mem.param;
    if(h<=0||a>=b)fail('WINDOW RANGE');
    range=[a,b];steps=Math.min(1100,Math.ceil((b-a)/h));
  }
  if(steps<0||steps>1100)fail('WINDOW RANGE');
  const {points}=await api('graph',{range,steps,kind:mem.kind,curves:items.map(c=>c.pair)});
  graphData=items.map((c,i)=>({...c,points:points[i]}));
  view='graph';trace=null;
  if(shouldTrace&&graphData.length){
    trace={id:0,index:steps>>1,buffer:''};
    updateTrace();
  }
}
function updateTrace(){
  const curve=graphData[trace.id];
  trace.point=curve.points[trace.index];
  trace.title=label(curve.i)+'='+curve.pair.join(', ');
  trace.result='';
  if(trace.point)[mem.vars.X,mem.vars.Y]=trace.point;
}
function svgGrid(){
  const [l,r,dx,b,t,dy]=mem.window,ox=px(0),oy=py(0);
  let grid='',ticks='',text='';
  function lines(start,end,step,vertical){
    if(!step)return;
    const count=(end-start)/step;
    if(count>80)step*=Math.ceil(count/20);
    const gap=Math.ceil((end-start)/step/(vertical?8:5));
    const first=Math.ceil(start/step);
    for(let j=0;j<85;j++){
      const k=first+j,v=k*step;
      if(v>end)break;
      const p=+(vertical?px(v):py(v)).toFixed(2);
      if(!k)continue;
      grid+=vertical?'M'+p+' 0V208':'M0 '+p+'H338';
      ticks+=vertical?'M'+p+' '+(oy-3)+'v6':'M'+(ox-3)+' '+p+'h6';
      if(k%gap||!mem.labels)continue;
      if(vertical&&p>12&&p<width-12&&oy<height-13&&oy>0)
        text+='<text x="'+p+'" y="'+(oy+15)+'" text-anchor="middle">'+short(v,3)+'</text>';
      if(!vertical&&p>11&&p<height-8&&ox>20&&ox<width)
        text+='<text x="'+(ox-6)+'" y="'+(p+4)+'" text-anchor="end">'+short(v,3)+'</text>';
    }
  }
  lines(l,r,dx,true);lines(b,t,dy,false);
  let s=mem.grid?'<path stroke="#d6dee9" stroke-width=".9" d="'+grid+'"/>':'';
  if(mem.axes){
    s+='<path fill="none" stroke="#262d39" stroke-width="1.25" d="M0 '+oy+'h338M'+ox+' 0v208'+ticks+'"/>'+
      '<path fill="#262d39" d="M337 '+oy+'l-7 -3v6zM'+ox+' 1l-3 7h6z"/>';
    if(mem.labels)s+='<g font-size="12.5" font-family="Arial" font-weight="500" fill="#303847">'+text+
      '<text x="325" y="'+(oy-7)+'">x</text><text x="'+(ox+7)+'" y="12">y</text></g>';
  }
  return s;
}
function svgCurve(points,color,dots=false){
  let d='',last=null;
  for(const point of points){
    if(!point){last=null;continue}
    const x=+px(point[0]).toFixed(2),y=+py(point[1]).toFixed(2);
    if(Math.abs(x)>1e6||Math.abs(y)>1e6){last=null;continue}
    const jump=last&&Math.abs(last.y-y)>height*1.5&&Math.abs(x-last.x)<3;
    if(dots)d+='M'+x+' '+y+'h.1';
    else d+=(!last||jump?'M':'L')+x+' '+y;
    last={x,y};
  }
  return '<path fill="none" stroke="'+color+'" stroke-linecap="round" stroke-linejoin="round" stroke-width="'+(dots?3.7:2.7)+'" d="'+d+'"/>';
}
function drawGraph(){
  let svg=svgGrid(),overlay='';
  for(const c of graphData)svg+=svgCurve(c.points,c.color,mem.dots||mem.kind==='SEQ');
  if(mem.plot&&mem.vars.L1&&mem.vars.L2){
    const p=mem.vars.L1.slice(0,mem.vars.L2.length).map((x,i)=>[x,mem.vars.L2[i]]);
    if(mem.plot===2)svg+=svgCurve(p,'#841ba3');
    svg+=svgCurve(p,'#841ba3',true);
  }
  for(const item of drawing)svg+=svgCurve(item,'#222831',item.length===1);
  if(trace){
    if(trace.point){
      let [x,y]=trace.point;
      svg+='<g stroke="#171b24" stroke-width="1.5" transform="translate('+px(x)+' '+py(y)+')"><circle fill="white" r="4"/><path d="M-8 0h16M0 -8v16"/></g>';
    }
    let result=trace.result||(trace.point?'X='+short(trace.point[0],8)+'  Y='+short(trace.point[1],8):'Y=undefined');
    overlay='<div class="readout topline" style="color:'+graphData[trace.id].color+'">'+esc(trace.title)+'</div>'+
      '<div class="readout">'+(trace.buffer?'X='+cursor(trace.buffer,trace.buffer.length):esc(result))+'</div>';
  }
  display.innerHTML='<svg viewBox="0 0 338 208" width="338" height="208" role="img" aria-label="'+esc(graphData.map(c=>label(c.i)+'='+c.pair.join(',')).join('  ')||'Graph')+'">'+svg+'</svg>'+overlay;
}
function scaleWindow(scale,x=xVal(width/2),y=yVal(height/2)){
  const w=mem.window;
  for(const i of [0,1,3,4]){
    const c=i<2?x:y;w[i]=c+(w[i]-c)*scale;
  }
}
async function zoom(option){
  const w=mem.window;
  switch(option){
    case 'ZStandard':mem.window=[-10,10,1,-10,10,1];break;
    case 'ZDecimal':mem.window=[-6.76,6.76,1,-4.16,4.16,1];break;
    case 'Zoom In':scaleWindow(.5);break;
    case 'Zoom Out':scaleWindow(2);break;
    case 'ZSquare':{
      const mid=(w[3]+w[4])/2,dy=(w[1]-w[0])*height/width/2;
      w[3]=mid-dy;w[4]=mid+dy;break;
    }
    case 'ZTrig':mem.window=mem.options.deg?[-360,360,90,-4,4,1]:[-2*Math.PI,2*Math.PI,Math.PI/2,-4,4,1];break;
    case 'ZoomFit':{
      await graph();
      const ys=graphData.flatMap(c=>c.points.filter(Boolean).map(p=>p[1]));
      if(!ys.length)fail('NO DATA');
      const min=Math.min(...ys),max=Math.max(...ys),pad=(max-min)/10||1;
      w[3]=min-pad;w[4]=max+pad;w[5]=Math.max(pad,1e-6);return;
    }
    case 'ZoomStat':{
      if(!mem.vars.L1?.length||!mem.vars.L2?.length)fail('NO DATA');
      const fit=arr=>{let a=Math.min(...arr),b=Math.max(...arr),p=(b-a)/8||1;return [a-p,b+p,p]};
      mem.window=[...fit(mem.vars.L1),...fit(mem.vars.L2)];mem.plot=1;break;
    }
    case 'ZoomBox':
      return openForm('ZOOM BOX',['Xmin','Xmax','Ymin','Ymax'],[w[0],w[1],w[3],w[4]],v=>{
        [w[0],w[1],w[3],w[4]]=v;
      },()=>graph());
    default:mem.window=defaults().window;
  }
  await graph();
}
function calcForm(what){
  const items=curves(),x=trace?.point?.[0]??0,i=trace?.id||0;
  if(!items.length||mem.kind!=='FUNC')fail('INVALID');
  const indices=[items[i].i+1],labels=['Y#'];
  if(what==='intersect'){
    if(items.length<2)fail('NO DATA');
    indices.push(items[(i+1)%items.length].i+1);labels.push('Other Y#');
  }
  const n=indices.length,hasBounds=!['dy/dx','value'].includes(what);
  if(hasBounds){indices.push(mem.window[0],mem.window[1]);labels.push('Left','Right')}
  if(!hasBounds||['zero','intersect'].includes(what)){indices.push(x);labels.push(hasBounds?'Guess':'X')}
  openForm('CALC: '+what,labels,indices,()=>{},async v=>{
    const funcs=v.slice(0,n).map(k=>mem.funcs.FUNC[k-1]);
    if(!funcs.every(Boolean)||v.slice(0,n).some(k=>hidden(k-1)))fail('UNDEFINED');
    const response=await api('analyze',{what,expressions:funcs,x:v.at(-1),bounds:hasBounds?v.slice(n,n+2):[-1,1]});
    await graph(true);
    trace.id=graphData.findIndex(c=>c.i===v[0]-1);
    trace.title=what+'  '+label(v[0]-1);
    trace.point=response.point;
    if(response.point){
      [mem.vars.X,mem.vars.Y]=response.point;
      trace.index=clamp(Math.round(px(response.point[0])/width*506),0,506);
    }else trace.result=what+'='+response.result;
  });
}
async function table(){
  const items=curves(),step=mem.table[1];
  if(!step)fail('DOMAIN');
  if(!items.length)fail('NO DATA');
  const slots=mem.kind==='PAR'?1:2;
  const selected=items.slice(tablePage,tablePage+slots);
  const data=await api('graph',{range:[tableStart,tableStart+step*6],steps:6,kind:mem.kind==='POL'?'FUNC':mem.kind,
    curves:selected.map(c=>c.pair.map(s=>mem.kind==='POL'?s.replace(/[θΘ]/g,'X'):s))});
  const cell=(v,h=false)=>'<div class="cell'+(h?' h':'')+'">'+esc(v)+'</div>';
  const labels=mem.kind==='PAR'?[label(selected[0].i),label(selected[0].i+1)]:selected.map(c=>label(c.i));
  let html=cell(names(),true)+cell(labels[0],true)+cell(labels[1]||'',true);
  for(let i=0;i<7;i++){
    let values=mem.kind==='PAR'?data.points[0][i]||[null,null]:data.points.map(p=>p[i]?.[1]);
    html+=cell(short(tableStart+step*i))+cell(short(values[0]))+cell(labels[1]?short(values[1]):'');
  }
  view='table';tableMarkup='<div class="cells">'+html+'</div>';
}
async function traceKey(k,s){
  if(!trace)return false;
  if(k==='clear'){trace=null;return true}
  if(k==='up'||k==='down')trace.id=wrap(trace.id+(k==='up'?-1:1),graphData.length);
  else if(k==='left'||k==='right'){
    const max=graphData[trace.id].points.length-1;
    trace.index=clamp(trace.index+(k==='left'?-1:1)*Math.max(1,Math.round(max/126)),0,max);
  }else if(k==='back'||k==='del'){trace.buffer=trace.buffer.slice(0,-1);return true}
  else if(k==='enter'&&trace.buffer){
    const x=await number(trace.buffer);
    const {points}=await api('graph',{kind:mem.kind,range:[x,x],steps:0,curves:[graphData[trace.id].pair]});
    trace.point=points[0][0];trace.buffer='';trace.result='';
    if(trace.point)[mem.vars.X,mem.vars.Y]=trace.point;
    if(mem.kind==='FUNC')trace.index=clamp(Math.round(px(x)/width*506),0,506);
    return true;
  }else if(s&&/^[\d.−π()+÷×-]+$/.test(s)){trace.buffer+=s;return true}
  else return false;
  trace.buffer='';updateTrace();return true;
}

// List and matrix editors share navigation and cell input.
const sheetWidth=()=>view==='lists'?6:mem.vars[matrix][0].length;
const sheetRows=()=>view==='lists'?Math.min(999,(mem.vars['L'+(col+1)]||[]).length+1):mem.vars[matrix].length;
const sheetValue=(i,j)=>view==='lists'?mem.vars['L'+(j+1)]?.[i]:mem.vars[matrix][i]?.[j];
function drawSheet(){
  const start=Math.max(0,row-5),left=Math.max(0,col-2),lists=view==='lists';
  let html='';
  for(let j=left;j<left+3;j++)html+='<div class="cell h">'+(j<sheetWidth()?(lists?'L'+digits[j]:matrix+' '+(j+1)):'')+'</div>';
  for(let i=start;i<start+6;i++)for(let j=left;j<left+3;j++){
    const value=sheetValue(i,j);
    html+='<div class="cell '+(i===row&&j===col?'sel':'')+'" data-row="'+i+'" data-col="'+j+'">'+
      (value!=null?short(value):lists&&i===(mem.vars['L'+(j+1)]||[]).length?'----':'')+'</div>';
  }
  const prefix=(lists?'L'+digits[col]+'('+(row+1):matrix+'('+(row+1)+','+(col+1))+')=';
  display.innerHTML='<div class="cells">'+html+'</div><div class="sheetfoot">'+
    (edit?inputLine(buffer,prefix,20):prefix+(sheetValue(row,col)??''))+'</div>';
}
function sheet(name){
  matrix=name;view=name?'matrix':'lists';row=0;col=0;resetBuffer();
}
function matrixSize(name){
  const m=mem.vars[name]||[[0,0],[0,0]];
  openForm('MATRIX '+name,['Rows','Columns'],[m.length,m[0].length],([r,c])=>{
    if(![r,c].every(v=>v>=1&&v<=10&&Number.isInteger(v)))fail('INVALID DIM');
    mem.vars[name]=Array.from({length:r},(_,i)=>Array.from({length:c},(_,j)=>m[i]?.[j]||0));
  },()=>sheet(name));
}
async function commitCell(){
  if(edit&&buffer){
    const value=await number(buffer);
    if(view==='lists')(mem.vars['L'+(col+1)]??=[])[row]=value;
    else mem.vars[matrix][row][col]=value;
  }
  resetBuffer();
}
async function sheetKey(k){
  if(k==='clear'&&!edit){home();return true}
  if(k==='del'&&!edit){
    if(view==='lists')mem.vars['L'+(col+1)]?.splice(row,1);
    else mem.vars[matrix][row][col]=0;
    return true;
  }
  if(!['up','down','left','right','enter'].includes(k))return false;
  await commitCell();
  if(k==='enter'&&view==='matrix'){
    col=wrap(col+1,sheetWidth());if(!col)row++;
  }else if(k==='left'||k==='right')col=clamp(col+(k==='left'?-1:1),0,sheetWidth()-1);
  else row+=k==='up'?-1:1;
  row=clamp(row,0,sheetRows()-1);
  return true;
}
async function statistics(kind){
  if(!mem.vars.L1?.length)fail('NO DATA');
  const r=await api('stats',{kind});showInfo(kind,r.results);
}
function programs(){
  const keys=Object.keys(mem.programs);
  openMenu(['EXEC',keys.length?keys.map(n=>[n,()=>run(n)]):[['New…',()=>programEditor()]]],
    ['EDIT',[...keys.map(n=>[n,()=>programEditor(n)]),['New…',()=>programEditor()]]]);
}
async function run(name){
  const r=await api('program',{program:mem.programs[name]});
  Object.assign(mem.vars,r.vars,{ANS:r.ans});
  showInfo('prgm'+name,[...r.output,'Done']);
}
function programEditor(name=''){
  dialog('TI-BASIC 程式','<input maxlength="8" id="programName" placeholder="程式名稱，例如 AREA" value="'+esc(name)+'">'+
    '<textarea id="source" spellcheck="false" placeholder="3→R&#10;Disp πR²">'+esc(mem.programs[name]||'')+'</textarea>'+
    '<p>每行一個指令。支援算式、→、Disp、If、Then、Else、For、While、Repeat、End、Lbl、Goto、ClrHome 和 Stop。</p><button class="action">儲存並執行</button>'+
    (name?'<button class="danger">刪除</button>':''));
  $('#panel .action').onclick=()=>{
    const key=$('#programName').value.trim().toUpperCase();
    if(!/^[A-Z][0-9A-Z]{0,7}$/.test(key)){
      $('#programName').placeholder='請輸入英文字母開頭的名稱';$('#programName').value='';$('#programName').focus();return;
    }
    mem.programs[key]=$('#source').value;if(name&&key!==name)delete mem.programs[name];
    save();dlg.close();enqueue(()=>run(key));
  };
  if(name)$('#panel .danger').onclick=()=>{if(confirm('刪除 '+name+'？')){delete mem.programs[name];save();dlg.close()}};
}
function transfer(){
  dialog('資料連結','<p>匯出或載入此網頁的變數與函數。載入的資料只會覆蓋同名變數及函數。</p><textarea id="linkdata" spellcheck="false"></textarea><button class="action">載入資料</button>');
  $('#linkdata').value=JSON.stringify({vars:mem.vars,functions:mem.funcs.FUNC},null,2);
  $('#panel .action').onclick=()=>{
    try{
      const data=JSON.parse($('#linkdata').value);
      const scalar=v=>Number.isFinite(v)||v&&Number.isFinite(v.re)&&Number.isFinite(v.im);
      const list=v=>Array.isArray(v)&&v.length<=999&&v.every(Number.isFinite);
      const matrix=v=>Array.isArray(v)&&v.length>0&&v.length<=10&&v.every(row=>list(row)&&row.length>0&&row.length<=10&&row.length===v[0].length);
      const valid=(k,v)=>k==='ANS'?scalar(v)||list(v)||matrix(v):k.startsWith('[')?matrix(v):k.length===2?list(v):scalar(v);
      if(!Array.isArray(data.functions)||data.functions.length!==10||!data.functions.every(s=>typeof s==='string'&&s.length<=512)
        ||!Object.entries(data.vars).every(([k,v])=>/^([A-ZΘ]|ANS|L[1-6]|\[[A-J]\])$/.test(k)&&valid(k,v)))throw Error();
      Object.assign(mem.vars,data.vars);mem.funcs.FUNC=data.functions;save();dlg.close();enqueue('graph');
    }catch{$('#panel p').textContent='格式錯誤，請貼上由這個網頁匯出的 JSON。'}
  };
}
$('#history').onclick=()=>{
  const entries=[...mem.history].reverse();
  dialog('計算紀錄',entries.length?entries.map(h=>'<button class="past">'+esc(h.expr)+'<b>'+esc(h.text)+'</b></button>').join('')+
    '<button class="action" id="erase">清除紀錄</button>':'<p>還沒有計算紀錄。輸入算式後按 ENTER 即可儲存。</p>');
  $$('.past').forEach((b,i)=>b.onclick=()=>{dlg.close();enqueue(()=>home(entries[i].expr))});
  if(entries.length)$('#erase').onclick=()=>{mem.history=[];tapeCount=0;dlg.close();enqueue(()=>home())};
};
function drawItem(kind){
  if(kind==='ClrDraw'){drawing=[];return graph()}
  const labels={Line:['X1','Y1','X2','Y2'],Circle:['X','Y','Radius'],Point:['X','Y'],Horizontal:['Y'],Vertical:['X']}[kind];
  openForm(kind,labels,labels.map(s=>s==='Radius'?1:0),()=>{},async ([x,y,a,b])=>{
    const w=mem.window;
    if(kind==='Circle')drawing.push(Array.from({length:121},(_,i)=>[x+a*Math.cos(i*Math.PI/60),y+a*Math.sin(i*Math.PI/60)]));
    if(kind==='Line')drawing.push([[x,y],[a,b]]);
    if(kind==='Point')drawing.push([[x,y]]);
    if(kind==='Horizontal')drawing.push([[w[0],x],[w[1],x]]);
    if(kind==='Vertical')drawing.push([[x,w[3]],[x,w[4]]]);
    await graph();
  });
}
const actions=(items,fn)=>items.map(v=>[v,()=>fn(v)]);
const mathTokens=['►Frac','►Dec','³','∛(',' xroot ','fMin(','fMax(','nDeriv(','fnInt(','solve('];
const nums=['abs(','round(','iPart(','fPart(','int(','min(','max(','lcm(','gcd(','remainder('];
const cmplx=['conj(','real(','imag(','angle(','abs('];
const prob=['rand',' nPr ',' nCr ','!','randInt('];
const dist=['normalpdf(','normalcdf(','invNorm(','invT(','tcdf(','binompdf(','binomcdf(','poissonpdf(','poissoncdf('];
const listMath=['min(','max(','mean(','median(','sum(','prod(','stdDev(','variance('];
const matMath=['det(','transpose(','dim(','identity(','inv('];
const yNames=Array.from(digits,s=>'Y'+s);
const lNames=Array.from(digits.slice(0,6),s=>'L'+s);
const catalog=[...new Set([...nums,...cmplx,...dist,...listMath,...matMath,...prob,'sin(','cos(','tan(','ln(','log(','logBASE(','sinh(','cosh(','tanh(','solve(','seq(','nDeriv(','fnInt(','sortA(','sortD(','cumSum('])].sort();
function specialMenu(k){
  switch(k){
    case 'math':return openMenu(tokenTab('MATH',...mathTokens),tokenTab('NUM',...nums),tokenTab('CPX',...cmplx),tokenTab('PRB',...prob));
    case 'stat':return openMenu(['EDIT',[['Edit…',()=>sheet('')],['SortA(L₁)',()=>{mem.vars.L1?.sort((a,b)=>a-b);sheet('')}],
      ['SortD(L₁)',()=>{mem.vars.L1?.sort((a,b)=>b-a);sheet('')}],['ClrList…',()=>openMenu(['CLEAR',actions(lNames,s=>{mem.vars['L'+(lNames.indexOf(s)+1)]=[];sheet('')})])]]],
      ['CALC',actions(['1-Var Stats','2-Var Stats','LinReg(ax+b)','QuadReg','CubicReg','QuartReg'],statistics)]);
    case 'prgm':return programs();
    case 'apps':return openMenu(['APPS',[['Polynomial Solver',polynomial],['Equation Solver',()=>type('solve(')],['Statistics Editor',()=>sheet('')],['Matrix Editor',()=>matrixSize('[A]')],['TI-BASIC',programs],['Help',()=>$('#keyboard').click()]]]);
    case 'vars':return openMenu(tokenTab('VARS','X','Y','T','θ','n','Ans',...lNames),tokenTab('Y-VARS',...yNames),
      ['WINDOW',actions(['Xmin','Xmax','Xscl','Ymin','Ymax','Yscl'],s=>type('('+mem.window[['Xmin','Xmax','Xscl','Ymin','Ymax','Yscl'].indexOf(s)]+')'))]);
    case 'zoom':return openMenu(['ZOOM',actions(['ZoomBox','Zoom In','Zoom Out','ZDecimal','ZSquare','ZStandard','ZTrig','ZoomFit','ZoomStat','Default'],zoom)]);
    case 'CALC':return openMenu(['CALCULATE',actions(['value','zero','minimum','maximum','intersect','dy/dx','∫f(x)dx'],calcForm)]);
    case 'STAT PLOT':return openMenu(['STAT PLOTS',actions(['Plot1: Scatter L₁,L₂','Plot2: xyLine L₁,L₂','PlotsOff'],async s=>{
      mem.plot=s.startsWith('Plot1')?1:s.startsWith('Plot2')?2:0;
      if(mem.plot)await zoom('ZoomStat');else await graph();
    })]);
    case 'MATRIX':return openMenu(tokenTab('NAMES',...matrices),tokenTab('MATH',...matMath),['EDIT',actions(matrices,matrixSize)]);
    case 'LIST':return openMenu(tokenTab('NAMES',...lNames),tokenTab('OPS','sortA(','sortD(','dim(','seq(','cumSum('),tokenTab('MATH',...listMath));
    case 'TEST':return openMenu(tokenTab('TEST','=','≠','>','≥','<','≤'),tokenTab('LOGIC',' and ',' or ',' xor ','not('));
    case 'ANGLE':return openMenu(tokenTab('ANGLE','°','angle(','π','sin(','cos(','tan('));
    case 'DISTR':return openMenu(tokenTab('DISTR',...dist));
    case 'DRAW':return openMenu(['DRAW',actions(['ClrDraw','Line','Horizontal','Vertical','Circle','Point'],drawItem)]);
    case 'CATALOG':return openMenu(tokenTab('CATALOG',...catalog));
    case 'RCL':return openMenu(['RECALL',Object.keys(mem.vars).map(key=>[key,async()=>type((await api('eval',{expr:key})).text)])]);
    case 'MEM':return openMenu(['MEMORY',[['About',()=>showInfo('TI-84 Plus CE',['Python Web Edition','Independent simulator','Version 1.0'])],
      ['Variables',()=>showInfo('VARIABLES',Object.keys(mem.vars))],['Reset…',()=>openMenu(['RESET ALL?',[
        ['No',()=>home()],['Yes',()=>{mem=defaults();drawing=[];home()}]]])]]]);
    case 'LINK':return transfer();
    case 'F1':return openMenu(tokenTab('FRAC','÷','►Frac','►Dec'));
    case 'F2':return openMenu(tokenTab('FUNC','abs(','nDeriv(','fnInt(','logBASE(','sum('));
    case 'F3':return matrixSize('[A]');
    case 'F4':return openMenu(tokenTab('Y-VARS',...yNames));
    case 'F5':return openMenu(tokenTab('MATH',...mathTokens));
  }
}
function polynomial(){
  openForm('ax²+bx+c=0',['a','b','c'],[1,0,-1],()=>{},async ([a,b,c])=>{
    if(!a)fail('DOMAIN');
    const data=await api('roots',{coefficients:[a,b,c]});
    showInfo('ax²+bx+c=0',data.roots.map((s,i)=>'X'+digits[i]+'='+s));
  });
}

const faces={sin:'sin(',cos:'cos(',tan:'tan(',log:'log(',ln:'ln(',inv:'⁻¹',square:'²',neg:'-',sto:'→','*':'×','/':'÷','-':'−'};
const altTokens={sin:'sin⁻¹(',cos:'cos⁻¹(',tan:'tan⁻¹(',square:'√(',log:'10^(',ln:'e^(',neg:'Ans',',':'ᴇ'};
async function keyPress(k){
  if(view==='off'){if(k==='on')home();return}
  if(error){
    error='';
    if(k==='2'||k==='back'||k==='left')return;
    home();
    if(['1','enter','clear','on'].includes(k))return;
  }
  if(k==='2nd'){second=!second;return}
  if(k==='alpha'){alpha=second?2:alpha?0:1;second=false;return}
  const alt=second,letter=alpha&&keyMap[k]?.[3];
  second=false;if(alpha===1)alpha=0;
  let s='';
  if(alt){
    if(k==='on'){view='off';menu=null;alpha=0;return}
    if(k==='mode'){alpha=0;home();return}
    if(k==='del'){insertMode=!insertMode;return}
    if(k==='enter'){homeIfNeeded();recallEntry(1);return}
    if(k==='left'||k==='right')k=k==='left'?'homekey':'endkey';
    else if(k==='graph'){menu=null;tableStart=mem.table[0];tablePage=0;return table()}
    else if(k==='window'){menu=null;return openForm('TABLE SETUP',['TblStart','ΔTbl'],mem.table,v=>mem.table=v)}
    else if(k==='zoom'){menu=null;return openMode(6)}
    else if(altTokens[k])s=altTokens[k];
    else if(['^','/','(',')','*','-','.','1','2','3','4','5','6','7','8','9'].includes(k))s=keyMap[k][2];
    else if(keyMap[k]?.[2]){menu=null;return specialMenu(keyMap[k][2])}
  }else if(letter){
    if(letter==='SOLVE')s='solve(';
    else if(letter.length===2)return specialMenu(letter);
    else s=letter==='␣'?' ':letter;
  }
  if(!s){
    if(k==='on'){menu=null;home();return}
    if(['y','window','graph','trace','mode'].includes(k)){
      if(view==='form'&&!form.done)await commitForm();
      if(view==='lists'||view==='matrix')await commitCell();
      menu=null;
      if(k==='y'){view='y';row=0;position=expressions()[row].length;return}
      if(k==='window')return windowForm();
      if(k==='mode')return openMode();
      return graph(k==='trace');
    }
    if(['zoom','apps','vars','stat','math','prgm'].includes(k)){
      if(view==='lists'||view==='matrix')await commitCell();
      return specialMenu(k);
    }
    if(menu)return moveMenu(k);
    s=k.startsWith('text:')?k.slice(5):k==='x'?names():faces[k]||(k.length===1?k:'');
  }else menu=null;
  if(view==='mode'){
    if(k==='clear'||k==='back')home();
    else if(k==='up'||k==='down')openMode(wrap(row+(k==='up'?-1:1),choices().length));
    else if(k==='left'||k==='right')col=wrap(col+(k==='left'?-1:1),choices()[row][0].length);
    else if(k==='enter')setChoice();
    return;
  }
  if(view==='graph'){
    if(await traceKey(k,s))return;
    if(['up','down','left','right'].includes(k)){
      const w=mem.window,dx=(w[1]-w[0])*.1,dy=(w[4]-w[3])*.1;
      if(['up','down'].includes(k))for(let i of [3,4])w[i]+=k==='up'?dy:-dy;
      else for(let i of [0,1])w[i]+=k==='left'?-dx:dx;
      return graph();
    }
    home();
  }
  if(view==='info'){
    if(k==='up'||k==='down'){row=clamp(row+(k==='up'?-1:1),0,Math.max(info.lines.length-7,0));return}
    home();if(k==='enter')return;
  }
  if(view==='table'){
    if(k==='up'||k==='down'){tableStart+=mem.table[1]*(k==='up'?-1:1);return table()}
    if(k==='left'||k==='right'){
      tablePage=clamp(tablePage+(k==='left'?-1:1),0,Math.max(0,curves().length-(mem.kind==='PAR'?1:2)));
      return table();
    }
    home();
  }
  if((view==='lists'||view==='matrix')&&!s&&await sheetKey(k))return;
  if(view==='form'){
    if(k==='clear'&&!edit){home();return}
    if(['up','down','enter'].includes(k)){
      await commitForm();
      if(k==='enter'&&row===form.labels.length-1&&form.done){
        form.apply(form.values);return form.done(form.values);
      }
      row=wrap(row+(k==='up'?-1:1),form.labels.length);return;
    }
  }
  if(view==='y'&&['up','down','enter'].includes(k)&&!s){
    row=wrap(row+(k==='up'?-1:1),expressions().length);position=expressions()[row].length;return;
  }
  if(s)return type(s);
  const old=getInput();
  switch(k){
    case 'clear':
      if(view==='home'&&!entry)tapeCount=0;
      if(['form','lists','matrix'].includes(view))resetBuffer();
      else {input('');position=0;recall=0}
      break;
    case 'left':position=Math.max(0,position-1);break;
    case 'right':position=Math.min(old.length,position+1);break;
    case 'homekey':position=0;break;
    case 'endkey':position=old.length;break;
    case 'up':recallEntry(1);break;
    case 'down':recallEntry(-1);break;
    case 'del':case 'back':{
      let p=position-(k==='back'||position===old.length?1:0);
      if(p>=0){input(old.slice(0,p)+old.slice(p+1));position=p}
      break;
    }
    case 'enter':return evaluateEntry();
  }
}
function homeIfNeeded(){if(view!=='home'||menu)home()}
// Serialize requests so a key pressed during a calculation applies to the result.
let pending=Promise.resolve();
function enqueue(key){
  pending=pending.then(async()=>{
    try{
      if(typeof key==='function')await key();
      else await keyPress(key);
      save();render();
    }catch(e){
      if(e instanceof TypeError||e instanceof ReferenceError)console.error(e);
      error=e.message||'INVALID';menu=null;render();
    }
  });
  return pending;
}
display.addEventListener('click',e=>{
  const target=e.target.closest('[data-row],[data-tab]');
  if(!target)return;
  const i=+target.dataset.row;
  enqueue(async()=>{
    if(error)return keyPress(String(i+1));
    if(menu){
      if(target.hasAttribute('data-tab'))return selectTab(+target.dataset.tab);
      return selectItem(i);
    }
    if(view==='mode'){
      openMode(i);
      const choice=e.target.closest('[data-choice]');
      if(choice){col=+choice.dataset.choice;setChoice()}
    }else if(view==='y'){
      if(e.target.closest('[data-curve]')){
        mem.hidden??={};mem.hidden[curveKey(i)]=!hidden(i);
      }
      row=i;position=getInput().length;
    }
    else if(view==='form'){await commitForm();row=i}
    else if(view==='matrix'||view==='lists'){
      await commitCell();col=Math.min(+target.dataset.col,sheetWidth()-1);row=Math.min(i,sheetRows()-1);
    }
  });
});
const graphVisible=()=>view==='graph'&&!error&&!menu;
let drag=null;
display.addEventListener('pointerdown',e=>{
  if(!graphVisible())return;
  drag={x:e.clientX,y:e.clientY};
  display.setPointerCapture(e.pointerId);
});
display.addEventListener('pointermove',e=>{
  if(!drag||!graphVisible())return;
  const svg=display.querySelector('svg');
  const scale=width/display.getBoundingClientRect().width;
  svg.style.transform='translate('+(e.clientX-drag.x)*scale+'px,'+(e.clientY-drag.y)*scale+'px)';
});
display.addEventListener('pointercancel',()=>{drag=null;render()});
display.addEventListener('pointerup',e=>{
  if(!drag||!graphVisible())return;
  const rect=display.getBoundingClientRect();
  const dx=(e.clientX-drag.x)/rect.width,dy=(e.clientY-drag.y)/rect.height;
  drag=null;
  enqueue(async()=>{
    if(Math.abs(dx)+Math.abs(dy)<.013){
      if(!graphData.length)return;
      const x=(e.clientX-rect.left)/rect.width*width,y=(e.clientY-rect.top)/rect.height*height;
      let best=Infinity;
      graphData.forEach((c,id)=>c.points.forEach((p,index)=>{
        if(!p)return;
        const d=Math.hypot(px(p[0])-x,py(p[1])-y);
        if(d<best){best=d;trace={id,index,buffer:''}}
      }));
      if(trace)updateTrace();
      return;
    }
    const w=mem.window,wx=w[1]-w[0],wy=w[4]-w[3];
    w[0]-=dx*wx;w[1]-=dx*wx;w[3]+=dy*wy;w[4]+=dy*wy;
    await graph();
  });
});
display.addEventListener('wheel',e=>{
  if(!graphVisible())return;
  e.preventDefault();
  const box=display.getBoundingClientRect(),x=xVal((e.clientX-box.left)/box.width*width),y=yVal((e.clientY-box.top)/box.height*height);
  enqueue(async()=>{scaleWindow(e.deltaY<0?.8:1.25,x,y);await graph()});
},{passive:false});
status();
enqueue('graph');
'''.encode('utf-8'),
}


def graph(engine, data):
    mode = data.get("kind", "FUNC")
    start, end = [real(v) for v in data["range"]]
    steps = integer(data["steps"], 0, 1100)
    parameters = np.linspace(start, end, steps + 1)
    curves = []
    for pair in data["curves"][:10]:
        functions = [engine.bind(Parser(src).parse(), {"PAR": "T", "POL": "Θ", "SEQ": "N"}.get(mode, "X"))
                     for src in pair[:2]]
        points = []
        for t in parameters:
            try:
                v = functions[0](t)
                if mode == "PAR":
                    x, y = v, functions[1](t)
                elif mode == "POL":
                    angle = np.radians(t) if engine.deg else t
                    x, y = v * np.cos(angle), v * np.sin(angle)
                else:
                    x, y = t, v
                points.append([float(f"{x:.12g}"), float(f"{y:.12g}")])
            except CalcError as err:
                if str(err) in ("MEMORY", "SYNTAX", "INVALID", "ARGUMENT"):
                    raise
                points.append(None)
            except (ArithmeticError, ValueError, RuntimeError):
                points.append(None)
        curves.append(points)
    return {"points": curves}


def analyze(engine, data):
    expr = data["expressions"]
    x = real(data["x"])
    a, b = sorted(real(v) for v in data["bounds"])
    f = engine.bind(Parser(expr[0]).parse())
    what = data["what"]
    if what in ("zero", "intersect"):
        second = engine.bind(Parser(expr[1]).parse()) if what == "intersect" else lambda t: 0
        def diff(t):
            return f(t) - second(t)
        xs = list(np.linspace(a, b, 401))
        brackets = sorted(zip(xs, xs[1:]), key=lambda pair: abs(pair[0]-x))
        for l, r in brackets:
            try:
                if diff(l)*diff(r) <= 0:
                    z = optimize.brentq(diff, l, r)
                    if abs(diff(z)) < 1e-6:
                        x = z
                        break
            except (ValueError, ArithmeticError, CalcError):
                continue
        else:
            fail("NO SIGN CHG")
    elif what in ("minimum", "maximum"):
        factor = 1 if what == "minimum" else -1
        x = optimize.minimize_scalar(lambda t: factor*f(t), bounds=(a, b), method="bounded",
                                     options={"xatol": 1e-10}).x
    elif what == "dy/dx":
        return {"result": fmt(derivative(f, x), engine.opts)}
    elif what == "∫f(x)dx":
        return {"result": fmt(quadrature(f, a, b), engine.opts)}
    if abs(x) < 1e-10:
        x = 0
    return {"point": [x, f(x)]}


def run_program(engine, lines):
    """Interpret a bounded subset of TI-BASIC without running user-supplied Python."""
    require(len(lines) < 200, "MEMORY")
    lines = [s.strip() for s in lines if s.strip()]
    labels, ends, alternates, stack = {}, {}, {}, []
    for i, s in enumerate(lines):
        lower = s.lower()
        if lower.startswith("lbl "):
            labels[s[4:].strip()] = i
        elif lower == "then":
            require(i > 0 and lines[i-1].lower().startswith("if "), "SYNTAX")
            stack.append(i-1)
        elif lower.startswith(("for(", "while ", "repeat ")):
            stack.append(i)
        elif lower == "else":
            require(stack and lines[stack[-1]].lower().startswith("if "), "SYNTAX")
            alternates[stack[-1]] = i
        elif lower == "end":
            require(stack, "SYNTAX")
            start = stack.pop()
            ends[start] = i
            ends[i] = start
            if start in alternates:
                ends[alternates[start]] = i
    require(not stack, "SYNTAX")
    output, changed, loops = [], {}, {}
    index = 0

    def assign(name, value):
        engine.vars[name] = value
        changed[name] = pack(value)

    for _ in range(1000):
        if index >= len(lines):
            break
        pos = index
        line = lines[pos]
        index += 1
        cmd, _, arg = line.partition(" ")
        cmd = cmd.lower()
        if cmd in ("lbl", "then", "repeat"):
            continue
        if cmd in ("stop", "return"):
            break
        if cmd == "clrhome":
            output.clear()
        elif cmd == "disp":
            output.append(arg[1:-1] if arg.startswith('"') and arg.endswith('"') else engine.calc(arg)["text"])
        elif cmd in ("if", "while"):
            if not engine.calc(arg)["value"]:
                if pos in ends:
                    index = alternates.get(pos, ends[pos]) + 1
                else:
                    index += 1
        elif cmd == "else":
            index = ends[pos] + 1
        elif cmd.startswith("for("):
            parts = [s.strip() for s in line[4:].removesuffix(")").split(",")]
            name = parts[0].upper()
            require(len(parts) in (3, 4) and re.fullmatch("[A-ZΘ]", name), "SYNTAX")
            start, stop, *extra = [real(engine.calc(p)["value"]) for p in parts[1:]]
            step = extra[0] if extra else 1
            require(step != 0)
            assign(name, start)
            loops[pos] = name, stop, step
            if (start-stop)*step > 0:
                index = ends[pos] + 1
        elif cmd == "end":
            start = ends[pos]
            first = lines[start].lower()
            if first.startswith("while "):
                index = start
            elif first.startswith("repeat "):
                if not engine.calc(lines[start][7:])["value"]:
                    index = start + 1
            elif first.startswith("for("):
                require(start in loops, "INVALID")
                name, stop, step = loops[start]
                value = checked(engine.vars[name] + step)
                assign(name, value)
                if (value-stop)*step <= 0:
                    index = start + 1
        elif cmd == "goto":
            require(arg in labels, "LABEL")
            index = labels[arg]
        else:
            result = engine.calc(line)
            if "store" in result:
                changed[result["store"]] = result["value"]
    else:
        fail("BREAK")
    return {"output": output[-20:], "vars": changed, "ans": pack(engine.vars.get("ANS", 0))}


def handle(data):
    with np.errstate(all="ignore"):
        engine = Engine(data)
        op = data["op"]
        if op == "eval":
            return engine.calc(data["expr"])
        if op == "graph":
            return graph(engine, data)
        if op == "analyze":
            return analyze(engine, data)
        if op == "program":
            return run_program(engine, [s.strip().lstrip(":") for s in data["program"].splitlines()])
        if op == "roots":
            coefficients = [real(c) for c in data["coefficients"]]
            require(len(coefficients) == 3 and coefficients[0] != 0, "ARGUMENT")
            return {"roots": [fmt(checked(x), {**engine.opts, "complex": "a+bi"})
                              for x in np.roots(coefficients)]}
        if op == "stats":
            x, y = engine.vars["L1"], engine.vars.get("L2")
            require(np.ndim(x) == 1 and len(x) >= 1, "DIM MISMATCH")
            kind = data["kind"]
            if kind == "1-Var Stats":
                mid = len(x) // 2
                ordered = np.sort(x)
                keys = ("x̄", "Σx", "Σx²", "Sx", "σx", "n", "minX", "Q₁", "Med", "Q₃", "maxX")
                values = (np.mean(x), sum(x), sum(x*x), np.std(x, ddof=1) if mid else None,
                          np.std(x), len(x), min(x), np.median(ordered[:mid] if mid else x),
                          np.median(x), np.median(ordered[-mid:] if mid else x), max(x))
            else:
                require(y is not None and len(x) == len(y) and len(x) >= 2, "DIM MISMATCH")
                if kind == "2-Var Stats":
                    keys = ("x̄", "ȳ", "Σx", "Σy", "Σx²", "Σy²", "Σxy", "Sx", "Sy", "n")
                    values = (np.mean(x), np.mean(y), sum(x), sum(y), sum(x*x), sum(y*y), sum(x*y),
                              np.std(x, ddof=1), np.std(y, ddof=1), len(x))
                else:
                    degree = {"LinReg(ax+b)": 1, "QuadReg": 2, "CubicReg": 3, "QuartReg": 4}[kind]
                    require(len(np.unique(x)) > degree, "SINGULAR MAT")
                    coefs = np.polyfit(x, y, degree)
                    keys = "abcde"[:degree+1]
                    values = list(coefs)
                    if degree == 1 and np.std(y) > 0:
                        keys += "r"
                        values.append(np.corrcoef(x, y)[0, 1])
            return {"results": [key + "=" + (fmt(checked(v), engine.opts) if v is not None else "undef")
                                for key, v in zip(keys, values)]}
        fail("INVALID")


class Handler(BaseHTTPRequestHandler):
    def reply(self, data, mime, code=200):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlsplit(self.path).path
        name = path[1:] or "index.html"
        mime = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                ".css": "text/css", ".svg": "image/svg+xml"}
        if re.fullmatch(r"[\w.-]+", name) and Path(name).suffix in mime and name in ASSETS:
            self.reply(ASSETS[name], mime[Path(name).suffix])
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            require(0 < length <= 128000, "MEMORY")
            result = handle(json.loads(self.rfile.read(length)))
            raw = json.dumps(result, allow_nan=False)
        except CalcError as exc:
            raw = json.dumps({"error": str(exc)})
        except ZeroDivisionError:
            raw = '{"error":"DIVIDE BY 0"}'
        except np.linalg.LinAlgError:
            raw = '{"error":"SINGULAR MAT"}'
        except (ValueError, ArithmeticError, RuntimeError):
            raw = '{"error":"DOMAIN"}'
        except (KeyError, AttributeError, IndexError, TypeError):
            raw = '{"error":"SYNTAX"}'
        self.reply(raw.encode(), "application/json")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"TI-84 Plus CE at http://localhost:{port}", flush=True)
    server.serve_forever()
