import sys
import types


class _Any:
    def __init__(self, *a, **k):
        self.calls = []
        self.bound = {}
        self.kw = k

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def f(*a, **k):
            self.calls.append((name, a, k))
            return 1
        return f

    def bind(self, seq, fn):
        self.bound[seq] = fn

    def __getitem__(self, key):
        return _Any()


class Tk(_Any):
    def __init__(self):
        super().__init__()
        self.afters = []

    def after(self, ms, fn):
        self.afters.append(fn)

    def mainloop(self):
        pass


class Canvas(_Any):

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.items = []

    def _add(self, kind, a, k):
        self.items.append((kind, a, k))
        return len(self.items)

    def create_rectangle(self, *a, **k):
        return self._add("rect", a, k)

    def create_oval(self, *a, **k):
        return self._add("oval", a, k)

    def create_line(self, *a, **k):
        return self._add("line", a, k)

    def create_text(self, *a, **k):
        return self._add("text", a, k)

    def create_polygon(self, *a, **k):
        return self._add("poly", a, k)

    def delete(self, *a):
        self.items = []

    def render(self, path, scale=1):
        from PIL import Image, ImageDraw, ImageFont
        w, h = self.kw.get("width", 600), self.kw.get("height", 600)
        img = Image.new("RGBA", (w, h), self.kw.get("bg", "#000000"))
        d = ImageDraw.Draw(img, "RGBA")
        try:
            font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15)
            small = ImageFont.truetype("DejaVuSans.ttf", 12)
        except OSError:
            font = small = ImageFont.load_default()
        for kind, a, k in self.items:
            fill = k.get("fill") or None
            if k.get("stipple") and fill:
                fill = Image.new("RGB", (1, 1), fill).getpixel((0, 0)) + (140,)
            outline = k.get("outline") or None
            if kind == "rect":
                d.rectangle(a, fill=fill, outline=outline, width=int(k.get("width", 1)) if outline else 0)
            elif kind == "oval":
                d.ellipse(a, fill=fill, outline=outline, width=int(k.get("width", 1)) if outline else 0)
            elif kind == "poly":
                pts = list(zip(a[0::2], a[1::2]))
                d.polygon(pts, fill=fill, outline=outline)
            elif kind == "line":
                pts = list(zip(a[0::2], a[1::2]))
                d.line(pts, fill=fill, width=int(k.get("width", 1)))
            elif kind == "text":
                f = font if k.get("font") and "bold" in str(k.get("font")) else small
                d.text(a, k.get("text", ""), fill=fill, font=f, anchor="mm")
        if scale != 1:
            img = img.resize((w * scale, h * scale))
        img.convert("RGB").save(path)


class Text(_Any):
    def __init__(self, *a, **k):
        super().__init__()
        self.content = ""

    def delete(self, *a):
        self.content = ""

    def insert(self, _where, text, *tags):
        self.content += text


class _Var:
    def __init__(self, value=None):
        self.v = value

    def get(self):
        return self.v

    def set(self, v):
        self.v = v


class Event:
    def __init__(self, x, y):
        self.x, self.y = x, y


def install():
    m = types.ModuleType("tkinter")
    for name in ("Frame", "Label", "Button", "Checkbutton", "OptionMenu"):
        setattr(m, name, type(name, (_Any,), {}))
    m.Tk, m.Canvas, m.Text = Tk, Canvas, Text
    m.StringVar = m.BooleanVar = _Var
    mb = types.ModuleType("tkinter.messagebox")
    mb.shown = []
    mb.showinfo = lambda *a, **k: mb.shown.append(a)
    mb.showerror = lambda *a, **k: mb.shown.append(a)
    fd = types.ModuleType("tkinter.filedialog")
    fd.asksaveasfilename = fd.askopenfilename = lambda **k: ""
    m.messagebox, m.filedialog = mb, fd
    sys.modules.update({"tkinter": m, "tkinter.messagebox": mb, "tkinter.filedialog": fd})
    return m
