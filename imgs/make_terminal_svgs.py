#!/usr/bin/env python3
"""Generate the animated terminal SVGs shown in the README installation section.

Each scene is a short, looping terminal session rendered as a self-contained
SVG (CSS keyframe animation, no external fonts or scripts), so it stays sharp
at any size and weighs a few kB instead of several MB like a screen-capture GIF.

Usage (from the repository root):
    python imgs/make_terminal_svgs.py

Edit SCENES below when the installation commands change, then rerun.

Notes
-----
- Every text run is drawn on a fixed character grid (``textLength``), so the
  typing reveal and cursor stay aligned whatever monospace font the viewer has.
- Without animation (e.g. ``prefers-reduced-motion``), the SVG shows the final
  frame of the session.
"""

from html import escape
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent

# --------------------------------------------------------------------------
# Layout and theme
# --------------------------------------------------------------------------
WIDTH = 860          # px
PAD_X = 20           # left/right padding of the terminal body
TITLE_H = 36         # title bar height
PAD_TOP = 18
PAD_BOTTOM = 16
FONT_SIZE = 14
CW = 8.4             # character cell width (~0.6 em)
LH = 21              # line height
COLS = int((WIDTH - 2 * PAD_X) // CW)

TYPE_SPEED = 0.045   # seconds per typed character
HOLD_END = 3.5       # seconds the final frame stays on screen
FADE_OUT = 0.6       # seconds of fade before the loop restarts

COLORS = {
    "bg": "#0d1117",
    "bar": "#161b22",
    "border": "#30363d",
    "title": "#8b949e",
    "fg": "#e6edf3",     # commands
    "out": "#c9d1d9",    # regular output
    "dim": "#8b949e",    # secondary output, venv marker
    "dir": "#79c0ff",    # prompt path
    "ok": "#3fb950",     # success
    "accent": "#d2a8ff", # highlighted values
    "track": "#30363d",  # progress bar track
}

FONT_STACK = ("ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, "
              "'Liberation Mono', 'DejaVu Sans Mono', monospace")

PROMPT_DIR = "~/oq-vmtk"


# --------------------------------------------------------------------------
# Scenes
# --------------------------------------------------------------------------
# Steps:
#   ("cmd", text)                    type a command at the prompt, press Enter
#   ("activate",)                    subsequent prompts show "(.venv)"
#   ("out", [(text, cls, delay)...]) output line; segments appear `delay` s
#                                    after the line itself
#   ("bar", label, seconds)          pip download progress bar
#   ("wait", seconds)
#   ("prompt",)                      final idle prompt with blinking cursor
REQ = "requirements-py312-linux.txt"

SCENES = {
    "install-venv": {
        "title": "Create and activate a virtual environment",
        "steps": [
            ("cmd", "python3 -m venv .venv"),
            ("wait", 1.2),
            ("cmd", "source .venv/bin/activate"),
            ("activate",),
            ("wait", 0.3),
            ("cmd", "which python"),
            ("out", [("/home/user/oq-vmtk/.venv/bin/python", "out", 0)]),
            ("cmd", "python --version"),
            ("out", [("Python 3.12.3", "out", 0)]),
            ("prompt",),
        ],
    },
    "install-requirements": {
        "title": "Install the pinned dependencies",
        "start_in_venv": True,
        "steps": [
            ("cmd", f"pip install -r {REQ} --timeout=100"),
            ("wait", 0.5),
            ("out", [("  ⋮", "dim", 0)]),
            ("out", [(f"Collecting matplotlib==3.10.1 (from -r {REQ} (line 6))", "out", 0)]),
            ("bar", "8.6/8.6 MB", 0.5),
            ("out", [(f"Collecting numpy==2.4.6 (from -r {REQ} (line 8))", "out", 0)]),
            ("bar", "16.6/16.6 MB", 0.8),
            ("out", [(f"Collecting pandas==2.2.3 (from -r {REQ} (line 9))", "out", 0)]),
            ("bar", "12.7/12.7 MB", 0.7),
            ("out", [(f"Collecting scipy==1.17.1 (from -r {REQ} (line 11))", "out", 0)]),
            ("bar", "35.2/35.2 MB", 1.1),
            ("out", [("  ⋮", "dim", 0)]),
            ("out", [(f"Collecting openseespylinux==3.7.0.4 (from -r {REQ} (line 25))", "out", 0)]),
            ("bar", "51.4/51.4 MB", 1.3),
            ("wait", 0.4),
            ("out", [("Installing collected packages: ...", "dim", 0)]),
            ("wait", 1.4),
            ("out", [("Successfully installed ", "ok", 0),
                     ("fiona-1.10.1 gdal-3.13.1 h5py-3.13.0 matplotlib-3.10.1 numba-0.67.0", "out", 0)]),
            ("out", [("numpy-2.4.6 openseespy-3.7.0.4 pandas-2.2.3 pyproj-3.7.2 scipy-1.17.1 ...", "out", 0)]),
            ("prompt",),
        ],
    },
    "install-package": {
        "title": "Install OQ-VMTK and verify",
        "start_in_venv": True,
        "steps": [
            ("cmd", "pip install ."),
            ("out", [("Processing /home/user/oq-vmtk", "out", 0)]),
            ("out", [("  Installing build dependencies ... ", "out", 0), ("done", "ok", 1.0)]),
            ("wait", 1.0),
            ("out", [("  Getting requirements to build wheel ... ", "out", 0), ("done", "ok", 0.4)]),
            ("wait", 0.4),
            ("out", [("  Preparing metadata (pyproject.toml) ... ", "out", 0), ("done", "ok", 0.4)]),
            ("wait", 0.4),
            ("out", [("Building wheels for collected packages: openquake.vmtk", "out", 0)]),
            ("out", [("  Building wheel for openquake.vmtk (pyproject.toml) ... ", "out", 0), ("done", "ok", 0.8)]),
            ("wait", 0.8),
            ("out", [("Successfully built openquake.vmtk", "out", 0)]),
            ("out", [("Installing collected packages: openquake.vmtk", "out", 0)]),
            ("wait", 0.5),
            ("out", [("Successfully installed ", "ok", 0), ("openquake.vmtk-1.2.0", "accent", 0)]),
            ("cmd", 'python -c "import openquake.vmtk; print(openquake.vmtk.__version__)"'),
            ("wait", 0.6),
            ("out", [("1.2.0", "accent", 0)]),
            ("prompt",),
        ],
    },
}


# --------------------------------------------------------------------------
# Renderer
# --------------------------------------------------------------------------
class Scene:
    def __init__(self, name, title, steps, start_in_venv=False):
        self.name = name
        self.title = title
        self.steps = steps
        self.venv = start_in_venv
        self.rows = []       # list of (elements_svg, reveal_time)
        self.anims = []      # (selector, keyframes) pairs
        self.static = []     # CSS for the static (final) frame
        self.t = 0.4
        self.n_anim = 0

    # -- helpers -----------------------------------------------------------
    def _id(self):
        self.n_anim += 1
        return f"a{self.n_anim}"

    def _y(self, row):
        return TITLE_H + PAD_TOP + FONT_SIZE + row * LH

    @staticmethod
    def _text(col, y, text, cls):
        x = PAD_X + col * CW
        return (f'<text x="{x:.1f}" y="{y}" class="{cls}" '
                f'textLength="{len(text) * CW:.1f}" lengthAdjust="spacing">'
                f'{escape(text, quote=False)}</text>')

    def _prompt_segments(self):
        segs = []
        if self.venv:
            segs.append(("(.venv) ", "dim"))
        segs.append((PROMPT_DIR, "dir"))
        segs.append((" $ ", "fg"))
        return segs

    def _reveal(self, at):
        """Hidden until `at`, then visible (step change)."""
        return [(0, "opacity:0;animation-timing-function:step-end"),
                (at, "opacity:1")]

    def _add_anim(self, cls, frames, extra=""):
        self.anims.append((cls, frames, extra))

    # -- steps -------------------------------------------------------------
    def build(self):
        for step in self.steps:
            kind = step[0]
            if kind == "cmd":
                self._cmd(step[1])
            elif kind == "activate":
                self.venv = True
            elif kind == "out":
                self._out(step[1])
            elif kind == "bar":
                self._bar(step[1], step[2])
            elif kind == "wait":
                self.t += step[1]
            elif kind == "prompt":
                self._prompt()
            else:
                raise ValueError(kind)
        self.total = self.t + HOLD_END + FADE_OUT

    def _line_group(self, parts, at):
        cls = self._id()
        self._add_anim(cls, self._reveal(at))
        return f'<g class="{cls}">' + "".join(parts) + "</g>"

    def _prompt_parts(self, y):
        parts, col = [], 0
        for text, c in self._prompt_segments():
            parts.append(self._text(col, y, text, c))
            col += len(text)
        return parts, col

    def _cmd(self, command):
        row = len(self.rows)
        y = self._y(row)
        parts, col = self._prompt_parts(y)
        if col + len(command) > COLS:
            raise ValueError(f"command too long for terminal: {command}")
        parts.append(self._text(col, y, command, "fg"))

        start = self.t
        type_start = start + 0.5
        type_end = type_start + len(command) * TYPE_SPEED
        enter = type_end + 0.35
        shift = len(command) * CW

        # Cover that slides right one cell at a time, with the cursor on its
        # leading edge, so the command appears to be typed.
        cover = self._id()
        x0 = PAD_X + col * CW
        self._add_anim(cover, [
            (0, "transform:translateX(0px)"),
            (type_start, f"transform:translateX(0px);"
                         f"animation-timing-function:steps({len(command)},end)"),
            (type_end, f"transform:translateX({shift:.1f}px)"),
        ])
        self.static.append(f".{cover}{{transform:translateX({shift:.1f}px)}}")
        cursor = self._id()
        self._add_anim(cursor, [
            (0, "opacity:0;animation-timing-function:step-end"),
            (start, "opacity:1;animation-timing-function:step-end"),
            (enter, "opacity:0"),
        ])
        self.static.append(f".{cursor}{{opacity:0}}")
        parts.append(
            f'<g class="{cover}">'
            f'<rect x="{x0:.1f}" y="{y - FONT_SIZE}" width="{WIDTH}" height="{LH}" fill="{COLORS["bg"]}"/>'
            f'<rect class="{cursor}" x="{x0:.1f}" y="{y - FONT_SIZE + 1}" width="{CW:.1f}" '
            f'height="{FONT_SIZE + 3}" fill="{COLORS["fg"]}"/></g>')

        self.rows.append(self._line_group(parts, start))
        self.t = enter + 0.15

    def _out(self, segments):
        row = len(self.rows)
        y = self._y(row)
        at = self.t
        parts, col = [], 0
        for text, cls, delay in segments:
            el = self._text(col, y, text, cls)
            if delay:
                sid = self._id()
                self._add_anim(sid, self._reveal(at + delay))
                el = f'<g class="{sid}">{el}</g>'
            parts.append(el)
            col += len(text)
        if col > COLS:
            raise ValueError(f"output line too long: {segments}")
        self.rows.append(self._line_group(parts, at))
        self.t += 0.12

    def _bar(self, label, seconds):
        row = len(self.rows)
        y = self._y(row)
        at = self.t
        bar_cols = 40
        x = PAD_X + 5 * CW
        w = bar_cols * CW
        fill = self._id()
        self._add_anim(fill, [
            (0, "transform:scaleX(0)"),
            (at, "transform:scaleX(0);animation-timing-function:cubic-bezier(.3,.1,.4,1)"),
            (at + seconds, "transform:scaleX(1)"),
        ])
        label_id = self._id()
        self._add_anim(label_id, self._reveal(at + seconds))
        parts = [
            f'<g transform="translate({x:.1f},{y - 9})">'
            f'<rect width="{w:.1f}" height="5" rx="2.5" fill="{COLORS["track"]}"/>'
            f'<rect class="{fill}" width="{w:.1f}" height="5" rx="2.5" fill="{COLORS["ok"]}"/></g>',
            f'<g class="{label_id}">{self._text(5 + bar_cols + 1, y, label, "ok")}</g>',
        ]
        self.rows.append(self._line_group(parts, at))
        self.t = at + seconds + 0.15

    def _prompt(self):
        row = len(self.rows)
        y = self._y(row)
        parts, col = self._prompt_parts(y)
        x0 = PAD_X + col * CW
        parts.append(f'<rect class="blink" x="{x0:.1f}" y="{y - FONT_SIZE + 1}" '
                     f'width="{CW:.1f}" height="{FONT_SIZE + 3}" fill="{COLORS["fg"]}"/>')
        self.rows.append(self._line_group(parts, self.t))

    # -- output ------------------------------------------------------------
    def svg(self):
        self.build()
        T = self.total
        height = TITLE_H + PAD_TOP + len(self.rows) * LH + PAD_BOTTOM

        def pct(t):
            return f"{min(max(t / T * 100, 0), 100):.3f}%"

        css = [
            f"text{{font-family:{FONT_STACK};font-size:{FONT_SIZE}px;white-space:pre}}",
            *(f".{k}{{fill:{COLORS[k]}}}" for k in ("fg", "out", "dim", "dir", "ok", "accent")),
            ".blink{animation:blink 1.06s step-end infinite}",
            "@keyframes blink{50%{opacity:0}}",
            f".screen{{animation:screen {T:.2f}s linear infinite}}",
            f"@keyframes screen{{0%{{opacity:1}}{pct(T - FADE_OUT)}{{opacity:1}}100%{{opacity:0}}}}",
        ]
        for cls, frames, _ in self.anims:
            body = "".join(f"{pct(t)}{{{decl}}}" for t, decl in frames)
            css.append(f".{cls}{{animation:k{cls} {T:.2f}s linear infinite}}")
            css.append(f"@keyframes k{cls}{{{body}}}")
        css.extend(self.static)
        css.append("@media (prefers-reduced-motion:reduce){*{animation:none!important}}")

        title_x = WIDTH / 2
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="t-{self.name}">',
            f'<title id="t-{self.name}">{escape(self.title)}</title>',
            "<style>" + "".join(css) + "</style>",
            f'<clipPath id="clip-{self.name}"><rect width="{WIDTH}" height="{height}" rx="10"/></clipPath>',
            f'<g clip-path="url(#clip-{self.name})">',
            f'<rect width="{WIDTH}" height="{height}" fill="{COLORS["bg"]}"/>',
            f'<rect width="{WIDTH}" height="{TITLE_H}" fill="{COLORS["bar"]}"/>',
            f'<rect y="{TITLE_H - 1}" width="{WIDTH}" height="1" fill="{COLORS["border"]}"/>',
            '<circle cx="20" cy="18" r="6" fill="#ff5f57"/>',
            '<circle cx="40" cy="18" r="6" fill="#febc2e"/>',
            '<circle cx="60" cy="18" r="6" fill="#28c840"/>',
            f'<text x="{title_x}" y="23" text-anchor="middle" style="font-size:12.5px;fill:{COLORS["title"]}">'
            f'{escape(self.title)}</text>',
            '<g class="screen">', *self.rows, "</g>",
            "</g>",
            f'<rect x=".5" y=".5" width="{WIDTH - 1}" height="{height - 1}" rx="10" fill="none" '
            f'stroke="{COLORS["border"]}"/>',
            "</svg>",
        ]
        return "\n".join(out) + "\n"


def main():
    for name, spec in SCENES.items():
        scene = Scene(name, spec["title"], spec["steps"], spec.get("start_in_venv", False))
        path = OUT_DIR / f"{name}.svg"
        path.write_text(scene.svg(), encoding="utf-8")
        print(f"wrote {path.relative_to(OUT_DIR.parent)} ({path.stat().st_size / 1024:.1f} kB, "
              f"{scene.total:.1f} s loop)")


if __name__ == "__main__":
    main()
