"""Builds assets/architecture.svg, the Tore architecture diagram.

Copyright (c) 2026 Yann Souetre. MIT License. Run: python tools/make_diagram.py
"""
import os

FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
GRAY = dict(fill="#F1EFE8", stroke="#888780", title="#2C2C2A", sub="#5F5E5A")
HOTBOX = dict(fill="#F8EAF4", stroke="#B03A8C", title="#5A1846", sub="#8A2C6E")
PLASMA = dict(fill="#EDC6E1", stroke="#8A2C6E", title="#45103A", sub="#6E2058")
LINE, HOT = "#5F5E5A", "#B03A8C"


def box(x, y, w, h, title, sub=None, c=GRAY, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    s = (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{c["fill"]}" '
         f'stroke="{c["stroke"]}" stroke-width="{sw}"{d}/>')
    cx = x + w / 2
    if sub:
        s += (f'<text x="{cx}" y="{y + h / 2 - 9}" class="t" fill="{c["title"]}">{title}</text>'
              f'<text x="{cx}" y="{y + h / 2 + 10}" class="s" fill="{c["sub"]}">{sub}</text>')
    else:
        s += f'<text x="{cx}" y="{y + h / 2}" class="t" fill="{c["title"]}">{title}</text>'
    return s


def arrow(d, color=LINE, dash=None):
    m = "ah" if color == HOT else "ag"
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.5"{ds} marker-end="url(#{m})"/>'


def frame(x, y, w, h, label, color="#B4B2A9", text="#5F5E5A"):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="none" stroke="{color}" '
            f'stroke-width="1" stroke-dasharray="4 4"/>'
            f'<text x="{x + 16}" y="{y + 20}" class="l" fill="{text}">{label}</text>')


def build():
    p = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 680 800" width="680" height="800" '
         f'role="img" aria-labelledby="tt dd" font-family="{FONT}">',
         '<title id="tt">Tore architecture</title>',
         '<desc id="dd">Left: a standard GPT stack in two stages. Right: a recurrent loop. A plasma W of K slots '
         'is updated by cross-attention over the tokens, self-attention, a feed-forward layer and a confinement '
         'gate, then carried to the next block of tokens. The high stage reads the plasma before each token.</desc>',
         '<defs>'
         f'<marker id="ag" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M2 1L8 5L2 9" fill="none" stroke="{LINE}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
         f'<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M2 1L8 5L2 9" fill="none" stroke="{HOT}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></marker>'
         '<style>.t{font-size:14px;font-weight:600;text-anchor:middle;dominant-baseline:central}'
         '.s{font-size:12px;text-anchor:middle;dominant-baseline:central}'
         '.l{font-size:12px;dominant-baseline:central}</style></defs>',
         '<rect x="0.5" y="0.5" width="679" height="799" rx="14" fill="#FFFFFF" stroke="#E5E3DC"/>']
    # frames
    p += [frame(30, 126, 240, 240, "High stage ×N"), frame(30, 406, 240, 164, "Low stage ×N"),
          frame(384, 126, 252, 444, "Torus ×n laps", HOT, "#8A2C6E")]
    # token path (standard GPT)
    p += [box(50, 40, 200, 56, "Linear + softmax", "next token"),
          box(50, 162, 200, 44, "Feed forward"),
          box(50, 226, 200, 56, "Cross-attention", "reads the plasma", HOTBOX),
          box(50, 302, 200, 44, "Masked attention"),
          box(50, 442, 200, 44, "Feed forward"),
          box(50, 506, 200, 44, "Masked attention"),
          box(50, 610, 200, 44, "Token embedding"),
          box(50, 694, 200, 44, "Input tokens")]
    for y1, y2 in [(694, 658), (610, 554), (506, 490), (442, 350), (302, 286), (226, 210), (162, 100)]:
        p.append(arrow(f"M150 {y1} L150 {y2}"))
    # torus
    p += [box(400, 40, 200, 56, "J-lens probe", "keeps the plasma readable", HOTBOX),
          box(400, 162, 200, 56, "Plasma W", "working memory, K slots", PLASMA, sw=2),
          box(400, 244, 200, 56, "Confinement gate", "gate + normalisation", HOTBOX),
          box(400, 326, 200, 44, "Feed forward", None, HOTBOX),
          box(400, 396, 200, 56, "Self-attention", "between slots", HOTBOX),
          box(400, 478, 200, 56, "Cross-attention", "reads the tokens", HOTBOX),
          box(400, 610, 200, 56, "Divertor (planned)", "purges cold slots", dict(HOTBOX, fill="#FFFFFF"), dash="5 4"),
          box(400, 694, 200, 44, "Long-term memory", None, dict(HOTBOX, fill="#FFFFFF"), dash="5 4")]
    for y1, y2 in [(478, 456), (396, 374), (326, 304), (244, 222)]:
        p.append(arrow(f"M500 {y1} L500 {y2}", HOT))
    p += [arrow("M560 162 L560 100", HOT),                        # plasma -> probe
          arrow("M150 386 L318 386 L318 506 L396 506", HOT),      # low stage -> torus (injection)
          arrow("M400 190 L330 190 L330 254 L254 254", HOT),      # plasma -> high stage (extraction)
          arrow("M600 190 L620 190 L620 506 L604 506", HOT, "5 4"),  # plasma carried to the next block
          arrow("M620 506 L620 638 L604 638", HOT, "5 4"),        # towards the divertor (planned)
          arrow("M500 666 L500 690", HOT, "5 4")]
    # legend
    p += ['<rect x="50" y="764" width="14" height="14" rx="3" fill="#F1EFE8" stroke="#888780"/>',
          '<text x="72" y="771" class="l" fill="#5F5E5A">Standard GPT</text>',
          '<rect x="176" y="764" width="14" height="14" rx="3" fill="#F8EAF4" stroke="#B03A8C"/>',
          '<text x="198" y="771" class="l" fill="#5F5E5A">Tore addition</text>',
          f'<line x1="304" y1="771" x2="340" y2="771" stroke="{HOT}" stroke-width="1.5" stroke-dasharray="5 4"/>',
          '<text x="350" y="771" class="l" fill="#5F5E5A">Plasma carried to the next block of tokens</text>',
          '</svg>']
    return "\n".join(p)


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "architecture.svg")
    open(out, "w").write(build())
    print("wrote", out)
