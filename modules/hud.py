"""Dashboard pieces for viewport.py: rounded cards, text, graphs and buttons.

Shapes are drawn at 4x size and shrunk, which smooths their edges. Every shape and text is
cached, so a frame only copies finished images onto the screen.
"""
from functools import lru_cache

import pygame as pg

BG     = (20, 20, 20)
CARD   = (36, 36, 36)      # 16 lighter than BG
RAISED = (58, 58, 58)      # buttons and empty graphs
WHITE  = (255, 255, 255)
ORANGE, BLUE, GREEN, RED = (255, 170, 45), (20, 160, 240), (50, 205, 85), (255, 85, 80)

SS     = 4                 # draw size / screen size
SHADOW = 10                # px of soft shadow around a card
PAD    = 12
ROW    = 21


def canvas(w, h):
    return pg.Surface((w * SS, h * SS), pg.SRCALPHA)


def shrink(surf):
    return pg.transform.smoothscale(surf, (surf.get_width() // SS, surf.get_height() // SS))


@lru_cache(256)
def box(w, h, color, radius):
    surf = canvas(w, h)
    pg.draw.rect(surf, color, surf.get_rect(), border_radius=radius * SS)
    return shrink(surf)


@lru_cache(64)
def shadow(w, h):
    surf = pg.Surface((w + 2 * SHADOW, h + 2 * SHADOW), pg.SRCALPHA)
    pg.draw.rect(surf, (0, 0, 0, 150), (SHADOW, SHADOW + 2, w, h), border_radius=14)
    small = pg.transform.smoothscale(surf, (surf.get_width() // 5, surf.get_height() // 5))   # shrink and stretch = blur
    return pg.transform.smoothscale(small, surf.get_size())


@lru_cache(8)
def font(size, bold):
    return pg.font.SysFont('segoeui,roboto,liberationsans,arial', size, bold)


@lru_cache(512)
def label(text, size, bold, color):
    return font(size, bold).render(text, True, color)


def write(screen, text, x, y, size=14, bold=False, color=WHITE, align=0.0):
    """Text centered on height y. align: 0 = starts at x, 0.5 = centered, 1 = ends at x."""
    surf = label(text, size, bold, color)
    screen.blit(surf, (round(x - align * surf.get_width()), round(y) - surf.get_height() // 2))


def panel(screen, x, y, w, h, radius=12):
    screen.blit(shadow(w, h), (x - SHADOW, y - SHADOW))
    screen.blit(box(w, h, CARD, radius), (x, y))


def card(screen, x, y, w, title, rows=(), extra=0):
    """Card with a title and (name, value[, dot color]) rows. Returns (y of the extra space, y below the card)."""
    top = y + 38
    h   = 38 + extra + ROW * len(rows) + 8
    panel(screen, x, y, w, h)
    write(screen, title, x + PAD, y + 17, 15, bold=True)
    pg.draw.line(screen, (110, 110, 110), (x + PAD, y + 31), (x + w - PAD, y + 31))
    for k, (name, value, *dot) in enumerate(rows):
        mid = top + extra + ROW * k + ROW // 2
        if dot:
            screen.blit(box(10, 10, dot[0], 5), (x + PAD, mid - 5))
        write(screen, name, x + PAD + 16 * len(dot), mid)
        write(screen, value, x + w - PAD, mid, bold=True, align=1)
    return top, y + h + 12


def pill(screen, text, cx, cy, color=CARD, size=14):
    w, h = label(text, size, True, WHITE).get_width() + 2 * size, round(size * 1.8)
    screen.blit(box(w, h, color, h // 2), (cx - w // 2, cy - h // 2))
    write(screen, text, cx, cy, size, bold=True, align=0.5)


def progress(screen, x, y, w, part):
    screen.blit(box(w, 8, RAISED, 4), (x, y))
    screen.blit(box(max(8, int(w * min(part, 1))), 8, ORANGE, 4), (x, y))


@lru_cache(4)
def graph(values, w, h):
    """Smoothed line with a fading fill, over the faint raw values. Needs 2 values or more."""
    values = values[::-1][::len(values) // w + 1][::-1]      # at most one point per pixel, newest kept
    smooth = [values[0]]
    for v in values[1:]:
        smooth.append(0.9 * smooth[-1] + 0.1 * v)
    lo, span = min(values), (max(values) - min(values)) or 1

    def points(ys):
        return [(i * (w * SS - 1) / (len(ys) - 1), (4 + (h - 8) * (1 - (y - lo) / span)) * SS)
                for i, y in enumerate(ys)]

    line = points(smooth)
    fill = canvas(w, h)
    pg.draw.polygon(fill, WHITE, line + [(w * SS, h * SS), (0, h * SS)])
    fade = pg.Surface((1, 2), pg.SRCALPHA)
    fade.set_at((0, 0), (*ORANGE, 170))
    fade.set_at((0, 1), (*ORANGE, 0))
    fill.blit(pg.transform.smoothscale(fade, fill.get_size()), (0, 0), special_flags=pg.BLEND_RGBA_MULT)
    pg.draw.lines(fill, (*ORANGE, 90), False, points(values), SS)
    pg.draw.lines(fill, ORANGE, False, line, 2 * SS)
    return shrink(fill)


@lru_cache(4)
def share_graph(gains, colors, w, h):
    """Stacked bands, first on top, that always fill the height: each one's share of the total over time.
    gains: one tuple per band, oldest first. Neighbouring points are averaged, so one lucky point is no spike."""
    n, reach = len(gains[0]), max(1, len(gains[0]) // 25)
    edges = []                                               # per point: where each band starts, 0 (top) to 1
    for i in range(n):
        near  = [sum(g[max(0, i - reach):i + reach + 1]) for g in gains]
        if sum(near) > 0:
            edges.append([sum(near[:k]) / sum(near) for k in range(len(gains) + 1)])
        elif edges:                                          # nobody gained: hold the last shares
            edges.append(edges[-1])
    edges = [edges[0]] * max(n - len(edges), 2 - n) + edges  # before the first gain
    xs    = [i * w * SS / (len(edges) - 1) for i in range(len(edges))]
    lines = [[(x, e[k] * h * SS) for x, e in zip(xs, edges)] for k in range(len(gains) + 1)]
    surf  = canvas(w, h)
    for color, top, bottom in zip(colors, lines, lines[1:]):
        pg.draw.polygon(surf, color, top + bottom[::-1])
    for line in lines[1:-1]:                                 # thin gaps between the bands
        pg.draw.lines(surf, CARD, False, line, SS)
    return shrink(surf)


def line_graph(screen, x, y, w, h, lines, total, colors):
    """Lines growing from left to right. lines: [line, tick], 0 (bottom) to 1 (top).
    total: ticks across the full width. Redrawn every frame, so it isn't cached."""
    surf = canvas(w, h)
    surf.fill(RAISED)
    ticks = range(0, lines.shape[1], total // w + 1)            # at most one point per pixel
    if len(ticks) > 1:
        for values, color in zip(lines, colors):
            pg.draw.lines(surf, color, False, [(t * w * SS / total, (2 + (h - 4) * (1 - float(values[t]))) * SS) for t in ticks], 2 * SS)
    screen.blit(shrink(surf), (x, y))


def button_bar(screen, cx, y, groups):
    """Bottom bar. groups: lists of (text, key, color, on). Returns {key: rect} for clicks."""
    widths = [[label(text, 14, True, WHITE).get_width() + 24 for text, *_ in group] for group in groups]
    total  = sum(map(sum, widths)) + 12 * (len(groups) + 1)
    x      = cx - total // 2
    panel(screen, x, y, total, 44, radius=22)
    rects = {}
    for group, ws in zip(groups, widths):
        x += 12
        screen.blit(box(sum(ws), 30, RAISED, 15), (x, y + 7))
        for (text, key, color, on), w in zip(group, ws):
            if on:
                screen.blit(box(w, 30, color, 15), (x, y + 7))
            write(screen, text, x + w // 2, y + 22, bold=True, align=0.5)
            rects[key] = pg.Rect(x, y + 7, w, 30)
            x += w
    return rects
