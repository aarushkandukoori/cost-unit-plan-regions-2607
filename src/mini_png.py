"""Minimal RGB raster canvas with a 5x7 pixel font and a PNG writer.

Standard library only (zlib, struct). Used as a fallback when matplotlib is
not installed. Text is drawn in upper case.
"""
import math
import struct
import zlib

# 5x7 glyphs: 7 rows, 5 bits per row, 0x10 is the leftmost pixel.
_GLYPHS = {
    "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E",
    "D": "1E11111111111E", "E": "1F10101E10101F", "F": "1F10101E101010",
    "G": "0E11101711110F", "H": "1111111F111111", "I": "0E04040404040E",
    "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11111915131111", "O": "0E11111111110E",
    "P": "1E11111E101010", "Q": "0E11111115120D", "R": "1E11111E141211",
    "S": "0F10100E01011E", "T": "1F040404040404", "U": "1111111111110E",
    "V": "11111111110A04", "W": "1111111515150A", "X": "11110A040A1111",
    "Y": "11110A04040404", "Z": "1F01020408101F",
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F",
    "3": "1F02040201110E", "4": "02060A121F0202", "5": "1F101E0101110E",
    "6": "0608101E11110E", "7": "1F010204080808", "8": "0E11110E11110E",
    "9": "0E11110F01020C",
    " ": "00000000000000", ".": "00000000000C0C", ",": "000000000C0408",
    ":": "000C0C000C0C00", "-": "0000001F000000", "_": "0000000000001F",
    "(": "02040808080402", ")": "08040202020408", "/": "00010204081000",
    "%": "18190204081303",
}
FONT = {ch: [int(s[i:i + 2], 16) for i in range(0, 14, 2)]
        for ch, s in _GLYPHS.items()}


class Canvas:
    """White RGB canvas with simple drawing primitives."""

    def __init__(self, w, h):
        self.w = w
        self.h = h
        self.buf = bytearray(b"\xff" * (w * h * 3))

    def set(self, x, y, color):
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i:i + 3] = bytes(color)

    def fill_rect(self, x, y, w, h, color):
        x, y = int(round(x)), int(round(y))
        xa, xb = max(0, x), min(self.w, x + int(w))
        ya, yb = max(0, y), min(self.h, y + int(h))
        if xb <= xa:
            return
        row = bytes(color) * (xb - xa)
        for yy in range(ya, yb):
            i = (yy * self.w + xa) * 3
            self.buf[i:i + len(row)] = row

    def fill_polygon(self, pts, color):
        """Scanline fill. color is an (r, g, b) tuple or a function (x, y) -> color."""
        if len(pts) < 3:
            return
        ys = [p[1] for p in pts]
        y0 = max(0, int(math.floor(min(ys))))
        y1 = min(self.h - 1, int(math.ceil(max(ys))))
        n = len(pts)
        for y in range(y0, y1 + 1):
            yc = y + 0.5
            xs = []
            for i in range(n):
                xa, ya = pts[i]
                xb, yb = pts[(i + 1) % n]
                if (ya <= yc < yb) or (yb <= yc < ya):
                    xs.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
            xs.sort()
            for k in range(0, len(xs) - 1, 2):
                xa = max(0, int(math.ceil(xs[k] - 0.5)))
                xb = min(self.w - 1, int(math.floor(xs[k + 1] - 0.5)))
                if xb < xa:
                    continue
                if callable(color):
                    for x in range(xa, xb + 1):
                        self.set(x, y, color(x, y))
                else:
                    self.fill_rect(xa, y, xb - xa + 1, 1, color)

    def line(self, x0, y0, x1, y1, color, width=1):
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        off = (width - 1) / 2.0
        for i in range(n + 1):
            t = i / n
            x = x0 + t * (x1 - x0)
            y = y0 + t * (y1 - y0)
            self.fill_rect(x - off, y - off, width, width, color)

    def polyline(self, pts, color, width=1):
        for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
            self.line(xa, ya, xb, yb, color, width)

    def rect_outline(self, x0, y0, x1, y1, color, width=1):
        self.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)],
                      color, width)

    def disc(self, cx, cy, r, color):
        cx, cy = int(round(cx)), int(round(cy))
        for dy in range(-r, r + 1):
            half = int(math.sqrt(r * r - dy * dy))
            self.fill_rect(cx - half, cy + dy, 2 * half + 1, 1, color)

    @staticmethod
    def text_width(s, scale):
        return max(0, len(s) * 6 - 1) * scale

    def text(self, x, y, s, scale=2, color=(0, 0, 0)):
        x, y = int(round(x)), int(round(y))
        for k, ch in enumerate(s.upper()):
            rows = FONT.get(ch)
            if rows is None:
                continue
            for r, bits in enumerate(rows):
                for c in range(5):
                    if bits & (0x10 >> c):
                        self.fill_rect(x + (k * 6 + c) * scale, y + r * scale,
                                       scale, scale, color)

    def text_centered(self, cx, y, s, scale=2, color=(0, 0, 0)):
        self.text(cx - self.text_width(s, scale) / 2.0, y, s, scale, color)

    def text_right(self, rx, y, s, scale=2, color=(0, 0, 0)):
        self.text(rx - self.text_width(s, scale), y, s, scale, color)

    def text_vertical(self, x, y_bottom, s, scale=2, color=(0, 0, 0)):
        """Text rotated 90 degrees counter clockwise, reading bottom to top."""
        x, y_bottom = int(round(x)), int(round(y_bottom))
        for k, ch in enumerate(s.upper()):
            rows = FONT.get(ch)
            if rows is None:
                continue
            for r, bits in enumerate(rows):
                for c in range(5):
                    if bits & (0x10 >> c):
                        self.fill_rect(x + r * scale,
                                       y_bottom - (k * 6 + c + 1) * scale,
                                       scale, scale, color)

    def save(self, path):
        """Write the canvas as an 8-bit RGB PNG."""
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            raw += self.buf[y * stride:(y + 1) * stride]

        def chunk(tag, data):
            return (struct.pack(">I", len(data)) + tag + data
                    + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", self.w, self.h,
                                            8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)
