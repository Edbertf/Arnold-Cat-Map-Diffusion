from pathlib import Path
import base64
import hashlib
import html
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parent
N = 256
K = 37
A = np.array([[1, 1], [1, 2]], dtype=np.int64)
MASK64 = (1 << 64) - 1
C1 = 0x9E3779B97F4A7C15
IV = 0x0123456789ABCDEF
KEY = int.from_bytes(hashlib.sha256(b"kunci-arah2-uji").digest()[:8], "little")


def make_image():
    y, x = np.mgrid[0:N, 0:N].astype(np.float64)
    img = 50 + 90 * (x / 255.0) + 50 * (y / 255.0)
    img += 18 * np.sin(x / 11.0) * np.cos(y / 14.0)
    img += 95 * np.exp(-((x - 95) ** 2 + (y - 105) ** 2) / (2 * 38.0 ** 2))
    img -= 70 * np.exp(-((x - 180) ** 2 + (y - 170) ** 2) / (2 * 26.0 ** 2))
    img -= 30 * np.exp(-((x - 60) ** 2 + (y - 200) ** 2) / (2 * 20.0 ** 2))
    return np.clip(img, 0, 255).astype(np.uint8)


def matrix_power(k):
    m = np.eye(2, dtype=np.int64)
    for _ in range(k):
        m = (m @ A) % N
    return m


def permute(img, m):
    p, q = int(m[0, 0]), int(m[0, 1])
    y, x = np.mgrid[0:N, 0:N]
    nx = (p * x + q * y) % N
    ny = (q * x + (p + q) * y) % N
    out = np.empty_like(img)
    out[ny, nx] = img[y, x]
    return out


def inverse_matrix(m):
    p, q = int(m[0, 0]), int(m[0, 1])
    return np.array([[(p + q) % N, (-q) % N], [(-q) % N, p % N]], dtype=np.int64)


def mix64(z):
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def diffuse(im, k):
    m = matrix_power(k)
    q = permute(im, m).ravel().tolist()
    out = []
    state = IV
    for v in q:
        c = v ^ (mix64(state ^ KEY) & 0xFF)
        out.append(c)
        state = mix64(state ^ ((c * C1) & MASK64))
    return np.array(out, dtype=np.uint8).reshape(N, N)


def undiffuse(cipher, k):
    q = []
    state = IV
    for c in cipher.ravel().tolist():
        q.append(c ^ (mix64(state ^ KEY) & 0xFF))
        state = mix64(state ^ ((c * C1) & MASK64))
    scrambled = np.array(q, dtype=np.uint8).reshape(N, N)
    return permute(scrambled, inverse_matrix(matrix_power(k)))


def png_gray(a):
    raw = b"".join(b"\x00" + a[i].tobytes() for i in range(a.shape[0]))

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", a.shape[1], a.shape[0], 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")


def svg_text(x, y, text):
    return (f'<text x="{x}" y="{y}" font-family="Times New Roman, serif" '
            f'font-size="20" fill="#111111" text-anchor="middle">{html.escape(text)}</text>')


def find_browser():
    override = os.environ.get("BROWSER_PATH")
    if override:
        if Path(override).is_file():
            return override
        raise RuntimeError(f"BROWSER_PATH does not point to a file: {override}")

    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge"):
        path = shutil.which(name)
        if path:
            return path

    candidates = []
    if sys.platform == "win32":
        roots = [os.environ.get("PROGRAMFILES"), os.environ.get("PROGRAMFILES(X86)"), os.environ.get("LOCALAPPDATA")]
        for root in roots:
            if root:
                candidates.append(Path(root) / "Google/Chrome/Application/chrome.exe")
                candidates.append(Path(root) / "Microsoft/Edge/Application/msedge.exe")
    elif sys.platform == "darwin":
        candidates = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Chromium.app/Contents/MacOS/Chromium"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
        ]

    for path in candidates:
        if path.is_file():
            return str(path)
    raise RuntimeError("Chrome, Chromium, or Edge not found. Set BROWSER_PATH to the browser executable.")


def render():
    plain = make_image()
    m = matrix_power(K)
    scrambled = permute(plain, m)
    recovered = permute(scrambled, inverse_matrix(m))
    diffused = diffuse(plain, K)
    decrypted = undiffuse(diffused, K)
    assert np.array_equal(recovered, plain) and np.array_equal(decrypted, plain)

    panels = [plain, scrambled, recovered, diffused, decrypted]
    labels = ["(a) Plaintext", "(b) Cat map, k = 37", "(c) Recovered", "(d) Diffused", "(e) Decrypted"]
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="710" viewBox="0 0 900 710">',
        '<rect width="900" height="710" fill="white"/>'
    ]
    size = 260
    for x, im, label in zip([30, 320, 610], panels[:3], labels[:3]):
        data = base64.b64encode(png_gray(im)).decode("ascii")
        items.append(f'<image x="{x}" y="40" width="{size}" height="{size}" '
                     f'xlink:href="data:image/png;base64,{data}" xmlns:xlink="http://www.w3.org/1999/xlink"/>')
        items.append(svg_text(x + size / 2, 330, label))
    for x, im, label in zip([175, 465], panels[3:], labels[3:]):
        data = base64.b64encode(png_gray(im)).decode("ascii")
        items.append(f'<image x="{x}" y="390" width="{size}" height="{size}" '
                     f'xlink:href="data:image/png;base64,{data}" xmlns:xlink="http://www.w3.org/1999/xlink"/>')
        items.append(svg_text(x + size / 2, 680, label))
    items.append("</svg>")

    png = ROOT / "fig1_contact.png"
    browser = find_browser()
    with tempfile.TemporaryDirectory() as tmp:
        svg = Path(tmp) / "fig1_contact.svg"
        svg.write_text("\n".join(items), encoding="utf-8")
        subprocess.run([
            browser, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--force-device-scale-factor=2", "--window-size=900,710",
            f"--screenshot={png}", svg.as_uri()
        ], check=True, capture_output=True, timeout=60)
    print(f"PNG: {png}")


if __name__ == "__main__":
    render()
