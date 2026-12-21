from pathlib import Path
import html
import math
import random
import subprocess
import tempfile
import time

import numpy as np

from render_fig1 import diffuse, find_browser, inverse_matrix, make_image, permute, undiffuse

ROOT = Path(__file__).resolve().parent
N = 256
SEED = 20261215

A = np.array([[1, 1], [1, 2]], dtype=np.int64)
I2 = np.eye(2, dtype=np.int64)
MATS = [I2.copy()]
while True:
    MATS.append((MATS[-1] @ A) % N)
    if np.array_equal(MATS[-1], I2):
        break
P = len(MATS) - 1
MATS = MATS[:P]

LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


def tv(im):
    f = im.astype(np.float64)
    return float((np.abs(np.diff(f, axis=0)).sum() + np.abs(np.diff(f, axis=1)).sum()) / (2 * N * (N - 1)))


def entropy(im):
    counts = np.bincount(im.ravel(), minlength=256).astype(np.float64)
    prob = counts[counts > 0] / counts.sum()
    return float(-(prob * np.log2(prob)).sum())


def hcorr(im):
    f = im.astype(np.float64)
    return float(np.corrcoef(f[:, :-1].ravel(), f[:, 1:].ravel())[0, 1])


def rank_of(scores, k):
    return 1 + int(np.sum(scores < scores[k]))


def brute_scores(c):
    return np.array([tv(permute(c, inverse_matrix(MATS[k]))) for k in range(P)])


def recover_matrix(x, y, xp, yp, n=256):
    d = (x * (x + y) - y * y) % n
    di = pow(d, -1, n)
    minv = di * np.array([[x + y, -y], [-y, x]])
    p, q = (minv @ [xp, yp]) % n
    return int(p), int(q)


def run_experiments():
    random.seed(SEED)
    img = make_image()

    say("=== SETUP ===")
    say(f"N = {N}, period P = {P}, key space = {P} (~{math.log2(P):.2f} bits)")
    say(f"test image: TV = {tv(img):.4f}, entropy = {entropy(img):.4f}, horizontal correlation = {hcorr(img):.4f}")

    say("\n=== E1. Reversibility over one period ===")
    ok = 0
    for k in range(P):
        c = permute(img, MATS[k])
        if np.array_equal(permute(c, inverse_matrix(MATS[k])), img):
            ok += 1
    say(f"encrypt-decrypt identical: {ok}/{P}")

    say("\n=== E2. Ciphertext-only exhaustive search ===")
    plain_scores = None
    for ksec in [5, 37, 100, 191]:
        c = permute(img, MATS[ksec])
        t0 = time.perf_counter()
        sc = brute_scores(c)
        dt = (time.perf_counter() - t0) * 1000
        others = np.delete(sc, ksec)
        say(f"k={ksec:3d}: correct TV={sc[ksec]:.4f} | closest other={others.min():.4f} | "
            f"mean other={others.mean():.4f} | rank={rank_of(sc, ksec)}/{P}")
        print(f"  elapsed: {dt:.0f} ms")
        if ksec == 37:
            plain_scores = sc.copy()
            order = np.argsort(sc)
            k2 = int(order[1])
            say(f"  second candidate: k={k2}, distance={(ksec - k2) % P}, score={sc[k2]:.4f}")
    ranks = []
    for ksec in random.sample(range(1, P), 20):
        sc = brute_scores(permute(img, MATS[ksec]))
        ranks.append(rank_of(sc, ksec))
    say(f"20 random keys: correct-key ranks {sorted(set(ranks))}")

    say("\n=== E3. One-marker chosen-plaintext attack ===")
    ksec = 37
    pact, qact = int(MATS[ksec][0, 0]), int(MATS[ksec][0, 1])
    c = permute(img, MATS[ksec])
    trials = 1000
    succ = full = first_ok = 0
    picks_list = []
    for _ in range(trials):
        picks = 0
        while True:
            x = random.randrange(N)
            y = random.randrange(N)
            picks += 1
            det = (x * (x + y) - y * y) % N
            if math.gcd(int(det), N) == 1:
                break
        if picks == 1:
            first_ok += 1
        picks_list.append(picks)
        pmark = np.zeros((N, N), dtype=np.uint8)
        pmark[y, x] = 137
        cmark = permute(pmark, MATS[ksec])
        pos = np.argwhere(cmark == 137)
        assert len(pos) == 1
        yp, xp = int(pos[0, 0]), int(pos[0, 1])
        pc, qc = recover_matrix(x, y, xp, yp, N)
        if (pc, qc) == (pact, qact):
            succ += 1
        mh = np.array([[pc, qc], [qc, (pc + qc) % N]], dtype=np.int64)
        if np.array_equal(permute(c, inverse_matrix(mh)), img):
            full += 1
    say(f"{trials} trials: correct (p,q) {succ}/{trials}; full target decrypted {full}/{trials}")
    say(f"marker positions tried: mean {np.mean(picks_list):.3f}, max {max(picks_list)}; first-try success {first_ok}/{trials}")

    say("\n=== E4. Statistics of plaintext vs cat-map ciphertext (k=37) ===")
    c37 = permute(img, MATS[37])
    h1 = np.bincount(img.ravel(), minlength=256)
    h2 = np.bincount(c37.ravel(), minlength=256)
    say(f"histogram identical: {np.array_equal(h1, h2)}")
    say(f"entropy: plaintext {entropy(img):.4f} | ciphertext {entropy(c37):.4f}")
    say(f"horizontal correlation: plaintext {hcorr(img):.4f} | ciphertext {hcorr(c37):.4f}")

    say("\n=== E5. Keyed feedback diffusion patch ===")
    t0 = time.perf_counter()
    oks = 0
    for k in range(P):
        if np.array_equal(undiffuse(diffuse(img, k), k), img):
            oks += 1
    say(f"reversible for all keys: {oks}/{P}")
    print(f"  elapsed: {time.perf_counter() - t0:.1f} s")
    patch_c = diffuse(img, 37)
    patch_scores = brute_scores(patch_c)
    others = np.delete(patch_scores, 37)
    say(f"exhaustive search on patched ciphertext: correct TV={patch_scores[37]:.4f} | min other={others.min():.4f} | "
        f"mean other={others.mean():.4f} | rank={rank_of(patch_scores, 37)}/{P}")
    pranks = []
    for ksec in random.sample(range(1, P), 20):
        sc = brute_scores(diffuse(img, ksec))
        pranks.append(rank_of(sc, ksec))
    say(f"20 random keys: mean rank {np.mean(pranks):.1f}/{P}, best {min(pranks)}, worst {max(pranks)}")
    pmark = np.zeros((N, N), dtype=np.uint8)
    pmark[100, 77] = 137
    cmark_p = diffuse(pmark, 37)
    say(f"marker value 137 in patched ciphertext: {int((cmark_p == 137).sum())} occurrences")
    say(f"patched ciphertext: entropy={entropy(patch_c):.4f} | horizontal correlation={hcorr(patch_c):.4f}")
    fr = []
    bt = []
    for _ in range(200):
        x = random.randrange(N)
        y = random.randrange(N)
        img2 = img.copy()
        img2[y, x] = (int(img2[y, x]) + 1) % 256
        c2 = diffuse(img2, 37)
        d = (c2 != patch_c)
        fr.append(float(d.mean()))
        bt.append(float(np.unpackbits(np.bitwise_xor(c2, patch_c).view(np.uint8)).mean()))
    say(f"avalanche (200 trials): pixels changed mean {np.mean(fr) * 100:.1f}% "
        f"(min {min(fr) * 100:.1f}%, max {max(fr) * 100:.1f}%) | bits changed mean {np.mean(bt) * 100:.1f}%")

    say("\n=== E6. Public-mask weak variant ===")
    tpub = [((i * i * 7 + 13 * i + 5) & 0xFF) for i in range(256)]

    def weak_enc(im, k):
        q = permute(im, MATS[k]).ravel().tolist()
        out = [0] * len(q)
        prev = 0
        for i, v in enumerate(q):
            prev = v ^ tpub[prev]
            out[i] = prev
        return np.array(out, dtype=np.uint8).reshape(N, N)

    cw = weak_enc(img, 37)
    cf = cw.ravel().tolist()
    qhat = [0] * len(cf)
    prev = 0
    for i, v in enumerate(cf):
        qhat[i] = v ^ tpub[prev]
        prev = v
    qhat_img = np.array(qhat, dtype=np.uint8).reshape(N, N)
    q_asli = permute(img, MATS[37])
    say(f"public mask removed exactly: {np.array_equal(qhat_img, q_asli)}")
    scw = brute_scores(qhat_img)
    say(f"after mask removal: rank={rank_of(scw, 37)}/{P} (correct {scw[37]:.4f} vs mean other {np.delete(scw, 37).mean():.4f})")

    (ROOT / "hasil.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    return img, c37, patch_c, plain_scores, patch_scores


def svg_text(x, y, text, size=18, anchor="middle", weight="normal", fill="#111111"):
    return (f'<text x="{x}" y="{y}" font-family="Times New Roman, serif" '
            f'font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{html.escape(text)}</text>')


def write_png(name, width, height, items, browser):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">' % (width, height, width, height),
           '<rect width="%d" height="%d" fill="white"/>' % (width, height)]
    svg.extend(items)
    svg.append("</svg>")
    out = ROOT / name
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "figure.svg"
        path.write_text("\n".join(svg), encoding="utf-8")
        subprocess.run([
            browser, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
            "--force-device-scale-factor=2", f"--window-size={width},{height}",
            f"--screenshot={out}", path.as_uri()
        ], check=True, capture_output=True, timeout=60)
    print(f"PNG: {out}")


def render_scores(plain_scores, patch_scores, browser):
    pw, ph, x0 = 500, 190, 70
    top = max(float(plain_scores.max()), float(patch_scores.max()))
    ylim = top * 1.05
    ticks = [t for t in (0, 40, 80) if t <= ylim]
    items = []

    def panel(y0, pts, title, mark, note):
        items.append(svg_text(x0 + pw / 2, y0 - 18, title, 24))
        items.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}" stroke="#222" stroke-width="1.5"/>')
        items.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="#222" stroke-width="1.5"/>')
        mapped = [(x0 + i / (P - 1) * pw, y0 + ph - float(v) / ylim * ph) for i, v in enumerate(pts)]
        items.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x, y in mapped) +
                     '" fill="none" stroke="#1f77b4" stroke-width="2"/>')
        for t in (0, 48, 96, 144, 191):
            px = x0 + t / 191 * pw
            items.append(f'<line x1="{px:.1f}" y1="{y0 + ph}" x2="{px:.1f}" y2="{y0 + ph + 6}" stroke="#222"/>')
            items.append(svg_text(px, y0 + ph + 26, str(t), 20))
        for t in ticks:
            py = y0 + ph - t / ylim * ph
            items.append(f'<line x1="{x0 - 6}" y1="{py:.1f}" x2="{x0}" y2="{py:.1f}" stroke="#222"/>')
            items.append(svg_text(x0 - 10, py + 7, str(t), 20, anchor='end'))
        mx, my = mapped[mark]
        items.append(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="5" fill="#d62728"/>')
        label_y = my + 32 if my - y0 < 45 else my - 12
        items.append(svg_text(mx + 12, label_y, note, 20, anchor='start', fill='#8b0000'))

    panel(70, plain_scores, '(a) Plain cat map (true k = 37)', 37, 'k = 37: sharp minimum')
    panel(400, patch_scores, '(b) With diffusion (true k = 37)', 37, 'k = 37: no distinctive score')
    items.append(svg_text(310, 665, 'Candidate k; y-axis: mean neighbor TV (lower = smoother)', 20))
    write_png("fig_scores.png", 620, 690, items, browser)


def render_histogram(plain, scrambled, diffused, browser):
    hists = [np.bincount(im.ravel(), minlength=256) for im in (plain, scrambled, diffused)]
    ymax = int(max(h.max() for h in hists))
    items = []
    titles = ['(a) Plaintext', '(b) Cat map', '(c) Diffused']
    colors = ['#315f8c', '#315f8c', '#9b4d38']
    pw, ph, x0 = 500, 150, 70
    for panel, (hist, title, color) in enumerate(zip(hists, titles, colors)):
        y0 = 60 + panel * 240
        items.append(svg_text(x0 + pw / 2, y0 - 18, title, 24))
        items.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="#222" stroke-width="1.5"/>')
        items.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + ph}" stroke="#222" stroke-width="1.5"/>')
        for i, value in enumerate(hist):
            bh = float(value) / ymax * ph
            bx = x0 + i * pw / 256
            items.append(f'<rect x="{bx:.2f}" y="{y0 + ph - bh:.2f}" width="{pw / 256 + 0.15:.2f}" height="{bh:.2f}" fill="{color}"/>')
        for tick in (0, 64, 128, 192, 255):
            tx = x0 + tick * pw / 255
            items.append(f'<line x1="{tx:.1f}" y1="{y0 + ph}" x2="{tx:.1f}" y2="{y0 + ph + 6}" stroke="#222"/>')
            items.append(svg_text(tx, y0 + ph + 26, str(tick), 19))
        if panel == 2:
            items.append(svg_text(x0 + pw / 2, y0 + ph + 56, 'Gray level', 22))
        for fraction in (0, 0.5, 1):
            ty = y0 + ph - fraction * ph
            items.append(f'<line x1="{x0 - 5}" y1="{ty:.1f}" x2="{x0}" y2="{ty:.1f}" stroke="#222"/>')
            items.append(svg_text(x0 - 9, ty + 6, str(round(ymax * fraction)), 18, anchor='end'))
    items.append(f'<g transform="translate(22,360) rotate(-90)">{svg_text(0, 0, "Frequency", 22)}</g>')
    write_png("fig_histogram.png", 620, 800, items, browser)


def main():
    img, c37, patch_c, plain_scores, patch_scores = run_experiments()
    browser = find_browser()
    render_scores(plain_scores, patch_scores, browser)
    render_histogram(img, c37, patch_c, browser)


if __name__ == "__main__":
    main()
