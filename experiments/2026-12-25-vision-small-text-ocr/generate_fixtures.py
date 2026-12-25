"""Render a deterministic test page with a CSS grid in Chromium at DPR 1."""
import html
import json
import random
import string
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
SIZES = (6, 8, 10, 12, 14, 16, 20, 24)
RUSSIAN = """Янтарь Шпиндель Конверт Облако Контур Втулка Счётчик Брусника
Стекло Стружка Теплица Багажник Ячейка Чертёж Жёлудь Затвор
Жалюзи Муфта Пшеница Тоннель Журналы Щётка Подъезд Эскиз
Флюгер Письмо Жёлтый Юность Щебень Съёмка Рюкзак Объём
Звёзды Бинокль Хранилище Шоссе Секция Коробка Дождь Площадь""".split()
ENGLISH = """Bracket Midnight Oxygen Lattice Gasket Receipt Quartz Flagship
Profile Whisper Battery Sprocket Pitcher Socket Cylinder Gateway
Gauge Torque Tension Badge Rhythm Orchard Bridge Cradle
Blueprint Casting Ledger Display Receipt Scanner Column Outlet
Registry Fixture Archive Depth Sunrise Signal Pressure Voucher""".split()
POSITIONS = [(0.06,0.10),(0.88,0.86),(0.41,0.48),(0.16,0.79),(0.70,0.16),(0.55,0.52)]
CSS = """
* {box-sizing:border-box}
body {margin:0;background:var(--back);color:var(--ink);font:16px 'Liberation Sans',sans-serif}
main {height:100vh;position:relative}
header,footer,aside {position:absolute;padding:20px 30px;color:var(--label)}
header {font-size:19px;top:0;left:0;right:0;border-bottom:1px solid var(--rule)}
aside {top:0;right:0} footer {left:0;bottom:0;font-size:14px}
section {position:absolute;width:896px;height:384px;padding:16px;background:var(--panel);
         border:1px solid var(--rule);border-radius:9px}
h3 {font-size:17px;margin:0 0 8px 0;line-height:36px;font-weight:600}
.row {display:grid;grid-template-columns:218px 218px 212px 212px;align-items:center;
      height:44px;border-bottom:1px solid var(--rule)}
.row.head {height:40px;color:var(--label);font:600 14px 'Liberation Sans',sans-serif}
span {padding:0 10px;white-space:nowrap}
"""
LIGHT = '--ink:#1b2638;--back:#eef2f7;--panel:#ffffff;--rule:#ccd5e1;--label:#475870'
DARK = '--ink:#e9eef5;--back:#121921;--panel:#1c2531;--rule:#374455;--label:#b5c8dd'


def cases():
    rng = random.Random(121418)
    ru, en = RUSSIAN[:], ENGLISH[:]
    rng.shuffle(ru)
    rng.shuffle(en)
    for index,(left,top) in enumerate(POSITIONS):
        rows = []
        for _ in range(6):
            code = ''.join(rng.choices(string.ascii_uppercase+string.digits,k=8))
            amount = f'{rng.randrange(100000,1000000)}.{rng.randrange(100):02d}'
            rows.append([ru.pop(),en.pop(),amount,code])
        yield dict(index=index,left=left,top=top,rows=rows,
                   font=('Liberation Sans','DejaVu Sans','Liberation Mono')[index//2],
                   theme='dark' if index%2 else 'light')


def render(page,case,px,width,height):
    x = round(case['left']*(width-896))
    y = 64+round(case['top']*(height-504))
    theme = DARK if case['theme']=='dark' else LIGHT
    rows = ''
    for row in case['rows']:
        rows += '<div class="row">' + ''.join('<span>'+html.escape(c)+'</span>' for c in row) + '</div>'
    markup = f"""<!doctype html><meta charset="utf-8"><style>{CSS}</style>
    <body style="{theme}"><main><header>Склад &nbsp; / &nbsp; Отчёты</header>
    <aside>Обзор &nbsp; · &nbsp; История &nbsp; · &nbsp; Экспорт</aside>
    <section style="left:{x}px;top:{y}px"><h3>Реестр позиций</h3>
    <div class="row head"><span>Название</span><span>Label</span><span>Сумма</span><span>Код</span></div>
    <div style="font:{px}px '{case['font']}'">{rows}</div></section>
    <footer>Данные обновлены</footer></main></body>"""
    page.set_content(markup)
    assert page.evaluate("Array.from(document.querySelectorAll('span')).every(s => s.scrollWidth <= s.clientWidth)")
    return x,y


def main():
    import argparse
    import importlib.metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--executable-path", help="Optional Chromium binary for byte-for-byte replay")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folder = args.out / "fixtures"
    folder.mkdir(exist_ok=True)
    samples = list(cases())
    (args.out / "truth.json").write_text(json.dumps(samples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {}
    with sync_playwright() as engine:
        launch_options = {"headless": True}
        if args.executable_path is not None:
            launch_options["executable_path"] = args.executable_path
        browser = engine.chromium.launch(**launch_options)
        for width, height, name in [(1920, 1080, "fullhd"), (2560, 1440, "qhd"), (3840, 2160, "4k")]:
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            for px in SIZES:
                for case in samples:
                    prefix = f"{px:02d}-{case['index']}"
                    x, y = render(page, case, px, width, height)
                    page.screenshot(path=folder / f"{prefix}-{name}.png")
                    if name == "fullhd":
                        page.screenshot(path=folder / f"{prefix}-crop.png",
                                        clip={"x": x, "y": y, "width": 896, "height": 384})
                print("Rendered", name, px, flush=True)
            page.close()
        manifest["chromium"] = browser.version
        browser.close()
    manifest["playwright"] = importlib.metadata.version("playwright")
    manifest["fixtures"] = len(list(folder.glob("*.png")))
    assert manifest["fixtures"] == 192
    (args.out / "generator-environment.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
