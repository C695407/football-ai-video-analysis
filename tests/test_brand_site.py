"""Static checks for the public Zhecheng site.

The site is files in website/public. It must not grow a login, an upload,
or a claim that the public host analyzes video.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

from tests.conftest import REPO_ROOT

PUBLIC = REPO_ROOT / "website" / "public"
HTML_PAGES = (
    "index.html",
    "product.html",
    "technology.html",
    "solutions.html",
    "about.html",
    "start.html",
    "download.html",
    "404.html",
)
REQUIRED_ASSETS = (
    "assets/heatmap-overview.png",
    "assets/player_T0-_10.png",
    "assets/player_T1-_17.png",
    "assets/player_E11.png",
    "assets/workbench-home.png",
    "assets/workbench-analyze.png",
    "assets/workbench-settings.png",
    "assets/workbench-library.png",
    "assets/tracking-stage.svg",
    "assets/clasico-goal-boxes.jpg",
    "assets/wc-spain-belgium-2026.jpg",
    "assets/wc-germany-ivorycoast-2026.jpg",
    "assets/wc-portugal-korea-2022.jpg",
    "assets/pl-westham-arsenal-2023.jpg",
    "assets/wc-capeverde-uruguay-2026.jpg",
)
INDEX_SECTIONS = (
    "capabilities",
    "visual",
    "architecture",
    "flow",
    "audiences",
    "advantages",
)
FORBIDDEN = ("SkillCorner", "skillcorner", "Hudl", "hudl", "登录", "FIFA", "准确率")
ALLOWED_REMOTE = ("http://127.0.0.1:8765/", "tel:+8619733418316")
ATTRIBUTION_PREFIXES = (
    "https://commons.wikimedia.org/",
    "https://creativecommons.org/licenses/",
)


class _Markup(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []
        self.ids: set[str] = set()
        self.forms = 0
        self.password_inputs = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key: value or "" for key, value in attrs}
        if tag == "form":
            self.forms += 1
        if tag == "input" and values.get("type", "").lower() == "password":
            self.password_inputs += 1
        if "id" in values and values["id"]:
            self.ids.add(values["id"])
        for key in ("href", "src"):
            if key in values and values[key]:
                self.hrefs.append(values[key])


def _read(relative: str) -> str:
    return (PUBLIC / relative).read_text(encoding="utf-8")


def _parse(relative: str) -> _Markup:
    markup = _Markup()
    markup.feed(_read(relative))
    return markup


def test_public_pages_and_assets_exist():
    missing = [name for name in HTML_PAGES if not (PUBLIC / name).is_file()]
    missing.extend(name for name in REQUIRED_ASSETS if not (PUBLIC / name).is_file())
    assert missing == []
    for name in REQUIRED_ASSETS:
        assert (PUBLIC / name).stat().st_size > 0


def test_every_page_names_the_local_program_and_phone():
    for name in HTML_PAGES:
        text = _read(name)
        assert "19733418316" in text, name
        assert "127.0.0.1:8765" in text, name
        assert "哲诚" in text, name
        assert "Zhecheng" in text, name
        assert "不接收" in text or "没有上传" in text or "不上传" in text, name


def test_site_does_not_impersonate_other_products_or_a_login():
    files = [PUBLIC / name for name in HTML_PAGES]
    files.extend(PUBLIC.rglob("*.css"))
    files.extend(PUBLIC.rglob("*.js"))
    blob = "\n".join(path.read_text(encoding="utf-8") for path in files)
    for word in FORBIDDEN:
        assert word not in blob
    for name in HTML_PAGES:
        markup = _parse(name)
        assert markup.forms == 0, name
        assert markup.password_inputs == 0, name


def test_download_page_is_a_placeholder_without_an_installer():
    text = _read("download.html")
    assert "尚未提供" in text
    markup = _parse("download.html")
    for href in markup.hrefs:
        lowered = href.lower().split("?", 1)[0]
        assert not lowered.endswith((".exe", ".msi", ".dmg", ".pkg", ".deb", ".zip"))


def test_internal_links_resolve_and_external_links_stay_on_the_local_program():
    for name in HTML_PAGES:
        markup = _parse(name)
        for href in markup.hrefs:
            if href.startswith(ALLOWED_REMOTE) or href.startswith(ATTRIBUTION_PREFIXES):
                continue
            if href.startswith("#"):
                assert href[1:] in markup.ids, f"{name} missing {href}"
                continue
            assert "://" not in href, f"{name} -> {href}"
            assert not href.startswith("//"), href
            path, _, fragment = href.partition("#")
            path = path.split("?", 1)[0]
            target = (PUBLIC / name).parent / path
            assert target.is_file(), f"{name} -> {href}"
            if fragment:
                fragment_ids = _parse(str(target.relative_to(PUBLIC))).ids
                assert fragment in fragment_ids, f"{name} -> {href}"


def test_product_page_sells_the_outcome_and_labels_the_demo():
    text = _read("product.html")
    assert "让每一次跑动" in text
    assert "三组本机数据" not in text
    assert 'id="demo"' in text
    assert 'id="maturity"' in text
    assert "演示" in text
    assert "真实本机输出" in text
    assert "标定完成后显示" in text
    assert "wc-germany-ivorycoast-2026.jpg" in text
    assert "比赛照片" in text
    assert "heatmap-overview.png" in text


def test_homepage_has_the_required_modules_and_labels_real_output():
    text = _read("index.html")
    markup = _parse("index.html")
    for section_id in INDEX_SECTIONS:
        assert section_id in markup.ids
    assert "真实本机输出" in text
    assert "wc-spain-belgium-2026.jpg" in text
    assert "wc-portugal-korea-2022.jpg" in text
    assert "比赛照片" in text
    assert "职业球队" in text and "青训机构" in text
    assert "足球学校" in text and "赛事分析团队" in text
    assert "workbench-home.png" in text
    assert "heatmap-overview.png" in text


def test_stylesheet_is_black_white_silver_with_navy_only():
    css = _read("css/site.css")
    lowered = css.lower()
    assert "green" not in lowered
    assert "lime" not in lowered
    for color in re.findall(r"#[0-9a-fA-F]{6}\b", css):
        red = int(color[1:3], 16)
        green = int(color[3:5], 16)
        blue = int(color[5:7], 16)
        assert not (green > red + 25 and green > blue + 25), color


def test_tracking_diagram_is_marked_as_a_schematic():
    svg = _read("assets/tracking-stage.svg")
    assert "不是一场比赛" in svg
    lowered = svg.lower()
    assert "green" not in lowered
    for color in re.findall(r"#[0-9a-fA-F]{6}\b", svg):
        red = int(color[1:3], 16)
        green = int(color[3:5], 16)
        blue = int(color[5:7], 16)
        assert not (green > red + 25 and green > blue + 25), color
