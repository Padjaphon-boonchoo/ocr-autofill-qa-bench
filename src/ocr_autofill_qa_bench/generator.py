"""Synthetic Thai government-form Ground Truth generator, scan degrader, and OCR/Autofill simulator."""

from __future__ import annotations

import random
import zlib
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont

SYNTHETIC_ID_PREFIX = 9

ScanPreset = Literal["clean", "skewed_scan", "low_dpi_blur", "shadow_watermark", "noisy_fax"]

_FIRST_NAMES = ("สมชาย", "กัญญา", "ณัฐพงษ์", "ปิยะพร", "ธนกร", "สุภาวดี", "วรวิทย์", "อรทัย")
_LAST_NAMES = ("ใจดี", "สุขสำราญ", "วงศ์สวัสดิ์", "ประสิทธิ์ผล", "ศรีสุวรรณ", "เจริญกิจ", "รัตนโชติ")
_TITLES = ("นาย", "นางสาว", "นาง")
_ADDRESSES = (
    ("99/12 ถนนพระราม 9", "ห้วยขวาง", "กรุงเทพมหานคร", "10310"),
    ("45 หมู่ 4 ตำบลสุเทพ", "เมืองเชียงใหม่", "เชียงใหม่", "50200"),
    ("128/7 ถนนเทพกระษัตรี", "ถลาง", "ภูเก็ต", "83110"),
    ("88 ถนนมิตรภาพ", "เมืองขอนแก่น", "ขอนแก่น", "40000"),
    ("19/3 ซอยสุขุมวิท 21", "วัฒนา", "กรุงเทพมหานคร", "10110"),
)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Thonburi.ttc",
    "/System/Library/Fonts/Supplemental/Thonburi.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


@dataclass(frozen=True)
class SyntheticFormCase:
    """Single synthetic Thai government form ground-truth test case."""

    case_id: str
    preset: ScanPreset
    fields: dict[str, str]


def _make_valid_thai_id(rng: random.Random) -> str:
    """Generate a synthetic 13-digit Thai ID satisfying the MOD-11 checksum.

    The leading digit is always 9, outside the 1-8 person-type categories used for real citizens,
    so a generated fixture can never be a real person's ID.
    """
    digits = [SYNTHETIC_ID_PREFIX] + [rng.randint(0, 9) for _ in range(11)]
    weighted = sum(digits[i] * (13 - i) for i in range(12))
    check = (11 - (weighted % 11)) % 10
    return "".join(str(d) for d in [*digits, check])


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in _FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def generate_synthetic_cases(
    *,
    count: int = 8,
    preset: ScanPreset = "skewed_scan",
    seed: int = 42,
) -> list[SyntheticFormCase]:
    """Generate ``count`` synthetic Thai government request-form test cases."""
    rng = random.Random(seed)
    cases: list[SyntheticFormCase] = []
    for idx in range(count):
        addr, district, province, postal = rng.choice(_ADDRESSES)
        day = rng.randint(1, 28)
        month = rng.randint(1, 12)
        be_year = rng.randint(2525, 2548)
        phone_prefix = rng.choice(("081", "089", "092", "064"))
        phone = f"{phone_prefix}{rng.randint(1000000, 9999999)}"

        fields = {
            "national_id": _make_valid_thai_id(rng),
            "title_prefix": rng.choice(_TITLES),
            "full_name": f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}",
            "birth_date": f"{day:02d}/{month:02d}/{be_year}",
            "address_line": addr,
            "district": district,
            "province": province,
            "postal_code": postal,
            "phone": phone,
        }
        cases.append(SyntheticFormCase(case_id=f"GOV-{idx + 1:03d}", preset=preset, fields=fields))
    return cases


def render_form_image(case: SyntheticFormCase) -> Image.Image:
    """Render a synthetic government form image with realistic scan degradation."""
    img = Image.new("RGB", (820, 520), color=(248, 248, 244))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(22)
    body_font = _load_font(17)

    draw.rectangle([(20, 20), (800, 500)], outline=(45, 55, 72), width=2)
    draw.text((40, 38), f"SYNTHETIC GOV FORM [{case.case_id}] - SAMPLE ONLY", fill=(20, 40, 80), font=title_font)
    draw.line([(40, 74), (780, 74)], fill=(120, 130, 145), width=1)

    y = 95
    for key, val in case.fields.items():
        draw.text((45, y), f"{key}: {val}", fill=(25, 25, 25), font=body_font)
        y += 42

    if case.preset == "shadow_watermark":
        draw.text((220, 230), "DRAFT COPY - QA TEST", fill=(205, 205, 210), font=title_font)
    elif case.preset == "skewed_scan":
        img = img.rotate(1.8, expand=False, fillcolor=(242, 242, 238))
    elif case.preset == "low_dpi_blur":
        img = img.filter(ImageFilter.GaussianBlur(radius=1.1))
    elif case.preset == "noisy_fax":
        # zlib.crc32 is stable across processes (unlike hash(), which is salted per interpreter run)
        rng = random.Random(zlib.crc32(case.case_id.encode("utf-8")))
        pixels = img.load()
        if pixels is not None:
            for _ in range(2500):
                px = rng.randint(0, img.width - 1)
                py = rng.randint(0, img.height - 1)
                pixels[px, py] = (70, 70, 70)
        img = img.convert("L").convert("RGB")

    return img


def render_form_png_bytes(case: SyntheticFormCase) -> bytes:
    """Return PNG bytes for a rendered synthetic form case."""
    buf = BytesIO()
    render_form_image(case).save(buf, format="PNG")
    return buf.getvalue()


def simulate_team_ocr_autofill(
    cases: list[SyntheticFormCase],
    *,
    build_version: Literal["v1.0", "v1.1"],
) -> list[dict[str, object]]:
    """Inject hand-coded Thai OCR + Autofill bugs into ground truth to fake two software builds.

    This is NOT an OCR engine: no image is read. It copies the ground truth and applies a fixed,
    deterministic set of failure modes so the evaluator and regression gate can be demonstrated.
    Real OCR output should be evaluated via ``qa-bench evaluate --pred <predictions.json>``.
    """
    predictions: list[dict[str, object]] = []
    thai_digits = str.maketrans("0123456789", "๐๑๒๓๔๕๖๗๘๙")

    for idx, case in enumerate(cases):
        pred_fields = dict(case.fields)

        if build_version == "v1.0":
            # Classic Thai OCR/Autofill failure modes:
            if idx % 2 == 0:
                # Thai digit output + zero-width space noise
                pred_fields["national_id"] = pred_fields["national_id"].translate(thai_digits)
                pred_fields["full_name"] = pred_fields["full_name"].replace("ำ", "\u0e4d\u0e32") + "\u200b"
            if idx % 3 == 0:
                # Autofill swapped district and province!
                pred_fields["district"], pred_fields["province"] = pred_fields["province"], pred_fields["district"]
            if idx % 4 == 1:
                # Dropped Thai tone mark & truncated postal code
                pred_fields["full_name"] = pred_fields["full_name"].replace("้", "").replace("่", "")
                pred_fields["postal_code"] = pred_fields["postal_code"][:4]
            if idx % 5 == 2:
                # Missing phone autofill
                pred_fields["phone"] = ""
        else:
            # v1.1 fixed autofill swap and missing phone, minor Thai digit normalization only on 1 case
            if idx == 0:
                pred_fields["postal_code"] = pred_fields["postal_code"].translate(thai_digits)

        predictions.append({"case_id": case.case_id, "fields": pred_fields})
    return predictions


def cases_to_dicts(cases: list[SyntheticFormCase]) -> list[dict[str, object]]:
    """Convert SyntheticFormCase list into JSON-serializable ground-truth records."""
    return [asdict(c) for c in cases]
