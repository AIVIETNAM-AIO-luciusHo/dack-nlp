"""Demo: chụp/tải ảnh trang sách -> tách dòng -> OCR -> sửa dấu. Chạy từ gốc repo: streamlit run web/app.py"""
import importlib
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit chỉ thêm web/ vào sys.path

from src.correct import rules
from src.page.lines import paddle_available
from src.page.read import FakeOCR, read_page

OCRS = {
    "OCR giả (chưa cần mô hình)": None,
    "PaddleOCR fine-tune (paddleocr_ft, tốt nhất)": "paddleocr_ft",
    "VietOCR fine-tune (vietocr_ft)": "vietocr_ft",
    "VietOCR gốc (vietocr)": "vietocr",
    "PaddleOCR gốc (paddleocr_orig)": "paddleocr_orig",
}
SPLITS = {
    "Tự động (PaddleOCR nếu có, không thì cổ điển)": "auto",
    "PaddleOCR phát hiện chữ": "paddle",
    "Cổ điển (chiếu ngang)": "classic",
}
SPLIT_NAMES = {"paddle": "PaddleOCR phát hiện chữ", "classic": "cổ điển (chiếu ngang)"}
STRONG = {"min_count": 2, "lam": 1.5, "margin": 14.0}  # tham số T-10, cho OCR yếu (xem src/correct/rules.py)

st.set_page_config(page_title="Đọc sách tiếng Việt", layout="wide")
st.title("Đọc sách tiếng Việt: từ ảnh ra văn bản")


@st.cache_resource(show_spinner="Đang nạp mô hình OCR…")
def load_ocr(name):
    return importlib.import_module(f"src.ocr.{name}").Model()


@st.cache_resource(show_spinner="Đang nạp dữ liệu sửa dấu…")
def correct_ready():
    try:
        rules._model()
        return None
    except (OSError, KeyError, ValueError) as e:
        return str(e)


with st.sidebar:
    st.header("Cấu hình")
    choice = st.selectbox("Mô hình OCR", list(OCRS))
    split = SPLITS[st.selectbox(
        "Tách dòng",
        list(SPLITS),
        help="PaddleOCR đúng cả trang có hình/chú thích nhưng cần paddleocr trong môi trường; "
        "cổ điển chỉ đúng với trang một cột. Xem docs/research/page-lines.md.",
    )]
    if split == "paddle" and not paddle_available():
        st.warning("Môi trường này không có paddleocr: sẽ dùng cách cổ điển.")
        split = "classic"
    mode = st.radio(
        "Sửa dấu",
        ["Mặc định (T-18)", "Sửa mạnh (T-10, cho OCR yếu)", "Tắt"],
        help="Mặc định là cấu hình đã chốt cho VietOCR fine-tune: gần như không đổi gì. "
        "Sửa mạnh dùng tham số T-10, hợp với PaddleOCR gốc.",
    )
    show_lines = st.checkbox("Hiện từng dòng", value=False)

src_tab, cam_tab = st.tabs(["Tải ảnh lên", "Chụp bằng camera"])
with src_tab:
    up = st.file_uploader("Ảnh trang sách", type=["jpg", "jpeg", "png", "webp", "bmp"])
with cam_tab:
    cam = st.camera_input("Chụp trang sách")
file = cam or up

if file is None:
    st.info("Tải ảnh hoặc chụp một trang sách, rồi bấm **Đọc**.")
    st.stop()

image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")

if st.button("Đọc", type="primary"):
    name = OCRS[choice]
    try:
        model = FakeOCR() if name is None else load_ocr(name)
    except Exception as e:  # noqa: BLE001 — thiếu thư viện/trọng số của mô hình thật: báo lỗi, dùng OCR giả
        st.error(f"Không nạp được {choice}: {e}. Xem web/README.md để chạy với mô hình thật; tạm dùng OCR giả.")
        model = FakeOCR()
    fix = mode != "Tắt"
    if fix and (err := correct_ready()):
        st.warning(f"Chưa có dữ liệu sửa dấu ({err}); hiện văn bản OCR thô.")
        fix = False
    t0 = time.perf_counter()
    with st.spinner("Đang tách dòng và đọc…"):
        res = read_page(image, model, fix=fix, method=split)
        if fix and mode.startswith("Sửa mạnh"):
            for ln in res["lines"]:
                ln["text"] = rules.correct(ln["raw"], STRONG)
            res["text"] = "\n".join(ln["text"] for ln in res["lines"])
    st.session_state["res"] = res
    st.session_state["total_s"] = time.perf_counter() - t0

res = st.session_state.get("res")
left, right = st.columns(2)
with left:
    shown = image
    if res:
        shown = res["page"].image.copy()
        d = ImageDraw.Draw(shown)
        w = max(2, shown.width // 400)
        for i, ln in enumerate(res["lines"]):
            d.rectangle(ln["box"], outline=(220, 30, 30), width=w)
            d.text((ln["box"][0], ln["box"][1]), str(i + 1), fill=(220, 30, 30))
    st.image(shown, caption="Ảnh trang" + (f" ({len(res['lines'])} dòng)" if res else ""), width="stretch")
with right:
    if not res:
        st.info("Bấm **Đọc** để chạy.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số dòng", len(res["lines"]))
        c2.metric("Tách dòng", f"{res['split_s']:.2f} s")
        c3.metric("OCR + sửa", f"{res['ocr_s']:.2f} s")
        c4.metric("Tổng", f"{st.session_state['total_s']:.2f} s")
        if not res["lines"]:
            st.warning("Không tìm thấy dòng chữ nào. Thử chụp gần hơn, đủ sáng, trang nằm thẳng.")
        a, b = st.tabs(["Sau sửa dấu", "Trước sửa dấu (OCR thô)"])
        a.text_area("Sau sửa dấu", res["text"], height=420, label_visibility="collapsed")
        b.text_area("Trước sửa dấu", res["raw"], height=420, label_visibility="collapsed")
        changed = sum(ln["raw"] != ln["text"] for ln in res["lines"])
        st.caption(f"Tách dòng: {SPLIT_NAMES[res['method']]}. Sửa dấu đổi {changed}/{len(res['lines'])} dòng.")
        st.download_button("Tải văn bản (.txt)", res["text"].encode("utf-8"), "trang.txt", "text/plain")

if res and show_lines:
    st.subheader("Từng dòng")
    for i, ln in enumerate(res["lines"]):
        st.image(res["page"].image.crop(ln["box"]), caption=f"{i + 1}. {ln['text']}")
