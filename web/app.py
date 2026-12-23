"""Demo: chụp/tải ảnh trang sách -> tách dòng -> OCR -> sửa dấu. Chạy từ gốc repo: streamlit run web/app.py"""
import hashlib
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
    "PaddleOCR fine-tune (tốt nhất)": "paddleocr_ft",
    "VietOCR fine-tune": "vietocr_ft",
    "VietOCR gốc": "vietocr",
    "PaddleOCR gốc": "paddleocr_orig",
    "OCR giả (không cần mô hình)": None,
}
# CER trên test (3.518 dòng), nguồn results/TABLE_FINAL.md
CER_TEST = {
    "paddleocr_ft": "0,25%",
    "vietocr_ft": "0,33%",
    "vietocr": "3,76%",
    "paddleocr_orig": "13,45%",
}
SPLITS = {
    "Tự động": "auto",
    "PaddleOCR phát hiện chữ": "paddle",
    "Cổ điển (chiếu ngang)": "classic",
}
SPLIT_NAMES = {"paddle": "PaddleOCR phát hiện chữ", "classic": "cổ điển (chiếu ngang)"}
MODES = ["Mặc định", "Sửa mạnh (cho OCR yếu)", "Tắt"]
STRONG = {"min_count": 2, "lam": 1.5, "margin": 14.0}  # tham số T-10, cho OCR yếu (xem src/correct/rules.py)
NO_COMPARE = "Không so sánh"
ROTATIONS = {"Tự động": "auto", "Không xoay": 0, "Xoay 90° (ngược chiều kim đồng hồ)": 90,
             "Xoay 180°": 180, "Xoay 270° (= 90° thuận chiều)": 270}

st.set_page_config(page_title="Đọc sách tiếng Việt", page_icon="📖", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
.hero {padding: 1.2rem 1.5rem; border-radius: 14px; margin-bottom: 1rem;
       background: linear-gradient(135deg, rgba(30,100,200,.18), rgba(30,160,120,.14));
       border: 1px solid rgba(128,128,128,.25);}
.hero h1 {margin: 0; font-size: 1.9rem;}
.hero p {margin: .3rem 0 0 0; opacity: .8;}
[data-testid="stMetric"] {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22);
       border-radius: 12px; padding: .7rem 1rem;}
.step {border: 1px dashed rgba(128,128,128,.4); border-radius: 12px; padding: 1rem; height: 100%;}
.step b {font-size: 1.05rem;}
.pill {display: inline-block; padding: .1rem .6rem; border-radius: 999px; font-size: .8rem;
       background: rgba(30,160,120,.2); border: 1px solid rgba(30,160,120,.5);}
</style>
<div class="hero"><h1>📖 Đọc sách tiếng Việt: từ ảnh ra văn bản</h1>
<p>Chụp hoặc tải một trang sách, hệ thống tách dòng, nhận dạng chữ và (tuỳ chọn) sửa dấu.</p></div>
""",
    unsafe_allow_html=True,
)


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


def get_model(label):
    """Nạp mô hình theo tên hiển thị. Lỗi thì báo rõ và dùng OCR giả để demo không sập."""
    name = OCRS[label]
    if name is None:
        return FakeOCR(), None
    try:
        return load_ocr(name), None
    except Exception as e:  # noqa: BLE001 — thiếu thư viện/trọng số: báo lỗi, không làm sập giao diện
        return FakeOCR(), f"Không nạp được {label}: {e}. Xem web/README.md; tạm dùng OCR giả."


def run_one(image, label, split, mode, rotate):
    model, err = get_model(label)
    fix = mode != "Tắt"
    warn = None
    if fix and (e := correct_ready()):
        warn = f"Chưa có dữ liệu sửa dấu ({e}); hiện văn bản OCR thô."
        fix = False
    t0 = time.perf_counter()
    try:
        res = read_page(image, model, fix=fix, method=split, rotate=rotate)
    except (OSError, KeyError, ValueError) as e:  # chưa có dữ liệu từ điển cho xoay tự động
        if rotate != "auto":
            raise
        warn = (warn + " " if warn else "") + f"Không xoay tự động được ({e}); dùng ảnh gốc, hãy chọn góc xoay tay."
        res = read_page(image, model, fix=fix, method=split, rotate=0)
    if fix and mode.startswith("Sửa mạnh"):
        for ln in res["lines"]:
            ln["text"] = rules.correct(ln["raw"], STRONG)
        res["text"] = "\n".join(ln["text"] for ln in res["lines"])
    res["total_s"] = time.perf_counter() - t0
    res["label"], res["error"], res["warn"] = label, err, warn
    return res


def draw_boxes(res):
    img = res["page"].image.copy()
    d = ImageDraw.Draw(img)
    w = max(2, img.width // 400)
    for i, ln in enumerate(res["lines"]):
        d.rectangle(ln["box"], outline=(220, 30, 30), width=w)
        d.text((ln["box"][0] + 2, ln["box"][1] + 2), str(i + 1), fill=(220, 30, 30))
    return img


def show_result(res, key):
    if res["error"]:
        st.error(res["error"])
    if res["warn"]:
        st.warning(res["warn"])
    n = len(res["lines"])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Số dòng", n)
    c2.metric("Tách dòng", f"{res['split_s']:.2f} s")
    c3.metric("OCR + sửa", f"{res['ocr_s']:.2f} s")
    c4.metric("Mỗi dòng", f"{1000 * res['ocr_s'] / n:.0f} ms" if n else "—")
    c5.metric("Tổng", f"{res['total_s']:.2f} s")
    if not n:
        st.warning("Không tìm thấy dòng chữ nào. Thử chọn góc xoay ở thanh bên (chữ phải nằm ngang), chụp gần hơn, đủ sáng.")
        return
    changed = sum(ln["raw"] != ln["text"] for ln in res["lines"])
    rot = f" · đã xoay ảnh {res['rotation']}°" if res["rotation"] else ""
    st.caption(f"Tách dòng: {SPLIT_NAMES[res['method']]}{rot} · sửa dấu đổi {changed}/{n} dòng.")
    t_text, t_img, t_lines = st.tabs(["Văn bản", "Ảnh có khung dòng", "Từng dòng"])
    with t_text:
        after, before = st.tabs(["Sau sửa dấu", "OCR thô (trước sửa)"])
        after.text_area("Sau sửa dấu", res["text"], height=380, label_visibility="collapsed", key=f"a{key}")
        before.text_area("OCR thô", res["raw"], height=380, label_visibility="collapsed", key=f"b{key}")
        st.download_button("⬇ Tải văn bản (.txt)", res["text"].encode("utf-8"), "trang.txt", "text/plain", key=f"d{key}")
    with t_img:
        st.image(draw_boxes(res), caption=f"{n} dòng", width="stretch")
    with t_lines:
        for i, ln in enumerate(res["lines"]):
            a, b = st.columns([2, 3])
            a.image(res["page"].image.crop(ln["box"]), width="stretch")
            b.caption(f"Dòng {i + 1}")
            b.code(ln["text"], language=None, wrap_lines=True)
            if ln["raw"] != ln["text"]:
                b.caption(f"Trước sửa: {ln['raw']}")


def show_compare(a, b):
    la, lb = a["label"], b["label"]
    pairs = list(zip(a["lines"], b["lines"]))
    rows = [{"Dòng": i + 1, la: x["text"], lb: y["text"], "Khác": x["text"] != y["text"]}
            for i, (x, y) in enumerate(pairs)]
    diff = sum(r["Khác"] for r in rows)
    c1, c2, c3 = st.columns(3)
    c1.metric("Số dòng", len(rows))
    c2.metric("Dòng hai mô hình đọc khác nhau", diff)
    c3.metric("Thời gian OCR", f"{a['ocr_s']:.1f} s / {b['ocr_s']:.1f} s")
    only = st.toggle("Chỉ hiện dòng khác nhau", value=True, key="only_diff")
    shown = [r for r in rows if r["Khác"]] if only else rows
    if not shown:
        st.success("Hai mô hình đọc giống nhau ở mọi dòng.")
    else:
        st.dataframe(shown, hide_index=True, width="stretch")
    if len(a["lines"]) != len(b["lines"]):
        st.warning("Hai lần tách dòng ra số dòng khác nhau; chỉ so các dòng đầu.")


with st.sidebar:
    st.header("⚙️ Cấu hình")
    choice = st.selectbox("Mô hình OCR", list(OCRS))
    cer = CER_TEST.get(OCRS[choice])
    if cer:
        st.markdown(f'<span class="pill">CER test {cer}</span>', unsafe_allow_html=True)
    other = st.selectbox("So sánh với mô hình khác", [NO_COMPARE] + [k for k in OCRS if k != choice])
    split_label = st.selectbox(
        "Tách dòng",
        list(SPLITS),
        help="PaddleOCR đúng cả trang có hình/chú thích nhưng cần paddleocr trong môi trường; "
        "cổ điển chỉ đúng với trang một cột. Xem docs/research/page-lines.md.",
    )
    split = SPLITS[split_label]
    if split == "paddle" and not paddle_available():
        st.warning("Môi trường này không có paddleocr: dùng cách cổ điển.")
        split = "classic"
    rotate = ROTATIONS[st.selectbox(
        "Xoay ảnh",
        list(ROTATIONS),
        help="Ảnh chụp ngang/ngược (chữ dọc) cần xoay để chữ nằm ngang. Tự động thử 4 hướng, chậm hơn vài giây.",
    )]
    mode = st.radio(
        "Sửa dấu",
        MODES,
        help="Luật + tần suất. Với OCR đã fine-tune, mọi cấu hình sửa đều làm CER xấu hơn (xem báo cáo); "
        "chỉ hợp với PaddleOCR gốc.",
    )
    if OCRS[choice] == "paddleocr_orig" and mode == MODES[0]:
        st.info("PaddleOCR gốc hợp với **Sửa mạnh** (13,45% → 12,41%).")
    st.divider()
    st.caption("Mọi số CER là trên tập test 3.518 dòng, nguồn `results/TABLE_FINAL.md`.")

src_tab, cam_tab = st.tabs(["📁 Tải ảnh lên", "📷 Chụp bằng camera"])
with src_tab:
    up = st.file_uploader("Ảnh trang sách", type=["jpg", "jpeg", "png", "webp", "bmp"])
with cam_tab:
    cam = st.camera_input("Chụp trang sách")
file = cam or up

if file is None:
    st.session_state.pop("results", None)
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="step"><b>1. Chọn ảnh</b><br>Tải ảnh hoặc chụp bằng camera, '
                "trang nằm thẳng và đủ sáng.</div>", unsafe_allow_html=True)
    c2.markdown('<div class="step"><b>2. Bấm Đọc</b><br>Chọn mô hình ở thanh bên. '
                "Có thể so sánh hai mô hình trên cùng một ảnh.</div>", unsafe_allow_html=True)
    c3.markdown('<div class="step"><b>3. Nhận văn bản</b><br>Xem từng dòng, ảnh có khung và tải file <code>.txt</code>.'
                "</div>", unsafe_allow_html=True)
    st.stop()

data = file.getvalue()
image_id = hashlib.md5(data).hexdigest()
image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
if st.session_state.get("image_id") != image_id:  # ảnh mới: bỏ kết quả của ảnh cũ
    st.session_state["image_id"] = image_id
    st.session_state.pop("results", None)

prev, ctl = st.columns([1, 2])
prev.image(image, caption=f"{image.width}×{image.height}px", width="stretch")
with ctl:
    st.markdown(f"**Mô hình:** {choice}" + ("" if other == NO_COMPARE else f" · so với **{other}**"))
    go = st.button("▶ Đọc", type="primary", width="stretch")
if go:
    with st.spinner("Đang tách dòng và đọc…"):
        main = run_one(image, choice, split, mode, rotate)
        cmp = None if other == NO_COMPARE else run_one(image, other, split, mode, rotate)
    st.session_state["results"] = (main, cmp)

results = st.session_state.get("results")
if not results:
    with ctl:
        st.info("Bấm **Đọc** để chạy.")
    st.stop()

main, cmp = results
st.divider()
if cmp is None:
    show_result(main, "m")
else:
    t1, t2, t3 = st.tabs([f"{main['label']}", f"{cmp['label']}", "So sánh hai mô hình"])
    with t1:
        show_result(main, "m")
    with t2:
        show_result(cmp, "c")
    with t3:
        show_compare(main, cmp)
