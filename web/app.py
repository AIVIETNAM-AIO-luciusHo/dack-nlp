"""Demo: chụp/tải ảnh trang sách -> tách dòng -> OCR -> sửa dấu. Chạy từ gốc repo: streamlit run web/app.py"""
import hashlib
import html
import importlib
import io
import sys
import time
import zipfile
from pathlib import Path

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit chỉ thêm web/ vào sys.path

from src.correct import rules
from src.page.lines import paddle_available
from src.page.read import FakeOCR, read_page

OCRS = {
    "PaddleOCR fine-tune (tốt nhất)": "paddleocr_ft",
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
PANE = 760  # chiều cao (px) hai khung ảnh | văn bản, cuộn riêng
VIEWS = ["Theo dòng", "Kèm ảnh từng dòng", "Sao chép", "OCR thô (trước sửa)"]
ROTATIONS = {"Tự động": "auto", "Không xoay": 0, "Xoay 90° (ngược chiều kim đồng hồ)": 90,
             "Xoay 180°": 180, "Xoay 270° (= 90° thuận chiều)": 270}

st.set_page_config(page_title="Đọc sách tiếng Việt", page_icon="📖", layout="wide")
st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stSidebarNav"] {display: none;}  /* dùng st.page_link bên dưới cho menu luôn hiện */
html, body, [class*="css"] {font-family: "Inter", "Segoe UI", system-ui, sans-serif;}
.block-container {padding-top: 1.6rem; max-width: 1700px;}
.stButton > button, .stDownloadButton > button {border-radius: 10px; font-weight: 600;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.2);}
.thumb-cap {font-size: .78rem; opacity: .75; text-align: center; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.ok {color: #1ea078; font-weight: 600;} .todo {opacity: .6;}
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
.ln {display: flex; gap: .8rem; padding: .3rem .5rem; border-radius: 6px; font-size: 1.05rem; line-height: 1.55;}
.ln:hover {background: rgba(76,141,255,.16);}
.ln i {flex: 0 0 1.8rem; text-align: right; font-style: normal; font-size: .85rem; line-height: 1.9; color: #ff6b6b;}
.ln.fixed span {border-bottom: 1px dashed #ffc857;}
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


def open_image(data):
    return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")


def result_for(item, cfg):
    """Kết quả đã lưu của (ảnh, cấu hình), hoặc None."""
    return st.session_state.get("cache", {}).get((item["id"], cfg))


def process(item, cfg):
    """Đọc một ảnh theo cấu hình; lỗi của một ảnh không làm hỏng cả lô."""
    choice, other, split, mode, rotate = cfg
    try:
        image = open_image(item["data"])
        main = run_one(image, choice, split, mode, rotate)
        cmp = None if other == NO_COMPARE else run_one(image, other, split, mode, rotate)
        out = {"main": main, "cmp": cmp, "error": None}
    except Exception as e:  # noqa: BLE001 — ảnh hỏng/OCR lỗi: ghi lại, tiếp tục ảnh khác
        out = {"main": None, "cmp": None, "error": f"{type(e).__name__}: {e}"}
    st.session_state.setdefault("cache", {})[(item["id"], cfg)] = out
    return out


def batch_files(items, cfg):
    """File tổng hợp: một .txt gộp và một .zip mỗi ảnh một .txt (chỉ ảnh đã đọc)."""
    parts, buf = [], io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for it in items:
            r = result_for(it, cfg)
            if r and r["main"]:
                parts.append(f"=== {it['name']} ===\n{r['main']['text']}\n")
                z.writestr(f"{Path(it['name']).stem}.txt", r["main"]["text"])
    return "\n".join(parts).encode("utf-8"), buf.getvalue()


def draw_boxes(res):
    """Ảnh trang có khung và số thứ tự từng dòng (trùng số ở cột văn bản)."""
    img = res["page"].image.copy()
    d = ImageDraw.Draw(img)
    w = max(2, img.width // 500)
    font = ImageFont.load_default(size=max(14, img.width // 45))
    for i, ln in enumerate(res["lines"]):
        x0, y0, _, y1 = ln["box"]
        d.rectangle(ln["box"], outline=(220, 30, 30), width=w)
        # số nằm ở lề trái khung để không che chữ; sát mép ảnh thì lùi vào trong
        tw = d.textlength(str(i + 1), font=font)
        d.text((max(0, x0 - tw - 2 * w), (y0 + y1) / 2), str(i + 1), fill=(220, 30, 30), font=font, anchor="lm")
    return img


def lines_html(lines):
    """Văn bản đánh số theo dòng; dòng bị bước sửa dấu đổi có gạch chân, rê chuột xem bản trước sửa."""
    out = []
    for i, ln in enumerate(lines):
        fixed = ln["raw"] != ln["text"]
        tip = f' title="Trước sửa: {html.escape(ln["raw"])}"' if fixed else ""
        out.append(f'<div class="ln{" fixed" if fixed else ""}"{tip}><i>{i + 1}</i><span>{html.escape(ln["text"])}</span></div>')
    return "".join(out)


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
        st.image(res["page"].image, width=480)
        return
    changed = sum(ln["raw"] != ln["text"] for ln in res["lines"])
    rot = f" · đã xoay ảnh {res['rotation']}°" if res["rotation"] else ""
    st.caption(f"Tách dòng: {SPLIT_NAMES[res['method']]}{rot} · sửa dấu đổi {changed}/{n} dòng · "
               "số đỏ trên ảnh trùng số dòng ở cột văn bản.")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("##### 🖼️ Ảnh gốc")
        boxed = st.toggle("Hiện khung dòng", value=True, key=f"k{key}")
        with st.container(height=PANE, border=True):
            st.image(draw_boxes(res) if boxed else res["page"].image, width="stretch")
    with right:
        st.markdown("##### 📝 Văn bản OCR")
        view = st.radio("Cách xem", VIEWS, horizontal=True, label_visibility="collapsed", key=f"v{key}")
        with st.container(height=PANE, border=True):
            if view == VIEWS[0]:
                st.markdown(lines_html(res["lines"]), unsafe_allow_html=True)
            elif view == VIEWS[1]:
                for i, ln in enumerate(res["lines"]):
                    st.image(res["page"].image.crop(ln["box"]), width="stretch")
                    st.markdown(lines_html([ln]).replace("<i>1</i>", f"<i>{i + 1}</i>"), unsafe_allow_html=True)
            else:
                st.code(res["text"] if view == VIEWS[2] else res["raw"], language=None, wrap_lines=True)
        st.download_button("⬇ Tải văn bản (.txt)", res["text"].encode("utf-8"), "trang.txt", "text/plain", key=f"d{key}")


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
    only = st.toggle("Chỉ hiện dòng khác nhau", value=True)
    shown = [r for r in rows if r["Khác"]] if only else rows
    if not shown:
        st.success("Hai mô hình đọc giống nhau ở mọi dòng.")
    else:
        st.dataframe(shown, hide_index=True, width="stretch")
    if len(a["lines"]) != len(b["lines"]):
        st.warning("Hai lần tách dòng ra số dòng khác nhau; chỉ so các dòng đầu.")


with st.sidebar:
    st.page_link("app.py", label="Đọc ảnh trang sách", icon="📖")
    st.page_link("pages/1_Ket_qua.py", label="Kết quả thực nghiệm", icon="📊")
    st.divider()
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

src_tab, cam_tab = st.tabs(["📁 Tải ảnh lên (nhiều ảnh)", "📷 Chụp bằng camera"])
with src_tab:
    ups = st.file_uploader(
        "Ảnh trang sách: chọn hoặc kéo thả nhiều ảnh cùng lúc",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
    )
with cam_tab:
    cam = st.camera_input("Chụp trang sách")

items = []
for f in ups or []:
    data = f.getvalue()
    items.append({"name": f.name, "data": data, "id": hashlib.md5(data).hexdigest()})
if cam is not None:
    data = cam.getvalue()
    items.append({"name": "Ảnh camera", "data": data, "id": hashlib.md5(data).hexdigest()})

if not items:
    c1, c2, c3 = st.columns(3)
    c1.markdown('<div class="step"><b>1. Chọn ảnh</b><br>Tải <b>nhiều ảnh</b> cùng lúc hoặc chụp bằng camera; '
                "trang nằm thẳng và đủ sáng.</div>", unsafe_allow_html=True)
    c2.markdown('<div class="step"><b>2. Bấm Đọc tất cả</b><br>Chọn mô hình ở thanh bên. '
                "Có thể so sánh hai mô hình trên cùng một ảnh.</div>", unsafe_allow_html=True)
    c3.markdown('<div class="step"><b>3. Nhận văn bản</b><br>Xem từng ảnh, từng dòng, tải một file <code>.txt</code> '
                "hoặc <code>.zip</code> cho cả lô.</div>", unsafe_allow_html=True)
    st.stop()

cfg = (choice, other, split, mode, rotate)
done = [it for it in items if result_for(it, cfg)]
todo = [it for it in items if not result_for(it, cfg)]

head, btn = st.columns([3, 1])
with head:
    st.markdown(f"**{len(items)} ảnh** · đã đọc {len(done)} · chưa đọc {len(todo)} · mô hình: **{choice}**"
                + ("" if other == NO_COMPARE else f" · so với **{other}**"))
with btn:
    go = st.button(f"▶ Đọc {'tất cả' if len(items) > 1 else ''} ({len(todo)} ảnh)" if todo else "✓ Đã đọc hết",
                   type="primary", width="stretch", disabled=not todo)
cols = st.columns(8)  # luôn 8 cột: ảnh thu nhỏ, để dành chỗ cho khung so sánh bên dưới
for k, it in enumerate(items):
    c = cols[k % len(cols)]
    c.image(open_image(it["data"]), width="stretch")
    mark = "✓" if result_for(it, cfg) else "·"
    c.markdown(f'<div class="thumb-cap">{mark} {it["name"]}</div>', unsafe_allow_html=True)

if go:
    bar = st.progress(0.0, text="Bắt đầu…")
    for k, it in enumerate(todo):
        bar.progress(k / len(todo), text=f"Đang đọc {k + 1}/{len(todo)}: {it['name']}")
        process(it, cfg)
    bar.empty()
    st.rerun()

done = [it for it in items if result_for(it, cfg)]
if not done:
    st.info("Bấm **Đọc** để chạy.")
    st.stop()

st.divider()
if len(done) > 1:
    st.subheader("Tổng hợp cả lô")
    rows = []
    for it in done:
        r = result_for(it, cfg)
        m = r["main"]
        rows.append({"Ảnh": it["name"], "Số dòng": len(m["lines"]) if m else 0,
                     "Thời gian (s)": round(m["total_s"], 2) if m else None,
                     "Số ký tự": len(m["text"]) if m else 0,
                     "Trạng thái": "Lỗi: " + r["error"] if r["error"] else "Đã đọc"})
    times = [r["Thời gian (s)"] for r in rows if r["Thời gian (s)"] is not None]
    if times:
        st.metric(f"Thời gian trung bình / ảnh ({choice})", f"{sum(times) / len(times):.2f} s")
    st.dataframe(rows, hide_index=True, width="stretch")
    txt_all, zip_all = batch_files(done, cfg)
    d1, d2, _ = st.columns([1, 1, 2])
    d1.download_button("⬇ Tải tất cả (.txt)", txt_all, "tat_ca.txt", "text/plain", width="stretch")
    d2.download_button("⬇ Tải tất cả (.zip)", zip_all, "tat_ca.zip", "application/zip", width="stretch")
    st.divider()

names = [it["name"] for it in done]
pick = names[0] if len(names) == 1 else st.selectbox("Xem kết quả chi tiết của ảnh", names)
item = done[names.index(pick)]
r = result_for(item, cfg)
if r["error"]:
    st.error(f"Không đọc được {item['name']}: {r['error']}")
    st.stop()
main, cmp = r["main"], r["cmp"]
uid = item["id"][:8]
if cmp is None:
    show_result(main, f"m{uid}")
else:
    t1, t2, t3 = st.tabs([f"{main['label']}", f"{cmp['label']}", "So sánh hai mô hình"])
    with t1:
        show_result(main, f"m{uid}")
    with t2:
        show_result(cmp, f"c{uid}")
    with t3:
        show_compare(main, cmp)
