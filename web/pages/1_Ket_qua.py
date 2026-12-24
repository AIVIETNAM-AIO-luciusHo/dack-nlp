"""Trang kết quả thực nghiệm: bảng 6 dòng theo đề + đồ thị. Số liệu đọc từ results/TABLE_FINAL.md và results/*/metrics.json."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # streamlit chỉ thêm web/ vào sys.path

from src.report import data

st.set_page_config(page_title="Kết quả thực nghiệm", page_icon="📊", layout="wide")
st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
[data-testid="stSidebarNav"] {display: none;}  /* dùng st.page_link bên dưới cho menu luôn hiện */
.block-container {padding-top: 1.6rem; max-width: 1300px;}
[data-testid="stMetric"] {background: rgba(128,128,128,.10); border: 1px solid rgba(128,128,128,.22);
       border-radius: 12px; padding: .7rem 1rem;}
</style>
""",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.markdown("### 📖 Đọc sách tiếng Việt")
    st.page_link("app.py", label="Đọc ảnh trang sách", icon="📖")
    st.page_link("pages/1_Ket_qua.py", label="Kết quả thực nghiệm", icon="📊")
    st.divider()

st.title("📊 Kết quả thực nghiệm")
st.caption("Tập test 3.518 dòng (chia seed 42, 90/5/5). Mỗi dòng của bảng là đúng một lần chạy test; tham số chọn trên val. "
           "Nguồn: `results/TABLE_FINAL.md`, `results/<run>/metrics.json`, `docs/report/error-analysis.md`.")

final = data.parse_final_table()
rows6 = data.assignment_rows(final)
extra = data.extra_rows(final)
best = min((r for r in rows6 if r["cer"] is not None), key=lambda r: r["cer"])
orig = rows6[0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("OCR tốt nhất", best["name"])
m2.metric("CER test", f"{best['cer']:.3%}", f"{(best['cer'] - orig['cer']) / orig['cer']:+.1%} so với gốc", delta_color="inverse")
m3.metric("Dòng khớp hoàn toàn", f"{best['exact']:.2%}")
m4.metric("Tốc độ", f"{best['sec'] * 1000:.0f} ms/dòng" if best["sec"] else "—")


def table(rows):
    return pd.DataFrame([{
        "Hệ thống": r["name"],
        "CER": r["cer"], "WER": r["wer"], "Khớp tuyệt đối": r["exact"], "n": r["n"],
        "s/ảnh": r["sec"], "Nguồn": r["source"],
    } for r in rows])


LO = 0.001  # đáy trục log: thanh cột phải có đáy khác 0
LOG = alt.Scale(type="log", domain=[LO, 0.3], clamp=True)
FMT = {"CER": st.column_config.NumberColumn(format="%.5f"), "WER": st.column_config.NumberColumn(format="%.4f"),
       "Khớp tuyệt đối": st.column_config.NumberColumn(format="%.4f"), "s/ảnh": st.column_config.NumberColumn(format="%.3f")}

st.subheader("1. Bảng 6 dòng theo yêu cầu đề bài")
df6 = table(rows6)
st.dataframe(df6, hide_index=True, width="stretch", column_config=FMT)
st.download_button("⬇ Tải bảng (.csv)", df6.to_csv(index=False).encode("utf-8-sig"), "bang_6_dong.csv", "text/csv")
st.caption("“OCR tốt nhất + luật” bằng đúng dòng OCR vì bộ luật được chốt là no-op: không cấu hình nào giảm CER trên val "
           "của mô hình này. “+ LLM” làm CER tăng. Cả hai là kết quả đo được, không chỉnh.")
with st.expander("Dòng mở rộng và đối chứng"):
    st.dataframe(table(extra), hide_index=True, width="stretch", column_config=FMT)

st.subheader("2. CER trên test (thang log)")
d = df6.assign(CER=df6["CER"]).sort_values("CER")
chart = (alt.Chart(d).mark_bar().encode(
    x=alt.X("CER:Q", scale=LOG, title="CER (thang log, thấp hơn là tốt hơn)"),
    x2=alt.X2Datum(LO),
    y=alt.Y("Hệ thống:N", sort=None, title=None),
    color=alt.condition(alt.datum["Hệ thống"] == best["name"], alt.value("#1ea078"), alt.value("#1e64c8")),
    tooltip=["Hệ thống", alt.Tooltip("CER:Q", format=".5f"), alt.Tooltip("WER:Q", format=".4f")],
)
    + alt.Chart(d).mark_text(align="left", dx=4).encode(x=alt.X("CER:Q", scale=LOG), y=alt.Y("Hệ thống:N", sort=None), text=alt.Text("CER:Q", format=".3%"))
).properties(height=300)
st.altair_chart(chart, width="stretch")

c1, c2 = st.columns(2)
with c1:
    st.subheader("3. Val so với test")
    vt = pd.DataFrame(data.val_vs_test()).melt("name", var_name="Tập", value_name="CER")
    st.altair_chart(alt.Chart(vt).mark_bar().encode(
        x=alt.X("name:N", title=None, sort=None, axis=alt.Axis(labelAngle=-30, labelLimit=120)), xOffset="Tập:N",
        y=alt.Y("CER:Q", scale=LOG, title="CER (log)"), y2=alt.Y2Datum(LO),
        color="Tập:N", tooltip=["name", "Tập", alt.Tooltip("CER:Q", format=".5f")]).properties(height=320),
        width="stretch")
    st.caption("Val và test sát nhau ở mọi hệ thống: không có dấu hiệu quá khớp vào test. Val của PaddleOCR fine-tune hơi lạc quan "
               "vì 500 ảnh đầu của val từng dùng để chọn checkpoint.")
with c2:
    st.subheader("4. Độ chính xác so với tốc độ")
    sp = df6.dropna(subset=["s/ảnh"])
    st.altair_chart(alt.Chart(sp).mark_circle(size=160).encode(
        x=alt.X("s/ảnh:Q", scale=alt.Scale(type="log"), title="giây / ảnh (log)"),
        y=alt.Y("CER:Q", scale=alt.Scale(type="log"), title="CER (log)"), color="Hệ thống:N",
        tooltip=["Hệ thống", alt.Tooltip("CER:Q", format=".5f"), "s/ảnh"]).properties(height=320), width="stretch")
    st.caption("Gần góc dưới-trái là tốt (chính xác và nhanh). Tốc độ đo trên máy/GPU khác nhau nên chỉ mang tính tham khảo.")

st.subheader("5. Tác động của hậu xử lý (sửa lỗi)")
post = pd.DataFrame([
    {"Cấu hình": "PaddleOCR gốc", "Bước": "OCR", "CER": orig["cer"]},
    {"Cấu hình": "PaddleOCR gốc", "Bước": "+ luật", "CER": next(r["cer"] for r in final if r["name"].startswith("PaddleOCR gốc + luật"))},
    {"Cấu hình": "PaddleOCR fine-tune", "Bước": "OCR", "CER": best["cer"]},
    {"Cấu hình": "PaddleOCR fine-tune", "Bước": "+ luật", "CER": rows6[4]["cer"]},
    {"Cấu hình": "PaddleOCR fine-tune", "Bước": "+ LLM", "CER": rows6[5]["cer"]},
])
st.altair_chart(alt.Chart(post).mark_bar().encode(
    x=alt.X("Cấu hình:N", title=None, sort=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("Bước:N", sort=["OCR", "+ luật", "+ LLM"]),
    y=alt.Y("CER:Q", scale=LOG, title="CER (log)"), y2=alt.Y2Datum(LO), color=alt.Color("Bước:N", sort=["OCR", "+ luật", "+ LLM"]),
    tooltip=["Cấu hình", "Bước", alt.Tooltip("CER:Q", format=".5f")]).properties(height=320), width="stretch")
st.caption("Luật giảm CER của PaddleOCR gốc (13,45% → 12,41%) nhưng không giúp bản fine-tune; LLM làm tăng CER "
           "(0,246% → 0,298%, 51/3.221 dòng đúng bị sửa sai). Hậu xử lý chỉ có ích khi OCR còn yếu.")

st.subheader("6. Phân loại lỗi ký tự (test)")
errs = pd.DataFrame(data.error_table())
cats = [c for c in errs.columns if c not in ("name", "Tổng", "cer")]
long = errs.melt("name", cats, var_name="Loại lỗi", value_name="Số phép sửa")
st.altair_chart(alt.Chart(long).mark_bar().encode(
    y=alt.Y("name:N", title=None, sort=list(errs["name"])), x=alt.X("Số phép sửa:Q", stack="normalize", title="Tỉ lệ các loại lỗi"),
    color="Loại lỗi:N", tooltip=["name", "Loại lỗi", "Số phép sửa"]).properties(height=360), width="stretch")
st.dataframe(errs.rename(columns={"name": "Hệ thống", "cer": "CER"}), hide_index=True, width="stretch")

st.subheader("7. Kiểm tra chống rò rỉ và tái lập")
for line in data.leak_summary():
    st.markdown(f"- {line}")
st.markdown("- Chạy lại 50 mẫu ngẫu nhiên (seed 13): PaddleOCR fine-tune 50/50, VietOCR 50/50, PaddleOCR gốc 42/50 "
            "(lệch 1 ký tự dấu do GPU/padding).")
st.markdown("- Tham số, prompt và checkpoint chọn trên **val**; test chạy **một lần** cho mỗi dòng bảng.")
