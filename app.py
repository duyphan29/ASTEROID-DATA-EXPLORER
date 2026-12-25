import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


# =========================================================
# CẤU HÌNH TRANG
# =========================================================
st.set_page_config(
    page_title="Asteroid Data Explorer",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("☄️ ASTEROID DATA EXPLORER")
st.caption("Website khám phá và phân tích dữ liệu tiểu hành tinh")
st.markdown(
    """
    Ứng dụng được xây dựng dựa trên quy trình, các cột dữ liệu và phép tính
    có trong notebook phân tích `finaltest.ipynb`.
    """
)

# Các cột số được xác định trong notebook
NUMERIC_COLUMNS = [
    "H", "diameter", "albedo", "diameter_sigma", "epoch", "epoch_mjd",
    "e", "a", "q", "i", "om", "w", "ma", "ad", "n", "tp", "per",
    "per_y", "moid", "moid_ld", "sigma_e", "sigma_a", "sigma_q",
    "sigma_i", "sigma_om", "sigma_w", "sigma_ma", "sigma_ad",
    "sigma_n", "sigma_tp", "sigma_per", "rms"
]

IMPORTANT_COLUMNS = [
    "H", "diameter", "albedo", "e", "a", "q", "i", "moid", "per_y", "rms"
]

CLASS_MEANINGS = {
    "MBA": "Main-Belt Asteroid – tiểu hành tinh vành đai chính",
    "OMB": "Outer Main-Belt – vành đai chính phía ngoài",
    "IMB": "Inner Main-Belt – vành đai chính phía trong",
    "MCA": "Mars-Crosser Asteroid – tiểu hành tinh cắt qua quỹ đạo Sao Hỏa",
    "APO": "Apollo – nhóm có quỹ đạo cắt qua quỹ đạo Trái Đất và bán trục lớn lớn hơn 1 AU",
    "AMO": "Amor – nhóm tiểu hành tinh gần Trái Đất nhưng nằm ngoài quỹ đạo Trái Đất ở vùng cận nhật",
    "TJN": "Jupiter Trojan – đồng quỹ đạo với Sao Mộc",
    "TNO": "Trans-Neptunian Object – vật thể ngoài Sao Hải Vương",
    "ATE": "Aten – nhóm có bán trục lớn nhỏ hơn 1 AU và quỹ đạo có thể cắt quỹ đạo Trái Đất",
    "CEN": "Centaur – vùng quỹ đạo giữa các hành tinh khổng lồ",
    "AST": "Asteroid – mã phân loại cần đối chiếu thêm với JPL",
    "IEO": "Interior-Earth Object – nhóm có quỹ đạo nằm hoàn toàn bên trong quỹ đạo Trái Đất",
    "HYA": "Hyperbolic Asteroid – quỹ đạo hyperbolic"
}

COLUMN_MEANINGS = {
    "id": "Mã định danh của đối tượng trong bộ dữ liệu.",
    "spkid": "Object primary SPK-ID – mã SPK định danh chính của vật thể.",
    "object_id": "Mã nội bộ của đối tượng trong cơ sở dữ liệu (nếu có).",
    "full_name": "Tên đầy đủ hoặc ký hiệu đầy đủ của vật thể (nếu có).",
    "pdes": "Primary designation – ký hiệu định danh chính.",
    "name": "Tên IAU của tiểu hành tinh.",
    "neo": "Near-Earth Object – cho biết vật thể có thuộc nhóm vật thể gần Trái Đất hay không.",
    "pha": "Potentially Hazardous Asteroid – cho biết vật thể có thuộc nhóm tiểu hành tinh có khả năng gây nguy hiểm hay không.",
    "class": "Mã phân loại nhóm quỹ đạo của tiểu hành tinh.",
    "H": "Absolute magnitude – độ sáng tuyệt đối của vật thể.",
    "diameter": "Đường kính của vật thể, tính bằng km.",
    "albedo": "Suất phản chiếu hình học – khả năng phản xạ ánh sáng của bề mặt.",
    "diameter_sigma": "Độ không chắc chắn/độ sai số của giá trị đường kính.",
    "e": "Độ lệch tâm quỹ đạo.",
    "a": "Bán trục lớn của quỹ đạo.",
    "q": "Khoảng cách cận nhật.",
    "ad": "Khoảng cách viễn nhật.",
    "i": "Độ nghiêng quỹ đạo.",
    "om": "Kinh độ nút lên quỹ đạo.",
    "w": "Đối số cận nhật.",
    "ma": "Dị thường trung bình.",
    "n": "Chuyển động trung bình.",
    "tp": "Thời điểm đi qua cận nhật.",
    "per": "Chu kỳ quỹ đạo.",
    "per_y": "Chu kỳ quỹ đạo tính theo năm.",
    "moid": "Minimum Orbit Intersection Distance – khoảng cách giao quỹ đạo tối thiểu.",
    "moid_ld": "Khoảng cách giao quỹ đạo tối thiểu, biểu diễn theo khoảng cách Mặt Trăng.",
    "rms": "Giá trị RMS dùng để mô tả sai số/độ phù hợp của nghiệm quỹ đạo."
}

def explain_column(col):
    if col in COLUMN_MEANINGS:
        return COLUMN_MEANINGS[col]
    if col.startswith("sigma_"):
        return "Thông số sai số/độ không chắc chắn tương ứng với đại lượng quỹ đạo trong tên cột."
    return "Cột dữ liệu được giữ theo tên gốc từ bộ dữ liệu; notebook chưa cung cấp diễn giải chi tiết hơn cho cột này."

def make_clean_copy(data):
    """Mô phỏng đúng bước chuyển các cột số trong notebook."""
    result = data.copy()
    conversion_report = []
    for col in NUMERIC_COLUMNS:
        if col in result.columns:
            before = result[col].notna().sum()
            converted = pd.to_numeric(result[col], errors="coerce")
            after = converted.notna().sum()
            conversion_report.append({
                "Column": col,
                "Invalid Values": int(before - after)
            })
            result[col] = converted
    return result, pd.DataFrame(conversion_report)

def safe_count(data, condition):
    return int(condition.fillna(False).sum())

# =========================================================
# NẠP DỮ LIỆU
# =========================================================
with st.sidebar:
    st.header("📁 Dữ liệu")
    uploaded_file = st.file_uploader("Tải lên file dataset.csv", type=["csv"])
    st.caption("Nếu không tải file lên, ứng dụng sẽ tìm `dataset.csv` cùng thư mục với app.py.")

@st.cache_data
def load_csv_from_path(path):
    return pd.read_csv(path)

df = None
load_error = None

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        load_error = str(exc)
else:
    try:
        df = load_csv_from_path("dataset.csv")
    except Exception as exc:
        load_error = str(exc)

if df is None:
    st.warning("Chưa nạp được dữ liệu. Hãy tải lên file `dataset.csv` ở thanh bên trái hoặc đặt file này cạnh `app.py`.")
    if load_error:
        st.code(load_error)
    st.stop()

df_original = df.copy()
df_clean, conversion_table = make_clean_copy(df_original)

# Tạo các biến kiểm tra quỹ đạo giống notebook
if {"a", "e"}.issubset(df_clean.columns):
    df_clean["q_calculated"] = df_clean["a"] * (1 - df_clean["e"])
    df_clean["ad_calculated"] = df_clean["a"] * (1 + df_clean["e"])
    if "q" in df_clean.columns:
        df_clean["q_difference"] = df_clean["q"] - df_clean["q_calculated"]
    if "ad" in df_clean.columns:
        df_clean["ad_difference"] = df_clean["ad"] - df_clean["ad_calculated"]

# =========================================================
# ĐIỀU HƯỚNG
# =========================================================
pages = [
    "Tổng quan",
    "Phân tích",
    "Tương quan",
    "Mô hình hồi quy",
    "Câu hỏi thống kê"
]
with st.sidebar:
    st.divider()
    page = st.radio("Điều hướng", pages)
    st.divider()
    st.caption(f"Dữ liệu hiện tại: {len(df):,} dòng × {len(df.columns):,} cột")

# =========================================================
# TRANG 1: TỔNG QUAN
# =========================================================
if page == "Tổng quan":
    st.header("1. Tổng quan dữ liệu")
    st.write("Thông tin ban đầu và các chỉ số kiểm tra dữ liệu được xây dựng theo notebook.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng", f"{df_original.shape[0]:,}")
    c2.metric("Số cột", f"{df_original.shape[1]:,}")
    c3.metric("Giá trị thiếu", f"{int(df_original.isna().sum().sum()):,}")
    c4.metric("Hàng trùng hoàn toàn", f"{int(df_original.duplicated().sum()):,}")

    st.subheader("Xem trước dữ liệu")
    st.dataframe(df_original.head(20), use_container_width=True)

    st.subheader("Kiểu dữ liệu các cột")
    dtypes = pd.DataFrame({
        "Cột": df_original.columns,
        "Kiểu dữ liệu": [str(x) for x in df_original.dtypes],
        "Số giá trị hợp lệ": [int(df_original[c].notna().sum()) for c in df_original.columns]
    })
    st.dataframe(dtypes, use_container_width=True, hide_index=True)

    st.subheader("Ý nghĩa các cột dữ liệu")
    dictionary = pd.DataFrame({
        "Tên cột": df_original.columns,
        "Ý nghĩa": [explain_column(c) for c in df_original.columns]
    })
    st.dataframe(dictionary, use_container_width=True, hide_index=True)

    st.subheader("Kiểm tra giá trị thiếu")
    missing_table = pd.DataFrame({
        "Missing Values": df_original.isnull().sum(),
        "Missing Percent": (df_original.isnull().sum() / max(len(df_original), 1) * 100).round(3)
    }).sort_values("Missing Percent", ascending=False)
    st.dataframe(missing_table, use_container_width=True)
    if len(missing_table):
        fig, ax = plt.subplots(figsize=(10, 4))
        plot_missing = missing_table[missing_table["Missing Values"] > 0].head(20)
        if len(plot_missing):
            ax.bar(plot_missing.index.astype(str), plot_missing["Missing Percent"])
            ax.set_ylabel("Tỷ lệ thiếu (%)")
            ax.set_title("Top 20 cột có tỷ lệ giá trị thiếu cao")
            ax.tick_params(axis="x", rotation=75)
            st.pyplot(fig)
        else:
            st.success("Không phát hiện giá trị thiếu.")

    st.subheader("Kiểm tra trùng lặp")
    duplicate_metrics = [
        ("Trùng toàn bộ hàng", int(df_original.duplicated().sum())),
        ("Trùng id", int(df_original["id"].duplicated().sum()) if "id" in df_original else None),
        ("Trùng spkid", int(df_original["spkid"].duplicated().sum()) if "spkid" in df_original else None)
    ]
    cols = st.columns(3)
    for col, (label, value) in zip(cols, duplicate_metrics):
        col.metric(label, "Không có cột" if value is None else f"{value:,}")

    st.subheader("Phân bố các biến phân loại")
    cat_cols = [c for c in ["class", "neo", "pha"] if c in df_original.columns]
    if cat_cols:
        selected_cat = st.selectbox("Chọn biến phân loại", cat_cols)
        counts = df_original[selected_cat].value_counts(dropna=False).rename_axis(selected_cat).reset_index(name="Số lượng")
        st.dataframe(counts, use_container_width=True, hide_index=True)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(counts[selected_cat].astype(str), counts["Số lượng"])
        ax.set_title(f"Phân bố {selected_cat}")
        ax.set_ylabel("Số lượng")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)

    st.subheader("Thống kê mô tả")
    st.markdown("**Các biến số**")
    st.dataframe(df_clean.describe(), use_container_width=True)
    st.markdown("**Toàn bộ các biến**")
    st.dataframe(df_original.describe(include="all").transpose(), use_container_width=True)

    st.subheader("Các chỉ số kiểm tra chất lượng dữ liệu")
    checks = []
    if "diameter" in df_clean:
        checks.append(("Đường kính <= 0", safe_count(df_clean, df_clean["diameter"] <= 0)))
    if "albedo" in df_clean:
        checks.append(("Albedo ngoài [0, 1]", safe_count(df_clean, (df_clean["albedo"] < 0) | (df_clean["albedo"] > 1))))
    if "a" in df_clean:
        checks.append(("Bán trục lớn a <= 0", safe_count(df_clean, df_clean["a"] <= 0)))
    if "e" in df_clean:
        checks.append(("Độ lệch tâm e < 0", safe_count(df_clean, df_clean["e"] < 0)))
        checks.append(("Độ lệch tâm e >= 1", safe_count(df_clean, df_clean["e"] >= 1)))
    if {"diameter", "H"}.issubset(df_clean.columns):
        checks.append(("Có diameter nhưng thiếu H", safe_count(df_clean, df_clean["diameter"].notna() & df_clean["H"].isna())))
    if {"H", "diameter", "albedo"}.issubset(df_clean.columns):
        checks.append(("Đủ H, diameter, albedo", int(df_clean[["H", "diameter", "albedo"]].notna().all(axis=1).sum())))
    if checks:
        st.dataframe(pd.DataFrame(checks, columns=["Chỉ số kiểm tra", "Số dòng"]), use_container_width=True, hide_index=True)

    st.subheader("Báo cáo chuyển đổi kiểu dữ liệu")
    st.caption("Các cột số được chuyển bằng pandas.to_numeric(errors='coerce'), giống notebook.")
    st.dataframe(conversion_table, use_container_width=True, hide_index=True)

    st.subheader("Kiểm tra giá trị vô cực")
    available_numeric = [c for c in NUMERIC_COLUMNS if c in df_clean.columns]
    if available_numeric:
        inf_table = pd.DataFrame({
            "Cột": available_numeric,
            "Số giá trị vô cực": [int(np.isinf(df_clean[c].dropna()).sum()) for c in available_numeric]
        })
        st.dataframe(inf_table, use_container_width=True, hide_index=True)

    st.subheader("Kiểm tra quan hệ giữa các đại lượng quỹ đạo")
    st.latex(r"q = a(1-e) \qquad ad = a(1+e)")
    st.write("Trong đó q là khoảng cách cận nhật, ad là khoảng cách viễn nhật, a là bán trục lớn và e là độ lệch tâm.")
    diff_cols = [c for c in ["q_difference", "ad_difference"] if c in df_clean.columns]
    if diff_cols:
        st.dataframe(df_clean[diff_cols].describe(), use_container_width=True)

# =========================================================
# TRANG 2: PHÂN TÍCH
# =========================================================
elif page == "Phân tích":
    st.header("2. Phân tích dữ liệu")
    st.write("Dùng bộ lọc để quan sát phân bố và mối liên hệ giữa các nhóm tiểu hành tinh.")

    filtered = df_clean.copy()
    with st.expander("Bộ lọc dữ liệu", expanded=True):
        cat_filter_cols = [c for c in ["class", "neo", "pha"] if c in filtered.columns]
        filter_cols = st.columns(max(1, len(cat_filter_cols)))
        for i, col in enumerate(cat_filter_cols):
            vals = sorted(filtered[col].dropna().astype(str).unique().tolist())
            selected = filter_cols[i].multiselect(f"Lọc {col}", vals, default=vals)
            filtered = filtered[filtered[col].astype(str).isin(selected) | filtered[col].isna()]

        numeric_filter_cols = [c for c in ["diameter", "H", "albedo", "a", "e"] if c in filtered.columns and pd.api.types.is_numeric_dtype(filtered[c])]
        for col in numeric_filter_cols:
            values = filtered[col].dropna()
            if len(values) and values.min() < values.max():
                low, high = st.slider(
                    f"Khoảng {col}",
                    min_value=float(values.min()),
                    max_value=float(values.max()),
                    value=(float(values.min()), float(values.max()))
                )
                filtered = filtered[filtered[col].between(low, high) | filtered[col].isna()]

    st.caption(f"Kết quả sau lọc: {len(filtered):,} / {len(df_clean):,} dòng")
    a1, a2, a3 = st.columns(3)
    a1.metric("Số tiểu hành tinh", f"{len(filtered):,}")
    if "diameter" in filtered:
        a2.metric("Đường kính trung bình (km)", f"{filtered['diameter'].mean():.4g}" if filtered["diameter"].notna().any() else "N/A")
    if "H" in filtered:
        a3.metric("H trung bình", f"{filtered['H'].mean():.4g}" if filtered["H"].notna().any() else "N/A")

    st.subheader("Phân bố biến số")
    numeric_available = [c for c in NUMERIC_COLUMNS if c in filtered.columns and pd.api.types.is_numeric_dtype(filtered[c]) and filtered[c].notna().any()]
    if numeric_available:
        chosen = st.selectbox("Chọn biến để xem phân bố", numeric_available, key="hist_col")
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.hist(filtered[chosen].dropna(), bins=30)
        ax.set_title(f"Phân bố {chosen}")
        ax.set_xlabel(chosen)
        ax.set_ylabel("Tần suất")
        st.pyplot(fig)
    else:
        st.info("Không có cột số phù hợp để vẽ biểu đồ.")

    st.subheader("So sánh theo nhóm phân loại")
    if "class" in filtered.columns:
        class_counts = filtered["class"].value_counts().head(20)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(class_counts.index.astype(str), class_counts.values)
        ax.set_title("Số lượng tiểu hành tinh theo class")
        ax.set_ylabel("Số lượng")
        ax.tick_params(axis="x", rotation=45)
        st.pyplot(fig)

    st.subheader("Biểu đồ phân tán hai biến")
    scatter_candidates = [c for c in numeric_available if c not in ["q_calculated", "ad_calculated"]]
    if len(scatter_candidates) >= 2:
        sx, sy = st.columns(2)
        x_col = sx.selectbox("Trục X", scatter_candidates, index=scatter_candidates.index("H") if "H" in scatter_candidates else 0)
        y_default = scatter_candidates.index("diameter") if "diameter" in scatter_candidates and x_col != "diameter" else (1 if len(scatter_candidates) > 1 else 0)
        y_col = sy.selectbox("Trục Y", scatter_candidates, index=y_default)
        if x_col != y_col:
            plot_data = filtered[[x_col, y_col]].dropna()
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.scatter(plot_data[x_col], plot_data[y_col], alpha=0.5)
            ax.set_xlabel(x_col)
            ax.set_ylabel(y_col)
            ax.set_title(f"{y_col} theo {x_col}")
            st.pyplot(fig)
        else:
            st.info("Hãy chọn hai biến khác nhau.")
    else:
        st.info("Cần ít nhất hai biến số để vẽ biểu đồ phân tán.")

    st.subheader("Bảng dữ liệu sau lọc")
    st.dataframe(filtered, use_container_width=True)

# =========================================================
# TRANG 3: TƯƠNG QUAN
# =========================================================
elif page == "Tương quan":
    st.header("3. Phân tích tương quan giữa các biến")
    st.write("Ma trận tương quan Pearson được tính trên các cột số đã chuyển đổi kiểu dữ liệu.")
    corr_candidates = [c for c in NUMERIC_COLUMNS if c in df_clean.columns and pd.api.types.is_numeric_dtype(df_clean[c])]
    if len(corr_candidates) >= 2:
        selected_corr = st.multiselect(
            "Chọn các biến đưa vào ma trận tương quan",
            corr_candidates,
            default=[c for c in ["H", "diameter", "albedo", "e", "a", "q", "i", "moid", "per_y", "rms"] if c in corr_candidates]
        )
        if len(selected_corr) >= 2:
            corr = df_clean[selected_corr].corr(method="pearson")
            st.dataframe(corr.style.format("{:.3f}"), use_container_width=True)
            fig, ax = plt.subplots(figsize=(max(7, len(selected_corr) * 0.75), max(5, len(selected_corr) * 0.65)))
            image = ax.imshow(corr, vmin=-1, vmax=1, aspect="auto")
            ax.set_xticks(range(len(selected_corr)))
            ax.set_yticks(range(len(selected_corr)))
            ax.set_xticklabels(selected_corr, rotation=60, ha="right")
            ax.set_yticklabels(selected_corr)
            ax.set_title("Ma trận tương quan Pearson")
            fig.colorbar(image, ax=ax, label="Hệ số tương quan")
            for i in range(len(selected_corr)):
                for j in range(len(selected_corr)):
                    value = corr.iloc[i, j]
                    if pd.notna(value):
                        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
            fig.tight_layout()
            st.pyplot(fig)

            st.subheader("Xem tương quan giữa hai biến")
            c1, c2 = st.columns(2)
            x = c1.selectbox("Biến thứ nhất", selected_corr, index=0)
            y = c2.selectbox("Biến thứ hai", selected_corr, index=1)
            if x != y:
                pair = df_clean[[x, y]].dropna()
                if len(pair) >= 2:
                    r = pair[x].corr(pair[y])
                    st.metric("Hệ số tương quan Pearson", f"{r:.4f}" if pd.notna(r) else "Không xác định")
                    fig, ax = plt.subplots(figsize=(8, 4))
                    ax.scatter(pair[x], pair[y], alpha=0.45)
                    ax.set_xlabel(x)
                    ax.set_ylabel(y)
                    ax.set_title(f"Tương quan giữa {x} và {y}")
                    st.pyplot(fig)
                    if pd.notna(r):
                        if r > 0:
                            st.info("Hai biến có tương quan tuyến tính thuận trong mẫu dữ liệu.")
                        elif r < 0:
                            st.info("Hai biến có tương quan tuyến tính nghịch trong mẫu dữ liệu.")
                        else:
                            st.info("Hệ số tương quan tuyến tính bằng 0 trong mẫu dữ liệu.")
                    st.caption("Tương quan không đồng nghĩa với quan hệ nhân quả.")
                else:
                    st.warning("Không đủ cặp quan sát hợp lệ.")
            else:
                st.info("Chọn hai biến khác nhau để xem hệ số tương quan.")
        else:
            st.info("Chọn ít nhất hai biến.")
    else:
        st.warning("Không đủ cột số để tính tương quan.")

# =========================================================
# TRANG 4: HỒI QUY
# =========================================================
elif page == "Mô hình hồi quy":
    st.header("4. Mô hình hồi quy tuyến tính")
    st.write(
        "Notebook đã import LinearRegression, train_test_split, mean_squared_error và r2_score, "
        "đồng thời xác định các dòng có đủ `diameter`, `H`, `albedo` cho mục tiêu dự đoán. "
        "Trang này dùng `diameter` làm biến mục tiêu và cho phép chọn biến đầu vào."
    )
    required = ["diameter", "H", "albedo"]
    if not set(required).issubset(df_clean.columns):
        st.error("Không tìm thấy đủ các cột diameter, H và albedo trong dữ liệu.")
    else:
        complete_rows = df_clean[required].notna().all(axis=1)
        st.metric("Số dòng đủ dữ liệu H, diameter, albedo", f"{int(complete_rows.sum()):,}")
        candidate_features = [
            c for c in NUMERIC_COLUMNS
            if c in df_clean.columns and c != "diameter"
            and pd.api.types.is_numeric_dtype(df_clean[c])
            and df_clean[c].notna().any()
        ]
        default_features = [c for c in ["H", "albedo"] if c in candidate_features]
        features = st.multiselect(
            "Chọn biến đầu vào (X)",
            candidate_features,
            default=default_features
        )
        test_size = st.slider("Tỷ lệ dữ liệu kiểm tra", 0.1, 0.4, 0.2, 0.05)
        random_state = st.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)

        if features:
            model_data = df_clean[["diameter"] + features].replace([np.inf, -np.inf], np.nan).dropna()
            st.caption(f"Số dòng được dùng cho mô hình sau khi loại dòng thiếu/vô cực: {len(model_data):,}")
            if len(model_data) < 5:
                st.warning("Không đủ dữ liệu hợp lệ để chia tập huấn luyện và kiểm tra.")
            elif st.button("Huấn luyện mô hình", type="primary"):
                X = model_data[features]
                y = model_data["diameter"]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=int(random_state)
                )
                model = LinearRegression()
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                mse = mean_squared_error(y_test, predictions)
                rmse = float(np.sqrt(mse))
                r2 = r2_score(y_test, predictions)

                m1, m2, m3 = st.columns(3)
                m1.metric("MSE", f"{mse:.6g}")
                m2.metric("RMSE", f"{rmse:.6g}")
                m3.metric("R²", f"{r2:.4f}")

                st.subheader("Hệ số mô hình")
                coef_table = pd.DataFrame({
                    "Biến": features,
                    "Hệ số": model.coef_
                })
                st.dataframe(coef_table, use_container_width=True, hide_index=True)
                st.write(f"Hệ số chặn (intercept): **{model.intercept_:.6g}**")
                equation = " + ".join([f"({coef:.4g} × {name})" for coef, name in zip(model.coef_, features)])
                st.latex(r"\widehat{diameter} = " + f"{model.intercept_:.4g}" + (r" + " + equation if equation else ""))

                st.subheader("Giá trị thực tế và dự đoán")
                result = pd.DataFrame({
                    "Giá trị thực tế": y_test.to_numpy(),
                    "Giá trị dự đoán": predictions,
                    "Sai số": y_test.to_numpy() - predictions
                })
                st.dataframe(result.head(100), use_container_width=True)
                fig, ax = plt.subplots(figsize=(7, 5))
                ax.scatter(y_test, predictions, alpha=0.55)
                min_value = min(float(y_test.min()), float(np.min(predictions)))
                max_value = max(float(y_test.max()), float(np.max(predictions)))
                ax.plot([min_value, max_value], [min_value, max_value], linestyle="--")
                ax.set_xlabel("Đường kính thực tế")
                ax.set_ylabel("Đường kính dự đoán")
                ax.set_title("Thực tế và dự đoán")
                st.pyplot(fig)

                st.subheader("Phần dư")
                residuals = y_test.to_numpy() - predictions
                fig, ax = plt.subplots(figsize=(8, 4))
                ax.scatter(predictions, residuals, alpha=0.55)
                ax.axhline(0, linestyle="--")
                ax.set_xlabel("Giá trị dự đoán")
                ax.set_ylabel("Phần dư")
                ax.set_title("Biểu đồ phần dư")
                st.pyplot(fig)
        else:
            st.info("Hãy chọn ít nhất một biến đầu vào.")

    st.warning(
        "Lưu ý: Notebook mới xác định các biến và thư viện cho hồi quy, chưa quy định đầy đủ "
        "biến mục tiêu, biến đầu vào hay cách đánh giá. Cấu hình trên là cách triển khai ứng dụng "
        "được chọn rõ ràng để có thể chạy mô hình; kết quả không chứng minh quan hệ nhân quả."
    )

# =========================================================
# TRANG 5: CÂU HỎI THỐNG KÊ
# =========================================================
elif page == "Câu hỏi thống kê":
    st.header("5. Câu hỏi thống kê")
    st.write("Các câu hỏi dưới đây được trả lời bằng thống kê mô tả, đếm số lượng và lọc dữ liệu đã có trong notebook.")

    questions = [
        "Bộ dữ liệu có bao nhiêu tiểu hành tinh?",
        "Có bao nhiêu tiểu hành tinh thuộc từng nhóm class?",
        "Có bao nhiêu vật thể gần Trái Đất (NEO)?",
        "Có bao nhiêu tiểu hành tinh có khả năng gây nguy hiểm (PHA)?",
        "Đường kính trung bình, nhỏ nhất và lớn nhất là bao nhiêu?",
        "Có bao nhiêu dòng có đủ H, diameter và albedo?",
        "Các cột nào có tỷ lệ giá trị thiếu cao nhất?",
        "Có bao nhiêu hàng bị trùng hoàn toàn và trùng mã định danh?",
        "Có bao nhiêu đối tượng có độ lệch tâm e >= 1?"
    ]
    question = st.selectbox("Chọn câu hỏi muốn tìm hiểu", questions)

    if question == questions[0]:
        st.metric("Tổng số dòng", f"{len(df_original):,}")
        st.write("Số dòng được dùng làm số lượng bản ghi trong dataset; cần lưu ý một dòng tương ứng một đối tượng theo cấu trúc dữ liệu.")
    elif question == questions[1]:
        if "class" in df_clean:
            counts = df_clean["class"].value_counts(dropna=False).rename_axis("class").reset_index(name="Số lượng")
            st.dataframe(counts, use_container_width=True, hide_index=True)
            st.bar_chart(counts.set_index("class"))
        else:
            st.warning("Không có cột class.")
    elif question == questions[2]:
        if "neo" in df_clean:
            counts = df_clean["neo"].value_counts(dropna=False).rename_axis("neo").reset_index(name="Số lượng")
            st.dataframe(counts, use_container_width=True, hide_index=True)
            st.metric("Số dòng NEO = Y", f"{int((df_clean['neo'].astype(str).str.upper() == 'Y').sum()):,}")
        else:
            st.warning("Không có cột neo.")
    elif question == questions[3]:
        if "pha" in df_clean:
            counts = df_clean["pha"].value_counts(dropna=False).rename_axis("pha").reset_index(name="Số lượng")
            st.dataframe(counts, use_container_width=True, hide_index=True)
            st.metric("Số dòng PHA = Y", f"{int((df_clean['pha'].astype(str).str.upper() == 'Y').sum()):,}")
        else:
            st.warning("Không có cột pha.")
    elif question == questions[4]:
        if "diameter" in df_clean:
            stats = df_clean["diameter"].describe()
            x, y, z = st.columns(3)
            x.metric("Trung bình (km)", f"{stats.get('mean', np.nan):.6g}")
            y.metric("Nhỏ nhất (km)", f"{stats.get('min', np.nan):.6g}")
            z.metric("Lớn nhất (km)", f"{stats.get('max', np.nan):.6g}")
            st.write(stats.to_frame("diameter").T)
        else:
            st.warning("Không có cột diameter.")
    elif question == questions[5]:
        if set(["H", "diameter", "albedo"]).issubset(df_clean.columns):
            complete = int(df_clean[["H", "diameter", "albedo"]].notna().all(axis=1).sum())
            st.metric("Số dòng đủ cả ba biến", f"{complete:,}")
            st.metric("Số dòng thiếu ít nhất một biến", f"{len(df_clean) - complete:,}")
        else:
            st.warning("Không có đủ ba cột H, diameter, albedo.")
    elif question == questions[6]:
        missing = pd.DataFrame({
            "Số giá trị thiếu": df_original.isna().sum(),
            "Tỷ lệ thiếu (%)": (df_original.isna().mean() * 100).round(3)
        }).sort_values("Tỷ lệ thiếu (%)", ascending=False).head(10)
        st.dataframe(missing, use_container_width=True)
    elif question == questions[7]:
        dup_all = int(df_clean.duplicated().sum())
        dup_id = int(df_clean["id"].duplicated().sum()) if "id" in df_clean else None
        dup_spk = int(df_clean["spkid"].duplicated().sum()) if "spkid" in df_clean else None
        c1, c2, c3 = st.columns(3)
        c1.metric("Trùng toàn bộ hàng", f"{dup_all:,}")
        c2.metric("Trùng id", "Không có cột" if dup_id is None else f"{dup_id:,}")
        c3.metric("Trùng spkid", "Không có cột" if dup_spk is None else f"{dup_spk:,}")
    elif question == questions[8]:
        if "e" in df_clean:
            count = safe_count(df_clean, df_clean["e"] >= 1)
            st.metric("Số đối tượng có e >= 1", f"{count:,}")
            st.write("Theo phần giải thích trong notebook: e = 1 là quỹ đạo parabol lý tưởng; e > 1 là quỹ đạo hyperbolic.")
        else:
            st.warning("Không có cột e.")

    st.divider()
    st.subheader("Diễn giải một số khái niệm thống kê trong notebook")
    st.markdown(
        """
        - **count:** số lượng giá trị hợp lệ.
        - **mean:** giá trị trung bình.
        - **std:** độ lệch chuẩn.
        - **min / max:** giá trị nhỏ nhất / lớn nhất.
        - **25%, 50%, 75%:** các phân vị; 50% là trung vị.
        - **Missing Percent:** tỷ lệ phần trăm giá trị thiếu của cột.
        """
    )

st.divider()
st.caption("Asteroid Data Explorer | Nội dung phân tích dựa trên notebook được cung cấp.")
