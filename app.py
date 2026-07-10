import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config
from src.preprocessing import handle_missing, detect_outliers, describe_data
# Import các hàm huấn luyện từ src.train
from src.train import (
    scale_features, 
    train_rf, 
    train_linear, 
    train_polynomial, 
    cross_validate, 
    save_model
)
from src.evaluate import evaluate
from src.feature_importance import get_importance, analyze

st.set_page_config(page_title="Paper Print Quality Suite", layout="wide")
st.title(" 📄  Paper Print Quality — Multi-Model Analysis")
st.markdown("Xây dựng mô hình dự đoán từ toàn bộ dữ liệu")

# Khởi tạo Session State để lưu giữ kết quả khi chuyển Tab
if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.scaler = None
    st.session_state.results = None
    st.session_state.cv_scores = None
    st.session_state.importance_df = None
    st.session_state.target = None
    st.session_state.features = None
    st.session_state.y_all = None
    st.session_state.y_pred = None
    st.session_state.df = None
    st.session_state.model_type = None

# ---- SIDEBAR: CẤU HÌNH ----
with st.sidebar:
    st.header("1. Dữ liệu")
    uploaded = st.file_uploader("Upload file Excel", type=["xlsx"])
    if uploaded:
        df_raw = pd.read_excel(uploaded)
        st.success(f"Đã tải: {len(df_raw)} dòng × {len(df_raw.columns)} cột")
    
    st.header("2. Cấu hình")
    all_cols = list(df_raw.columns) if uploaded else []

    # 1. Tự động lấy tối đa 8 cột đầu tiên làm biến độc lập mặc định
    default_inputs = all_cols[:8] if uploaded else []

    input_cols = st.multiselect(
        "Biến độc lập (Independent Variable)",
        options=all_cols,
        default=default_inputs, # <-- Chỉ tự động chọn đúng 8 cột đầu tiên
    )

    # 2. Biến phụ thuộc sẽ là các cột CÒN LẠI (từ cột thứ 9 trở đi) để bạn đỡ phải tìm kiếm trong danh sách quá dài
    target_options = [c for c in all_cols if c not in input_cols] if uploaded else all_cols

    target_col = st.selectbox(
        "Biến phụ thuộc (Dependent Variable)", 
        options=target_options, 
        index=0 if target_options else None
    )

    st.header("3. Chọn Mô hình")
    model_type = st.selectbox(
        "Thuật toán sử dụng", 
        ["Linear Regression", "Polynomial Regression", "Random Forest"]
    )

    # Hiển thị tham số động tùy chỉnh theo mô hình được lựa chọn
    if model_type == "Random Forest":
        st.subheader("Tham số Random Forest")
        n_est = st.selectbox("n_estimators", [50, 100, 200], index=1)
        max_d = st.selectbox("max_depth", [None, 3, 5, 10], index=1)
        min_split = st.selectbox("min_samples_split", [2, 3, 5, 10], index=0)
        min_leaf = st.selectbox("min_samples_leaf", [1, 2, 4], index=0)
    elif model_type == "Polynomial Regression":
        st.subheader("Tham số Polynomial")
        poly_degree = st.slider("Bậc của đa thức (Degree)", min_value=2, max_value=4, value=2)
    elif model_type == "Linear Regression":
        st.info("Linear Regression là mô hình hồi quy tuyến tính cơ bản.")

    run_btn = st.button(" ▶  CHẠY PHÂN TÍCH", type="primary", use_container_width=True)

# ---- CÁC TABS HIỂN THỊ CHÍNH ----
tab_names = [" 📊  Dữ liệu", " 📈  Kết quả Phân tích", " 🎯  Dự đoán"]
tab1, tab2, tab3 = st.tabs(tab_names)

# TAB 1: XEM DỮ LIỆU ĐẦU VÀO
with tab1:
    if uploaded:
        st.subheader("Dữ liệu gốc")
        st.dataframe(df_raw, use_container_width=True)
        st.subheader("Thông tin dữ liệu")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số dòng", len(df_raw))
        c2.metric("Số cột", len(df_raw.columns))
        c3.metric("Dòng trùng", df_raw.duplicated().sum())
        c4.metric("Thiếu dữ liệu", df_raw.isnull().sum().sum())
        st.subheader("Thống kê mô tả")
        st.dataframe(describe_data(df_raw), use_container_width=True)
    else:
        st.info(" 👈  Upload file Excel ở sidebar để bắt đầu")

# TAB 2: HUẤN LUYỆN VÀ HIỂN THỊ KẾT QUẢ ĐÁNH GIÁ ĐỒNG NHẤT EXCEL
with tab2:
    if run_btn:
        if not uploaded:
            st.warning("Chưa upload file dữ liệu")
        elif not input_cols or not target_col:
            st.warning("Chọn đủ cột đầu vào và cột mục tiêu")
        else:
            with st.spinner("Đang xử lý dữ liệu theo cách tính Excel..."):
                df = handle_missing(df_raw.copy())
                
                # CÁCH TÍNH EXCEL: Dùng 100% dữ liệu để huấn luyện
                X_all = df[input_cols].copy()
                y_all = df[target_col].copy()
                
                # Chuẩn hóa StandardScaler để tính toán hệ số Beta Weight chính xác
                X_all_s, _, scaler = scale_features(X_all, X_all) 
                
                importance_table = None
                
                # Lựa chọn mô hình thích hợp
                if model_type == "Linear Regression":
                    best_model = train_linear(X_all_s, y_all)
                    # Tính độ quan trọng dựa vào Trị tuyệt đối của Hệ số hồi quy chuẩn hóa (Beta weights)
                    coefficients = best_model.coef_
                    abs_coefs = np.abs(coefficients)
                    total_abs = np.sum(abs_coefs) if np.sum(abs_coefs) != 0 else 1
                    
                    importance_table = pd.DataFrame({
                        "Tính chất giấy": input_cols,
                        "Hệ số hồi quy (Beta)": coefficients,
                        "Mức độ ảnh hưởng thực tế": abs_coefs,
                        "Phần trăm (%)": np.round((abs_coefs / total_abs) * 100, 2)
                    }).sort_values(by="Mức độ ảnh hưởng thực tế", ascending=False)
                    
                elif model_type == "Polynomial Regression":
                    best_model = train_polynomial(X_all_s, y_all, degree=poly_degree)
                    # Tính Permutation Importance để đo lường mức độ ảnh hưởng thực tế của từng biến gốc
                    perm_importance = permutation_importance(best_model, X_all_s, y_all, n_repeats=10, random_state=42)
                    imp_means = perm_importance.importances_mean
                    total_imp = np.sum(imp_means) if np.sum(imp_means) != 0 else 1

                    importance_table = pd.DataFrame({
                        "Tính chất giấy": input_cols,
                        "Permutation importance (Mức độ ảnh hưởng thực tế)": imp_means,
                        "Phần trăm (%)": np.round((imp_means / total_imp) * 100, 2)
                    }).sort_values(by="Permutation importance (Mức độ ảnh hưởng thực tế)", ascending=False)
                    

                elif model_type == "Random Forest":
                    params = {
                        "n_estimators": n_est, "max_depth": max_d,
                        "min_samples_split": min_split, "min_samples_leaf": min_leaf,
                        "random_state": 42,
                    }
                    best_model = train_rf(X_all_s, y_all, params)
                    imp_dict = get_importance(best_model, input_cols)
                    total_imp = sum(imp_dict.values()) if sum(imp_dict.values()) != 0 else 1
                    
                    importance_table = pd.DataFrame({
                        "Tính chất giấy": list(imp_dict.keys()),
                        "Feature Importance (Mức độ ảnh hưởng thực tế)": list(imp_dict.values()),
                        "Phần trăm (%)": np.round([v / total_imp * 100 for v in imp_dict.values()], 2)
                    }).sort_values(by="Feature Importance (Mức độ ảnh hưởng thực tế)", ascending=False)

                # Dự đoán trên chính tập học (Giống Excel)
                y_pred = best_model.predict(X_all_s)
                results_dict = evaluate(y_all, y_pred, target_col)
                
                # Thử nghiệm Cross-Validation kiểm chứng độc lập
                try:
                    cv_scores = cross_validate(best_model, X_all_s, y_all)
                except:
                    cv_scores = np.array([0.0])

                # Lưu trữ kết quả vào Session State
                st.session_state.model = best_model
                st.session_state.scaler = scaler
                st.session_state.results = results_dict
                st.session_state.cv_scores = cv_scores
                st.session_state.importance_df = importance_table
                st.session_state.target = target_col
                st.session_state.features = input_cols
                st.session_state.y_all = y_all
                st.session_state.y_pred = y_pred
                st.session_state.df = df
                st.session_state.model_type = model_type

    # CHỈ HIỂN THỊ GIAO DIỆN KHI ĐÃ CÓ KẾT QUẢ TRONG SESSION STATE
    if st.session_state.results is not None:
        r = st.session_state.results
        cv = st.session_state.cv_scores
        imp_df = st.session_state.importance_df
        df_disp = st.session_state.df
        y_all = st.session_state.y_all
        y_pred = st.session_state.y_pred
        target_col = st.session_state.target
        input_cols = st.session_state.features
        current_model_type = st.session_state.model_type

        st.subheader(f" ✅  Kết quả đánh giá ({current_model_type}) — Chế độ toàn bộ dữ liệu")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("R² Score", f"{r['R2']:.4f}")
        m2.metric("RMSE", f"{r['RMSE']:.2f}")
        m3.metric("MAE", f"{r['MAE']:.2f}")
        m4.metric("MAPE", f"{r['MAPE']}%" if r.get("MAPE") and r["MAPE"] != "N/A" else "N/A")

        # YÊU CẦU 1: XÁC ĐỊNH YẾU TỐ ẢNH HƯỞNG NHIỀU NHẤT
        st.subheader(" 📊  Xếp hạng mức độ ảnh hưởng của các đặc tính giấy")
        if imp_df is not None:
            st.dataframe(imp_df, hide_index=True, use_container_width=True)
            
            # Vẽ biểu đồ thanh ngang độ quan trọng đồng bộ theo Phần trăm (%) cho tất cả mô hình
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(imp_df)))

            # Ép kiểu dữ liệu phần trăm về dạng float để matplotlib không bị lỗi hiển thị
            y_labels = imp_df["Tính chất giấy"].astype(str)
            x_values = imp_df["Phần trăm (%)"].astype(float)

            # Vẽ biểu đồ thanh ngang
            bars = ax.barh(y_labels, x_values, color=colors, edgecolor="grey", alpha=0.8)
            ax.invert_yaxis()  # Đảo ngược trục Y để yếu tố quan trọng nhất nằm ở TRÊN CÙNG
            
            # Hiển thị số phần trăm cụ thể ngay trên đầu mỗi thanh biểu đồ
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', 
            va='center', ha='left', fontsize=9, fontweight='bold', color='#333333')
            
            # Định dạng các trục và lưới
            ax.set_xlabel("Tỷ trọng đóng góp / Mức độ ảnh hưởng (%)", fontsize=11, fontweight="bold")
            ax.set_title(f"Biểu đồ Tỷ trọng Ảnh hưởng — {current_model_type}", fontsize=12, fontweight="bold", pad=15)
            ax.set_xlim(0, 115) # Tạo khoảng trống bên phải để hiển thị chữ chữ % không bị tràn
            ax.grid(True, axis='x', linestyle=":", alpha=0.6)

            # Xuất biểu đồ ra Streamlit
            st.pyplot(fig)
            plt.close()

            # Thông báo tự động yếu tố đứng đầu
            top_feature = imp_df.iloc[0]["Tính chất giấy"]
            top_percentage = imp_df.iloc[0]["Phần trăm (%)"]
            st.success(f"📌 **Kết luận phân tích:** Đặc tính **{top_feature}** là yếu tố có sức ảnh hưởng mạnh nhất đến chất lượng màu in **{target_col}**, chiếm tỷ trọng đóng góp **{top_percentage}%** trong cấu trúc mô hình.")
        else:
            st.info("Mô hình Polynomial Regression sử dụng tổ hợp bậc cao nên không bóc tách tuyến tính riêng biệt từng yếu tố đầu vào.")



        # YÊU CẦU 2: VẼ BIỂU ĐỒ TÁN XẠ CHI TIẾT KÈM ĐƯỜNG XU HƯỚNG THEO ĐÚNG BẢN CHẤT MÔ HÌNH
        st.subheader(" 📉  Biểu đồ xu hướng chi tiết của từng tính chất giấy")
        st.markdown("Biểu đồ thể hiện mối quan hệ thực nghiệm và cách mô hình học đường xu hướng từ dữ liệu.")

        for col in input_cols:
            x_data = df_disp[col]
            y_data = df_disp[target_col]
            
            # Tạo một khung hình độc lập cho từng biến
            fig, ax = plt.subplots(figsize=(9, 5))
            
            # 1. Vẽ các điểm dữ liệu thực tế (Scatter)
            ax.scatter(x_data, y_data, alpha=0.6, color="#1f77b4", edgecolors="w", s=50, label="Mẫu thực nghiệm")
            
            # 2. Tính toán và vẽ đường xu hướng dựa trên loại mô hình đang sử dụng
            if len(x_data) > 1:
                if current_model_type == "Random Forest":
                    # Sắp xếp x_data để đường vẽ của Random Forest không bị đan chéo rối mắt
                    sort_idx = np.argsort(x_data)
                    x_sorted = x_data.iloc[sort_idx]
                    y_pred_sorted = y_pred[sort_idx]
                    
                    # Vẽ đường dự đoán thực tế của Random Forest (thể hiện tính phi tuyến)
                    ax.plot(x_sorted, y_pred_sorted, color="#ff7f0e", linestyle="-", linewidth=2.5, 
                            label="Xu hướng học bởi Random Forest")
                    
                elif current_model_type == "Polynomial Regression":
                    poly_coefs = np.polyfit(x_data, y_data, poly_degree)
                    poly_trend = np.poly1d(poly_coefs)
                    x_smooth = np.linspace(x_data.min(), x_data.max(), 200)
                    
                    if poly_degree == 2:
                        eq_text = f"y = {poly_coefs[0]:.4f}x² + {poly_coefs[1]:.4f}x + {poly_coefs[2]:.4f}"
                    elif poly_degree == 3:
                        eq_text = f"y = {poly_coefs[0]:.4f}x³ + {poly_coefs[1]:.4f}x² + {poly_coefs[2]:.4f}x + {poly_coefs[3]:.4f}"
                    else:
                        eq_text = f"Đa thức bậc {poly_degree}"
                        
                    ax.plot(x_smooth, poly_trend(x_smooth), color="red", linestyle="--", linewidth=2.5, 
                            label=f"Trendline Đa thức ({eq_text})")
                    
                else: # Linear Regression
                    poly_coefs = np.polyfit(x_data, y_data, 1)
                    poly_trend = np.poly1d(poly_coefs)
                    x_smooth = np.linspace(x_data.min(), x_data.max(), 200)
                    
                    ax.plot(x_smooth, poly_trend(x_smooth), color="red", linestyle="--", linewidth=2.5, 
                            label=f"Trendline Tuyến tính (y = {poly_coefs[0]:.4f}x + {poly_coefs[1]:.4f})")
            
            # Định dạng nhãn và lưới đồ thị theo chuẩn báo cáo
            ax.set_xlabel(f"Thuộc tính giấy: {col}", fontsize=11, fontweight="bold")
            ax.set_ylabel(target_col, fontsize=11, fontweight="bold")
            ax.set_title(f"Mối quan hệ: {col} vs {target_col} ({current_model_type})", fontsize=12, fontweight="bold", color="#0e1117")
            ax.grid(True, linestyle=":", alpha=0.6)
            ax.legend(loc="best", fontsize=10)
            
            # Xuất trực tiếp biểu đồ này ra màn hình giao diện Web
            st.pyplot(fig)
            plt.close() # Giải phóng bộ nhớ tránh xung đột đồ thị tiếp theo

        st.divider()

    else:
        st.info(" 👈  Chọn cấu hình và bấm 'CHẠY PHÂN TÍCH' ở sidebar để hiển thị kết quả")

# TAB 3: DỰ ĐOÁN THỰC TẾ
with tab3:
    st.subheader(" 🎯  Dự đoán chất lượng in")
    if st.session_state.model is None:
        st.info("Chạy phân tích ở tab 'Kết quả' trước để có mô hình dự đoán")
    else:
        model = st.session_state.model
        scaler = st.session_state.scaler
        features = st.session_state.features
        target = st.session_state.target
        
        st.markdown("Nhập các thông số thực nghiệm của giấy:")
        input_vals = {}
        cols = st.columns(3)
        for i, feat in enumerate(features):
            with cols[i % 3]:
                input_vals[feat] = st.number_input(feat, value=0.0, format="%.4f")
                
        if st.button(" 🔮  Dự đoán", type="primary"):
            X_input = pd.DataFrame([input_vals])
            if scaler:
                X_scaled = pd.DataFrame(scaler.transform(X_input), columns=X_input.columns)
            else:
                X_scaled = X_input
            pred = model.predict(X_scaled)[0]
            st.success(f"### Kết quả dự đoán ({st.session_state.model_type}): **{target} = {pred:,.2f}**")
    
    #Dự đoán hàng loạt
    st.divider()
    st.subheader(" 📂  Dự đoán hàng loạt (Tải file Excel .xlsx)")
    batch_file = st.file_uploader("Upload file Excel (.xlsx) chứa các cột đặc tính giấy để dự đoán", type=["xlsx"])
    if batch_file and batch_file is not None:
            try:
                df_batch = pd.read_excel(batch_file)
                missing = [c for c in features if c not in df_batch.columns]
                if missing:
                    st.error(f"File excel thiếu các cột thuộc tính sau: {missing}")
                else:
                    X_batch = df_batch[features]
                    X_batch_s = pd.DataFrame(scaler.transform(X_batch), columns=X_batch.columns) if scaler else X_batch
                    preds = model.predict(X_batch_s)
                    
                    # Thêm cột kết quả dự đoán vào dataframe
                    df_batch["Predicted_" + target] = preds
                    st.success(" Đã hoàn thành dự đoán hàng loạt! Dưới đây là bảng kết quả xem trước:")
                    st.dataframe(df_batch, use_container_width=True)
                    
                    # Hàm chuyển đổi DataFrame sang file Excel (.xlsx) ở dạng Bytes định dạng tải về
                    import pandas as pd
                    import io
        
                    buffer = io.BytesIO()
                    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
                        df_batch.to_excel(writer, index=False, sheet_name="Predictions")
                    buffer.seek(0)
                    
                    st.download_button(
                        label=" 📥  Tải kết quả dự đoán (.xlsx)", 
                        data=buffer, 
                        file_name="predictions_output.xlsx", 
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                    )
            except Exception as e:
                st.error(f"Đã xảy ra lỗi trong quá trình xử lý file Excel: {e}")

st.markdown("---")
st.caption("Paper Print Quality Suite — Multi-Model Suite")
