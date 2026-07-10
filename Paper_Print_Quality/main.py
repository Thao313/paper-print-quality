import streamlit as st
import pandas as pd
import numpy as np
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import config
from src.preprocessing import handle_missing, detect_outliers, describe_data
from src.train import split_data, scale_features, train_rf, grid_search_cv, cross_validate, save_model
from src.evaluate import evaluate
from src.feature_importance import get_importance, save_importance, analyze

st.set_page_config(page_title="Paper Print Quality RF", layout="wide")
st.title(" 📄  Paper Print Quality — Multi-Model Analysis")
st.markdown("Nghiên cứu ảnh hưởng của các đặc tính giấy đến chất lượng in Offset tờ rời")

# --- KHỞI TẠO STATE LƯU TRỮ ---
if "models_dict" not in st.session_state:
    st.session_state.models_dict = {}
    st.session_state.scaler = None
    st.session_state.all_results = None
    st.session_state.cv_scores = None
    st.session_state.importance = None
    st.session_state.target = None
    st.session_state.features = None
    st.session_state.y_test = None
    st.session_state.y_pred = None
    st.session_state.df = None

# --- SIDEBAR: CẤU HÌNH DỮ LIỆU & THAM SỐ MÔ HÌNH ---
with st.sidebar:
    st.header("1. Dữ liệu")
    uploaded = st.file_uploader("Upload file Excel", type=["xlsx"])
    df_raw = None
    if uploaded:
        df_raw = pd.read_excel(uploaded)
        st.success(f"Đã tải: {len(df_raw)} dòng × {len(df_raw.columns)} cột")

    st.header("2. Cấu hình")
    all_cols = list(df_raw.columns) if uploaded else []
    input_cols = st.multiselect(
        "Biến độc lập (Independent Variable)",
        options=all_cols,
        default=[c for c in config.INPUT_FEATURES if c in all_cols] if uploaded else [],
    )
    target_col = st.selectbox("Biến phụ thuộc (Dependent Variable)", options=all_cols, index=0 if all_cols else None)

    st.header("3. Tham số RF")
    n_est = st.selectbox("n_estimators", [50, 100, 200], index=1)
    max_d = st.selectbox("max_depth", [None, 5, 10, 15, 20, 30], index=0)
    min_split = st.selectbox("min_samples_split", [2, 3, 5, 10], index=0)
    min_leaf = st.selectbox("min_samples_leaf", [1, 2, 4], index=0)

    st.header("4. Tham số Đa thức")
    poly_deg = st.slider("Bậc đa thức (Polynomial Degree)", min_value=1, max_value=3, value=2)

    run_btn = st.button(" ▶  CHẠY PHÂN TÍCH", type="primary", use_container_width=True)

# --- KHỞI TẠO CÁC TABS ---
tab_names = [" 📊  Dữ liệu", " 📈  Kết quả", " 🎯  Dự đoán"]
tab1, tab2, tab3 = st.tabs(tab_names)

# --- TAB 1: DỮ LIỆU ---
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

# --- TAB 2: KẾT QUẢ ---
with tab2:
    if not run_btn and st.session_state.all_results is None:
        st.info(" 👈  Chọn cấu hình và bấm 'CHẠY PHÂN TÍCH' ở sidebar")
    elif run_btn:
        if not uploaded:
            st.warning("Chưa upload file dữ liệu")
        elif not input_cols or not target_col:
            st.warning("Chọn đủ cột đầu vào và cột mục tiêu")
        else:
            with st.spinner("Đang phân tích và so sánh các mô hình..."):
                df = handle_missing(df_raw.copy())
                X_tr, X_te, y_tr, y_te = split_data(df, input_cols, target_col)
                X_tr_s, X_te_s, scaler = scale_features(X_tr, X_te)

                # Tham số Random Forest từ Sidebar của bạn
                params = {
                    "n_estimators": n_est, 
                    "max_depth": max_d,
                    "min_samples_split": min_split, 
                    "min_samples_leaf": min_leaf,
                    "random_state": 42,
                }

                # Import các hàm huấn luyện từ src.train của bạn
                from src.train import train_linear, train_polynomial, train_rf
                
                # Huấn luyện 3 mô hình
                model_li = train_linear(X_tr_s, y_tr)
                model_poly = train_polynomial(X_tr_s, y_tr, degree=poly_deg)
                model_rf = train_rf(X_tr_s, y_tr, params)

                # Chạy GridSearch CV và Cross Validation cho mô hình tốt nhất dựa trên RF của bạn
                best_model, best_params = grid_search_cv(X_tr_s, y_tr)
                cv_scores = cross_validate(best_model, X_tr_s, y_tr)

                # Dự đoán trên tập kiểm tra
                pred_li = model_li.predict(X_te_s)
                pred_poly = model_poly.predict(X_te_s)
                y_pred = best_model.predict(X_te_s) # Kết quả từ mô hình tối ưu RF

                # Đánh giá chỉ số lỗi
                res_li = evaluate(y_te, pred_li, "Linear Regression")
                res_poly = evaluate(y_te, pred_poly, "Polynomial Regression")
                results = evaluate(y_te, y_pred, "Random Forest")
                
                importance = get_importance(best_model, input_cols)

                # Gộp kết quả thành bảng so sánh hiệu năng
                summary_data = [
                    {"Mô hình": "Linear Regression", "R² Score": res_li["R2"], "RMSE": res_li["RMSE"], "MAE": res_li["MAE"], "MAPE": res_li["MAPE"]},
                    {"Mô hình": "Polynomial Regression", "R² Score": res_poly["R2"], "RMSE": res_poly["RMSE"], "MAE": res_poly["MAE"], "MAPE": res_poly["MAPE"]},
                    {"Mô hình": "Random Forest", "R² Score": results["R2"], "RMSE": results["RMSE"], "MAE": results["MAE"], "MAPE": results["MAPE"]}
                ]

                # Cập nhật Session State
                st.session_state.models_dict = {
                    "Linear Regression": model_li,
                    "Polynomial Regression": model_poly,
                    "Random Forest": best_model
                }
                st.session_state.scaler = scaler
                st.session_state.all_results = pd.DataFrame(summary_data)
                st.session_state.cv_scores = cv_scores
                st.session_state.importance = importance
                st.session_state.target = target_col
                st.session_state.features = input_cols
                st.session_state.y_test = y_te
                st.session_state.y_pred = y_pred
                st.session_state.df = df

    # Hiển thị giao diện kết quả khi đã có dữ liệu trong session_state
    if st.session_state.all_results is not None:
        st.subheader(" ✅  Bảng so sánh hiệu năng các mô hình")
        df_res = st.session_state.all_results
        st.dataframe(
            df_res.style.highlight_max(subset=["R² Score"], color="lightgreen")
            .highlight_min(subset=["RMSE", "MAE"], color="lightcoral"),
            use_container_width=True, hide_index=True
        )

        cv = st.session_state.cv_scores
        st.caption(f"Cross Validation của Random Forest (5-fold): Mean R² = {cv.mean():.4f} ± {cv.std():.4f}")

        # 1. Vẽ biểu đồ so sánh trực quan hiệu năng các mô hình
        st.subheader(" 📈  Biểu đồ trực quan so sánh các chỉ số hiệu suất")
        fig_comp, (ax_r2, ax_rmse) = plt.subplots(1, 2, figsize=(14, 5))
        
        ax_r2.bar(df_res["Mô hình"], df_res["R² Score"], color=["#3498db", "#9b59b6", "#2ecc71"], width=0.35)
        ax_r2.set_title("So sánh Chỉ số R² (Càng cao càng tốt)")
        ax_r2.set_ylabel("R² Score")
        ax_r2.axhline(0, color="red", linestyle="--", alpha=0.5)
        ax_r2.grid(axis='y', linestyle='--', alpha=0.5)

        ax_rmse.bar(df_res["Mô hình"], df_res["RMSE"], color=["#e74c3c", "#e67e22", "#16a085"], width=0.35)
        ax_rmse.set_title("So sánh Sai số RMSE (Càng thấp càng tốt)")
        ax_rmse.set_ylabel("RMSE")
        ax_rmse.grid(axis='y', linestyle='--', alpha=0.5)
        
        st.pyplot(fig_comp)
        plt.close()

        # 2. Đánh giá mức độ ảnh hưởng (Feature Importance) từ Random Forest gốc của bạn
        st.subheader(" 📊  Feature Importance (Mô hình Random Forest)")
        imp = st.session_state.importance
        sorted_imp = dict(sorted(imp.items(), key=lambda x: x[1], reverse=True))
        imp_df = pd.DataFrame(list(sorted_imp.items()), columns=["Tính chất giấy", "Mức độ ảnh hưởng"])
        imp_df["Phần trăm"] = (imp_df["Mức độ ảnh hưởng"] / imp_df["Mức độ ảnh hưởng"].sum() * 100).round(2)
        st.dataframe(imp_df, hide_index=True, use_container_width=True)

        fig_imp, ax_imp = plt.subplots(figsize=(8, 4))
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(sorted_imp)))
        ax_imp.barh(list(sorted_imp.keys()), list(sorted_imp.values()), color=colors[::-1])
        ax_imp.invert_yaxis()
        ax_imp.set_xlabel("Importance")
        st.pyplot(fig_imp)
        plt.close()
        st.info(f" 📌  **{list(sorted_imp.keys())[0]}** là yếu tố ảnh hưởng nhất ({imp_df.iloc[0]['Phần trăm']}%) đến chất lượng màu in.")

        # 3. Phần vẽ các đồ thị phân tích chuyên sâu gốc của bạn
        st.subheader(" 📈  Biểu đồ phân tích mô hình Random Forest")
        cols = st.columns(3)
        df_disp = st.session_state.df
        input_cols = st.session_state.features
        target_col = st.session_state.target
        y_te = st.session_state.y_test
        y_pred = st.session_state.y_pred

        with cols[0]: # Biểu đồ nhiệt tương quan
            fig, ax = plt.subplots(figsize=(8, 6))
            corr = df_disp[input_cols + [target_col]].corr()
            try:
                import seaborn as sns
                mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
                sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
            except:
                ax.imshow(corr, cmap="RdBu_r", aspect="auto")
            ax.set_title("Correlation Heatmap")
            st.pyplot(fig)
            plt.close()

        with cols[1]: # Biểu đồ thực tế vs dự đoán
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.scatter(y_te, y_pred, alpha=0.6)
            lo, hi = min(y_te.min(), y_pred.min()), max(y_te.max(), y_pred.max())
            ax.plot([lo, hi], [lo, hi], "r--")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title("Actual vs Predicted")
            st.pyplot(fig)
            plt.close()

        with cols[2]: # Biểu đồ sai số dư
            fig, ax = plt.subplots(figsize=(8, 6))
            res = y_te - y_pred
            ax.scatter(y_pred, res, alpha=0.6)
            ax.axhline(0, color="r", ls="--")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residuals")
            ax.set_title("Residual Plot")
            st.pyplot(fig)
            plt.close()

        # 4. Tương quan từng tính chất với target
        st.subheader(" 📉  Tương quan từng tính chất với target")
        n_feat = len(input_cols)
        ncols_scatter = 3
        nrows_scatter = int(np.ceil(n_feat / ncols_scatter))
        fig, axes = plt.subplots(nrows_scatter, ncols_scatter, figsize=(5*ncols_scatter, 4*nrows_scatter))
        axes = axes.flatten() if nrows_scatter > 1 else (axes if ncols_scatter > 1 else [axes])
        for i, col in enumerate(input_cols):
            axes[i].scatter(df_disp[col], df_disp[target_col], alpha=0.5, s=15)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel(target_col)
        for j in range(i+1, len(axes)):
            fig.delaxes(axes[j])
        fig.tight_layout()
        st.pyplot(fig)
        plt.close()
        
        analyze(imp)

# --- TAB 3: DỰ ĐOÁN ---
with tab3:
    st.subheader(" 🎯  Dự đoán chất lượng in")
    if not st.session_state.models_dict:
        st.info("Chạy phân tích ở tab 'Kết quả' trước để có mô hình dự đoán")
    else:
        # Lựa chọn mô hình bất kỳ trong 3 mô hình để dự đoán
        selected_model_name = st.selectbox("Chọn mô hình dùng để dự đoán:", options=list(st.session_state.models_dict.keys()), index=2)
        
        model = st.session_state.models_dict[selected_model_name]
        scaler = st.session_state.scaler
        features = st.session_state.features
        target = st.session_state.target

        st.markdown("Nhập các thông số của giấy:")
        input_vals = {}
        cols = st.columns(3)
        for i, feat in enumerate(features):
            with cols[i % 3]:
                input_vals[feat] = st.number_input(feat, value=0.0, format="%.4f")
                
        if st.button(" 🔮  Dự đoán", type="primary"):
            X_input = pd.DataFrame([input_vals])
            X_scaled = pd.DataFrame(scaler.transform(X_input), columns=X_input.columns) if scaler else X_input
            pred = model.predict(X_scaled)[0]
            st.success(f"### Kết quả dự đoán bằng {selected_model_name}: **{target} = {pred:,.4f}**")
            
        st.divider()
        st.subheader("Dự đoán hàng loạt (tải file CSV)")
        batch_file = st.file_uploader("Upload file CSV có các cột features", type=["csv"])
        if batch_file and batch_file is not None:
            try:
                df_batch = pd.read_csv(batch_file)
                missing = [c for c in features if c not in df_batch.columns]
                if missing:
                    st.error(f"Thiếu cột: {missing}")
                else:
                    X_batch = df_batch[features]
                    X_batch_s = pd.DataFrame(scaler.transform(X_batch), columns=X_batch.columns) if scaler else X_batch
                    preds = model.predict(X_batch_s)
                    df_batch["Predicted_" + target] = preds
                    st.dataframe(df_batch, use_container_width=True)
                    csv = df_batch.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(" 📥  Tải kết quả CSV", data=csv, file_name="predictions.csv", mime="text/csv")
            except Exception as e:
                st.error(f"Lỗi: {e}")

st.markdown("---")
st.caption("Paper Print Quality RF — Random Forest Regression")