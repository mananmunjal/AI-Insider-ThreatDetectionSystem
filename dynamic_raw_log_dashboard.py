# File: dynamic_raw_log_dashboard.py
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# Step 1: Streamlit page setup
# ----------------------------
st.set_page_config(
    page_title="Raw Log Anomaly Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.title("Raw Log Anomaly Detection Dashboard")
st.markdown("Upload a raw log CSV file, and the dashboard will preprocess and detect anomalies dynamically.")

# ----------------------------
# Step 2: File upload
# ----------------------------
uploaded_file = st.file_uploader("Upload CSV log file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Raw Data Preview")
    st.dataframe(df.head(6))

    # ----------------------------
    # Step 3: Preprocess data
    # ----------------------------
    df_processed = df.copy()
    categorical_cols = df_processed.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

    # Encode categorical columns
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        le_dict[col] = le

    all_numeric_cols = numeric_cols + categorical_cols

    # ----------------------------
    # Step 4: Anomaly Detection
    # ----------------------------
    X = df_processed[all_numeric_cols]

    # Isolation Forest
    iso_forest = IsolationForest(contamination=0.05, random_state=42)
    iso_forest.fit(X)
    df_processed["IF_Score"] = iso_forest.decision_function(X)
    df_processed["IF_Anomaly"] = iso_forest.predict(X)

    # One-Class SVM
    ocsvm = OneClassSVM(kernel='rbf', gamma='auto', nu=0.05)
    ocsvm.fit(X)
    df_processed["OCSVM_Score"] = ocsvm.decision_function(X)
    df_processed["OCSVM_Anomaly"] = ocsvm.predict(X)

    # Autoencoder
    autoencoder = MLPRegressor(hidden_layer_sizes=(16, 8, 16), activation='relu',
                               max_iter=300, random_state=42)
    autoencoder.fit(X, X)
    X_reconstructed = autoencoder.predict(X)
    df_processed["AE_Error"] = np.mean((X - X_reconstructed)**2, axis=1)
    threshold = np.percentile(df_processed["AE_Error"], 95)
    df_processed["AE_Anomaly"] = (df_processed["AE_Error"] > threshold).astype(int)

    # ----------------------------
    # Step 5: Severity Score & Final Anomaly
    # ----------------------------
    df_processed["Severity_Score"] = (
        (df_processed["IF_Anomaly"] == -1).astype(int) +
        (df_processed["OCSVM_Anomaly"] == -1).astype(int) +
        df_processed["AE_Anomaly"]
    )
    df_processed["Final_Anomaly"] = (df_processed["Severity_Score"] >= 2).astype(int)

    # Add Rank
    df_processed = df_processed.sort_values(by="Severity_Score", ascending=False).reset_index(drop=True)
    df_processed["Rank"] = np.arange(1, len(df_processed)+1)

    # ----------------------------
    # Step 6: Sidebar Filters
    # ----------------------------
    st.sidebar.header("Filters")
    min_score = st.sidebar.slider("Minimum Severity Score",
                                  int(df_processed["Severity_Score"].min()),
                                  int(df_processed["Severity_Score"].max()),
                                  int(df_processed["Severity_Score"].min()))
    show_critical_only = st.sidebar.checkbox("Show only critical anomalies", value=False)

    # Feature filter
    feature_cols = all_numeric_cols
    selected_feature = st.sidebar.selectbox("Filter by Feature (optional)", ["None"] + feature_cols)
    feature_min, feature_max = None, None
    if selected_feature != "None":
        feature_min, feature_max = st.sidebar.slider(
            f"Select range for {selected_feature}",
            float(df_processed[selected_feature].min()),
            float(df_processed[selected_feature].max()),
            (float(df_processed[selected_feature].min()), float(df_processed[selected_feature].max()))
        )

    # Apply filters
    filtered_df = df_processed[df_processed["Severity_Score"] >= min_score]
    if show_critical_only:
        filtered_df = filtered_df[filtered_df["Final_Anomaly"] == 1]
    if selected_feature != "None":
        filtered_df = filtered_df[(filtered_df[selected_feature] >= feature_min) &
                                  (filtered_df[selected_feature] <= feature_max)]

    st.subheader(f"Filtered Anomalies: {len(filtered_df)}")
    st.dataframe(filtered_df)

    # ----------------------------
    # Step 7: Interactive Plot (Plotly)
    # ----------------------------
    if not filtered_df.empty:
        fig = px.bar(
            filtered_df,
            x="Rank",
            y="Severity_Score",
            color="Final_Anomaly",
            color_discrete_map={0:'skyblue', 1:'red'},
            hover_data=filtered_df.columns,
            title="Anomaly Severity Ranking"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available for current filters.")

    # ----------------------------
    # Step 8: Optional Matplotlib Plot
    # ----------------------------
    if st.checkbox("Show Matplotlib version of the plot"):
        if not filtered_df.empty:
            plt.figure(figsize=(12,6))
            sns.barplot(
                x="Rank",
                y="Severity_Score",
                data=filtered_df,
                hue="Final_Anomaly",
                dodge=False,
                palette={0:'skyblue', 1:'red'}
            )
            plt.xticks(rotation=90)
            plt.title("Anomaly Severity Ranking (Red = Critical Alert)")
            st.pyplot(plt.gcf())
        else:
            st.warning("No data to plot.")

    # ----------------------------
    # Step 9: Download Filtered Data
    # ----------------------------
    st.markdown("### Download Filtered Data")
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download CSV",
        data=csv,
        file_name="filtered_anomalies.csv",
        mime="text/csv"
    )

    # ----------------------------
    # Step 10: Top Critical Anomalies
    # ----------------------------
    st.subheader("Top 5 Critical Anomalies")
    st.dataframe(filtered_df[filtered_df["Final_Anomaly"]==1].head())

else:
    st.info("Upload a CSV file to start anomaly detection.")
