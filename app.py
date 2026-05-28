import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Regression Models
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# Metrics
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="My Portfolio Streamlit | Hilmi Aji",
    page_icon="📊",
    layout="wide",
)

# =========================================================
# SESSION STATE
# =========================================================

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

html, body, [class*="css"] {
    font-family: 'Segoe UI', sans-serif;
}

/* BACKGROUND */

.stApp {
    background: linear-gradient(
        135deg,
        #020617,
        #0f172a,
        #1e293b
    );
    color: white;
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 18px;
    background-color: rgba(255,255,255,0.04);
    padding: 15px;
    border-radius: 22px;
}

.stTabs [data-baseweb="tab"] {
    height: 60px;
    border-radius: 16px;
    background-color: #1e293b;
    color: white;
    font-size: 18px;
    font-weight: 700;
    padding: 10px 28px;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        135deg,
        #2563eb,
        #38bdf8
    );
}

/* HERO */

.hero-container {

    background: linear-gradient(
        135deg,
        rgba(37,99,235,0.35),
        rgba(15,23,42,0.95)
    );

    padding: 45px;
    border-radius: 32px;
    margin-bottom: 35px;
}

.hero-title {
    font-size: 54px;
    font-weight: 800;
    color: white;
}

.hero-subtitle {
    font-size: 22px;
    color: #cbd5e1;
}

/* BUTTON */

.stButton > button {

    background: linear-gradient(
        135deg,
        #2563eb,
        #38bdf8
    );

    color: white;
    border-radius: 18px;
    border: none;
    padding: 14px 24px;
    font-size: 18px;
    font-weight: 700;
}

/* WELCOME */

.main-title {
    font-size: 72px;
    font-weight: 800;
    text-align: center;
    margin-top: 120px;
}

.highlight {
    color: #38bdf8;
}

.subtitle {
    font-size: 26px;
    text-align: center;
    color: #cbd5e1;
}

.feature-box {
    background-color: rgba(255,255,255,0.08);
    padding: 25px;
    border-radius: 20px;
    text-align: center;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# WELCOME SCREEN
# =========================================================

if not st.session_state.authenticated:

    st.markdown("""
    <div class="main-title">
        Welcome to <span class="highlight">
        Hilmi's Portfolio
        </span>
    </div>

    <div class="subtitle">
        Interactive AI Analytics Dashboard
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="feature-box">
            <h2>🏠</h2>
            <h3>House Price Prediction</h3>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="feature-box">
            <h2>🛒</h2>
            <h3>Supermarket Sales Analytics</h3>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="feature-box">
            <h2>📞</h2>
            <h3>Telco Churn Prediction</h3>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    center = st.columns([2,1,2])[1]

    with center:

        if st.button(
            "🚀 Enter Portfolio",
            use_container_width=True
        ):

            st.session_state.authenticated = True
            st.rerun()

    st.stop()

# =========================================================
# FUNCTIONS
# =========================================================

def dataset_information(df):

    st.subheader("📌 Dataset Information")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", df.shape[0])
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.subheader("📄 Dataset Preview")

    st.dataframe(df.head())

def show_basic_eda(df, page_name):

    numeric_cols = df.select_dtypes(include=np.number).columns

    if len(numeric_cols) > 0:

        st.subheader("📈 Feature Distribution")

        feature = st.selectbox(
            "Select Feature",
            numeric_cols,
            key=f"{page_name}_feature"
        )

        fig_hist = px.histogram(
            df,
            x=feature,
            nbins=30,
            title=f"Distribution of {feature}"
        )

        st.plotly_chart(
            fig_hist,
            use_container_width=True
        )

        st.subheader("🔥 Correlation Heatmap")

        corr = df[numeric_cols].corr()

        fig_corr = px.imshow(
            corr,
            text_auto=True,
            title="Correlation Matrix"
        )

        st.plotly_chart(
            fig_corr,
            use_container_width=True
        )

# =========================================================
# REGRESSION PIPELINE
# =========================================================

def regression_pipeline(df, target_column, page_name):

    st.subheader("🤖 Regression Pipeline")

    df = df.copy()

    for col in df.columns:

        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):

            df[col] = df[col].fillna("Unknown")

        elif pd.api.types.is_numeric_dtype(df[col]):

            median_value = df[col].median()

            if pd.isna(median_value):
                median_value = 0

            df[col] = df[col].fillna(median_value)

        else:

            df[col] = df[col].fillna(0)

    for col in df.columns:

        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):

            le = LabelEncoder()

            df[col] = le.fit_transform(
                df[col].astype(str)
            )

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X = X.apply(pd.to_numeric, errors="coerce")

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    y = pd.to_numeric(y, errors="coerce")
    y = y.fillna(0)

    model_option = st.selectbox(
        "Choose Regression Model",
        [
            "Linear Regression",
            "Random Forest Regressor"
        ],
        key=f"{page_name}_reg_model"
    )

    if st.button(
        "🚀 Run Prediction Pipeline",
        use_container_width=True,
        key=f"{page_name}_reg_button"
    ):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        if model_option == "Linear Regression":

            model = LinearRegression()

        else:

            model = RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )

        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)

        c1, c2, c3 = st.columns(3)

        c1.metric("RMSE", f"{rmse:.2f}")
        c2.metric("MAE", f"{mae:.2f}")
        c3.metric("R²", f"{r2:.2f}")

        results = pd.DataFrame({
            "Actual": y_test,
            "Prediction": preds
        })

        st.subheader("📄 Prediction Results")

        st.dataframe(results.head(20))

        fig_pred = px.scatter(
            results,
            x="Actual",
            y="Prediction",
            title="Actual vs Prediction"
        )

        st.plotly_chart(
            fig_pred,
            use_container_width=True
        )

        if model_option == "Random Forest Regressor":

            importance = pd.DataFrame({
                "Feature": X.columns,
                "Importance": model.feature_importances_
            })

            importance = importance.sort_values(
                by="Importance",
                ascending=False
            )

            fig_importance = px.bar(
                importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Feature Importance"
            )

            st.plotly_chart(
                fig_importance,
                use_container_width=True
            )

        csv = results.to_csv(index=False)

        st.download_button(
            label="⬇ Download Predictions",
            data=csv,
            file_name="predictions.csv",
            mime="text/csv",
            key=f"{page_name}_download"
        )

# =========================================================
# CLASSIFICATION PIPELINE
# =========================================================

def classification_pipeline(df, target_column, page_name):

    st.subheader("🤖 Classification Pipeline")

    df = df.copy()

    for col in df.columns:

        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
        ):

            df[col] = df[col].fillna("Unknown")

            le = LabelEncoder()

            df[col] = le.fit_transform(
                df[col].astype(str)
            )

        elif pd.api.types.is_numeric_dtype(df[col]):

            median_value = df[col].median()

            if pd.isna(median_value):
                median_value = 0

            df[col] = df[col].fillna(median_value)

    X = df.drop(columns=[target_column])
    y = df[target_column]

    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    y = pd.to_numeric(y, errors="coerce")
    y = y.fillna(0)

    model_option = st.selectbox(
        "Choose Classification Model",
        [
            "Logistic Regression",
            "Random Forest Classifier"
        ],
        key=f"{page_name}_clf_model"
    )

    if st.button(
        "🚀 Run Classification Pipeline",
        use_container_width=True,
        key=f"{page_name}_clf_button"
    ):

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        if model_option == "Logistic Regression":

            model = LogisticRegression(
                max_iter=1000
            )

        else:

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )

        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        accuracy = accuracy_score(y_test, preds)

        st.metric(
            "Accuracy",
            f"{accuracy:.2%}"
        )

        cm = confusion_matrix(y_test, preds)

        fig_cm = px.imshow(
            cm,
            text_auto=True,
            title="Confusion Matrix"
        )

        st.plotly_chart(
            fig_cm,
            use_container_width=True
        )

        results = pd.DataFrame({
            "Actual": y_test,
            "Prediction": preds
        })

        st.subheader("📄 Prediction Results")

        st.dataframe(results.head(20))

        csv = results.to_csv(index=False)

        st.download_button(
            label="⬇ Download Predictions",
            data=csv,
            file_name="classification_predictions.csv",
            mime="text/csv",
            key=f"{page_name}_clf_download"
        )

# =========================================================
# MAIN TITLE
# =========================================================

st.title("📊 My Portfolio Streamlit | Hilmi Aji")

# =========================================================
# TABS
# =========================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "🤖 About Me",
    "🏠 House Prices",
    "🛒 Supermarket Sales",
    "📞 Telco Churn",
])

# =========================================================
# ABOUT ME
# =========================================================

with tab1:

    st.markdown("""
    <div class="hero-container">

    <div class="hero-title">
    My Portfolio Streamlit | Hilmi Aji
    </div>

    <div class="hero-subtitle">
    Sales Professional • Machine Learning • Data Analytics
    </div>

    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns([1,3])

    with c1:

        st.image(
            "Hilmi's photo.jpeg",
            width=260
        )

    with c2:

        st.subheader("Hi, I'm Hilmi 👋")

        st.write("""
        Results-driven sales & distribution professionals with 3+ years
        of experience in FMCG-adjacent telecommunications,
        specializing in territory management, distributor leadership,
        and revenue growth.
        """)

        st.write("""
        Proven track record managing 300–600 outlets,
        3 distributor partners, and 30 salesforces field team
        across West Java generating Rp3–5 billion in monthly revenue.
        """)

        st.write("""
        Skilled in:
        - Sales Analytics
        - Market Intelligence
        - Python
        - SQL
        - Excel
        - AI & Machine Learning
        """)

    st.write("")
    st.write("")

    st.subheader("🚀 Featured Analytics Projects")

    s1, s2, s3 = st.columns(3)

    with s1:

        st.success("""
        ### 🏠 House Price Prediction
        The dataset contains information about house prices. It aims to predict the price of a house based on its features. It helps identify the factors that influence house prices. You can also explore the dataset and analyze the features.   
        """)

    with s2:

        st.success("""
        ### 🛒 Supermarket Sales Analytics
        The dataset contains information about supermarket sales. It aims to analyze the sales of products and identify the factors that influence sales. It helps identify the best-selling products and the factors that contribute to their sales.  
        """)

    with s3:

        st.success("""
        ### 📞 Telco Churn Prediction
        The dataset contains information about telco customer churn. It aims to predict whether a customer will churn or not based on their features by identifying the factors that contribute to customer churn.
        """)

# =========================================================
# HOUSE PRICE TAB
# =========================================================

with tab2:

    st.header("🏠 House Price Prediction")

    uploaded_file = st.file_uploader(
        "Upload House Price CSV",
        type=["csv"],
        key="house_upload"
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.success("✅ Custom dataset uploaded successfully!")

    else:

        df = pd.read_csv("train_house_price.csv")

    dataset_information(df)

    show_basic_eda(df, "house")

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    target_column = st.selectbox(
        "Select Target Column",
        numeric_cols,
        key="house_target"
    )

    regression_pipeline(
        df,
        target_column,
        "house"
    )

# =========================================================
# SUPERMARKET TAB
# =========================================================

with tab3:

    st.header("🛒 Supermarket Sales Analytics")

    uploaded_file = st.file_uploader(
        "Upload Supermarket CSV",
        type=["csv"],
        key="sales_upload"
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.success("✅ Custom dataset uploaded successfully!")

    else:

        df = pd.read_csv("supermarket_sales.csv")

    dataset_information(df)

    show_basic_eda(df, "sales")

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    target_column = st.selectbox(
        "Select Target Column",
        numeric_cols,
        key="sales_target"
    )

    regression_pipeline(
        df,
        target_column,
        "sales"
    )

# =========================================================
# TELCO TAB
# =========================================================

with tab4:

    st.header("📞 Customer Churn Prediction")

    uploaded_file = st.file_uploader(
        "Upload Telco CSV",
        type=["csv"],
        key="telco_upload"
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.success("✅ Custom dataset uploaded successfully!")

    else:

        df = pd.read_csv("Telco_customer_churn.csv")

    dataset_information(df)

    show_basic_eda(df, "telco")

    target_column = st.selectbox(
        "Select Target Column",
        df.columns.tolist(),
        key="telco_target"
    )

    classification_pipeline(
        df,
        target_column,
        "telco"
    )