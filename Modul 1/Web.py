import streamlit as st
import pandas as pd
import seaborn as sns
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier # Import Decision Tree Classifier 
from sklearn.model_selection import train_test_split # Import train_test_split function 
from sklearn import metrics #Import scikit-learn metrics module for accuracy calculation
from sklearn.tree import export_graphviz
from sklearn.tree import plot_tree
from sklearn.ensemble import RandomForestClassifier

from Modul_1 import X_train

# Konfigurasi Halaman
st.set_page_config(page_title="Aplikasi Prediksi Kesehatan", layout="wide")

# --- FUNGSI LOAD DATA ---
def load_data(option):
    if option == "Diabetes":
        df = pd.read_csv('diabetes.csv')
        target = 'Outcome'
        labels = {1: "Positif Diabetes", 0: "Negatif Diabetes"}
    else:
        df = pd.read_csv('heart_v2.csv')
        target = 'heart disease'
        labels = {1: "Berisiko Penyakit Jantung", 0: "Jantung Sehat"}
    return df, target, labels

# --- SIDEBAR ---
st.sidebar.title("🩺 Menu Utama")
dataset_option = st.sidebar.selectbox("Pilih Jenis Data:", ["Diabetes", "Penyakit Jantung"])
menu_option = st.sidebar.radio("Pilih Mode:", ["Visualisasi & Analisis", "Input Data Prediksi"])

# Memuat data berdasarkan pilihan
df, target_col, target_labels = load_data(dataset_option)
X = df.drop(columns=[target_col])
y = df[target_col]

# Melatih model secara singkat (Random Forest)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.7, random_state=42) 
X_train.shape, X_test.shape 
# Create Decision Tree classifer object 
clf = DecisionTreeClassifier(criterion="entropy", max_depth=3)
 
# Train Random Forest Classifer
clf = clf.fit(X_train,y_train)
rf = RandomForestClassifier(random_state=42, n_jobs=-1)
classifier_rf = RandomForestClassifier(random_state=42, n_jobs=-1, max_depth=5, n_estimators=100, oob_score=True)
classifier_rf.fit(X_train, y_train)
params = { 
    'max_depth': [2,3,5,10,20],
    'min_samples_leaf': [5,10,20,50,100,200],
    'n_estimators': [10,25,30,50,100,200]
}

# --- HALAMAN 1: VISUALISASI ---
if menu_option == "Visualisasi & Analisis":
    st.title(f"📊 Analisis Dataset {dataset_option}")
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("5 Data Teratas")
        st.dataframe(df.head())
    with col2:
        st.subheader("Statistik Data")
        st.write(df.describe())

    st.divider()
    if dataset_option == "Diabetes":
        st.subheader("🌲 Visualisasi Model Decision Tree (Diabetes)")
        
        # Kolom untuk menampilkan 2 model berdampingan
        col_tree1, col_tree2 = st.columns(2)
        
        with col_tree1:
            # Model Lama (Tanpa Tuning)
            # Pastikan variabel 'feature_cols' sudah didefinisikan sebelumnya
            st.image('diabetes-model-dt_lama.png', caption='Sebelum Hyperparameter Tuning')
            
        with col_tree2:
            # Model Baru (Max Depth = 3)
            st.image('diabetes-model-dt_baru.png', caption='Setelah Hyperparameter Tuning (Max Depth=3)')

    elif dataset_option == "Penyakit Jantung":
        st.subheader("🌳 Visualisasi Salah Satu Pohon pada Random Forest (Jantung)")
        
        # Menampilkan plot_tree dari estimator terbaik (rf_best)
        # Pastikan proses GridSearchCV sudah berjalan sebelum bagian ini
        fig_rf, ax_rf = plt.subplots(figsize=(20, 10)) # Ukuran disesuaikan agar tidak terlalu berat
        grid_search = GridSearchCV(estimator=rf, param_grid=params, cv = 4, n_jobs=-1, verbose=1, scoring="accuracy")
        grid_search.fit(X_train, y_train)
        print(grid_search.best_score_)
        rf_best = grid_search.best_estimator_
        print(rf_best)
        plot_tree(rf_best.estimators_[5], 
                  feature_names=X.columns, 
                  class_names=['No Disease', 'Disease'], 
                  filled=True, 
                  ax=ax_rf)
        
        st.pyplot(fig_rf)
        st.info("Catatan: Ini adalah visualisasi pohon ke-5 dari total pohon di model Random Forest Anda.")
    # st.subheader("Korelasi Fitur")
    # fig, ax = plt.subplots(figsize=(10, 5))
    # sns.heatmap(df.corr(), annot=True, cmap='RdYlGn', ax=ax)
    # st.pyplot(fig)

# --- HALAMAN 2: INPUT PREDIKSI ---
else:
    st.title(f"🔍 Prediksi Mandiri: {dataset_option}")
    st.info("Silahkan isi nilai di bawah ini untuk melihat hasil prediksi.")

    # Membuat Form Input
    with st.form("prediction_form"):
        st.subheader("Masukkan Data Pasien:")
        
        # Mengatur input dalam kolom agar rapi
        input_values = {}
        cols = st.columns(3)
        
        for i, col_name in enumerate(X.columns):
            with cols[i % 3]:
                # Menentukan range input berdasarkan data asli agar user punya gambaran
                min_val = float(df[col_name].min())
                max_val = float(df[col_name].max())
                mean_val = float(df[col_name].mean())
                
                input_values[col_name] = st.number_input(
                    f"{col_name}", 
                    min_value=min_val, 
                    max_value=max_val, 
                    value=mean_val,
                    help=f"Range: {min_val} - {max_val}"
                )
        
        # Tombol submit form
        submitted = st.form_submit_button("Cek Hasil Prediksi")

    if submitted:
        # Proses Prediksi
        input_df = pd.DataFrame([input_values])
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][prediction]

        st.divider()
        
        # Menampilkan Hasil
        if (dataset_option == "Diabetes" and prediction == 1) or (dataset_option == "Penyakit Jantung" and prediction == 1):
            st.error(f"### HASIL: {target_labels[prediction]}")
        else:
            st.success(f"### HASIL: {target_labels[prediction]}")
            
        st.write(f"Tingkat keyakinan model: **{probability:.2%}**")
        
        # Penjelasan singkat
        st.caption("Catatan: Ini adalah prediksi berdasarkan model machine learning sederhana dan bukan pengganti diagnosa medis profesional.")

# Footer
st.sidebar.markdown("---")
st.sidebar.write("Dibuat untuk Analisis Data Kesehatan")

joblib.dump(model, 'health_prediction_model.pkl')