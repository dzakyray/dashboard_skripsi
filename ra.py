import streamlit as st
import pandas as pd
import time
import re
from datetime import datetime, timedelta
import dateparser
import google.generativeai as genai
import io
import json

# Import untuk Scraping
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager
from bs4 import BeautifulSoup

# Import untuk Analisis & Visualisasi
from transformers import pipeline
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# --- Fungsi-Fungsi Aplikasi ---

def parse_relative_date_v2(relative_date_str):
    """
    Mengubah format tanggal relatif menjadi datetime dengan penanganan yang lebih tangguh.
    """
    if not isinstance(relative_date_str, str):
        return None

    cleaned_str = relative_date_str.lower()
    cleaned_str = re.sub(r'diedit|·|yang', '', cleaned_str)
    cleaned_str = cleaned_str.strip()

    if 'baru saja' in cleaned_str:
        return datetime.now()

    cleaned_str = re.sub(r'^(se\w+)', r'1 \1', cleaned_str)
    cleaned_str = cleaned_str.replace("seminggu", "minggu")
    cleaned_str = cleaned_str.replace("sebulan", "bulan")
    cleaned_str = cleaned_str.replace("setahun", "tahun")
    
    try:
        # Menambahkan bahasa 'id' untuk membantu dateparser
        parsed_date = dateparser.parse(cleaned_str, languages=['id'], settings={'RELATIVE_BASE': datetime.now()})
        return parsed_date
    except Exception:
        return None

def scrape_google_maps_reviews(url, max_reviews, status_placeholder):
    """Fungsi utama untuk scraping ulasan dari Google Maps."""
    status_placeholder.info("Menginisialisasi browser (Selenium)...")
    options = webdriver.ChromeOptions()
    options.add_argument("--headless")
    options.add_argument("--lang=id-ID")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36")
    driver = None
    try:
        driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
        driver.get(url)
        wait = WebDriverWait(driver, 20)

        try:
            review_button_selector = (By.XPATH, "//button[contains(@aria-label, 'Ulasan') or contains(@aria-label, 'Reviews')]")
            review_button = wait.until(EC.element_to_be_clickable(review_button_selector))
            driver.execute_script("arguments[0].click();", review_button)
            time.sleep(3)
        except Exception:
            status_placeholder.warning("Tidak menemukan tombol 'Ulasan', mengasumsikan sudah di halaman ulasan.")

        status_placeholder.info("Memulai proses scroll untuk memuat ulasan...")
        scrollable_div_selector = 'div.m6QErb.DxyBCb.kA9KIf.dS8AEf'
        scrollable_div = wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, scrollable_div_selector)))
        
        last_height = driver.execute_script("return arguments[0].scrollHeight", scrollable_div)
        while True:
            try:
                current_reviews_selector = 'div.jftiEf.fontBodyMedium'
                current_reviews = driver.find_elements(By.CSS_SELECTOR, current_reviews_selector)
                review_count = len(current_reviews)
                status_placeholder.progress(min(review_count / max_reviews, 1.0), text=f"Memuat ulasan mentah: {review_count}")
                
                if review_count >= max_reviews:
                    break

                driver.execute_script('arguments[0].scrollTop = arguments[0].scrollHeight', scrollable_div)
                time.sleep(2.5)

                new_height = driver.execute_script("return arguments[0].scrollHeight", scrollable_div)
                if new_height == last_height:
                    status_placeholder.info(f"Telah mencapai akhir daftar ulasan ({review_count} ulasan ditemukan).")
                    break
                last_height = new_height
            except Exception as e:
                status_placeholder.error(f"Error tak terduga saat scroll: {e}")
                break

        response = BeautifulSoup(driver.page_source, 'html.parser')
        
        status_placeholder.info("Mengekstrak data ulasan...")
        reviews_data = []
        review_cards = response.find_all('div', attrs={'data-review-id': True})
        
        if not review_cards:
            status_placeholder.error("Tidak dapat menemukan kartu ulasan. Layout Google mungkin telah berubah.")
            return None
            
        for card in review_cards:
            try:
                user_name = card.find('div', class_='d4r55').text
                rating_span = card.find('span', class_='kvMYJc')
                rating = rating_span['aria-label'].split()[0] if rating_span else "N/A"
                date_span = card.find('span', class_='rsqaWe')
                review_date_str = date_span.text if date_span else "N/A"
                review_date = parse_relative_date_v2(review_date_str)
                review_text_element = card.find('span', class_='wiI7pd')
                review_text = review_text_element.text if review_text_element else ""
                reviews_data.append([user_name, rating, review_date, review_text])
            except Exception:
                continue

        df = pd.DataFrame(reviews_data, columns=['Pengguna', 'Rating', 'Tanggal', 'Ulasan'])
        df.drop_duplicates(subset=['Pengguna', 'Ulasan'], inplace=True)
        df = df.reset_index(drop=True)
        return df.head(max_reviews)

    except Exception as e:
        status_placeholder.error(f"Terjadi error saat scraping: {e}")
        return None
    finally:
        if driver:
            driver.quit()

@st.cache_resource
def load_models():
    """Memuat model AI dari Hugging Face (hanya sekali)."""
    with st.spinner("Memuat model AI... (Proses ini hanya terjadi sekali)"):
        sentiment_analyzer = pipeline("sentiment-analysis", model="w11wo/indonesian-roberta-base-sentiment-classifier")
        summarizer = pipeline("summarization", model="cahya/t5-base-indonesian-summarization-cased")
    return sentiment_analyzer, summarizer

def analyze_sentiment(df, analyzer):
    """
    Menganalisis sentimen untuk setiap ulasan dengan metode yang lebih tangguh 
    menggunakan indeks baris, bukan pencocokan teks.
    """
    valid_reviews_df = df[df['Ulasan'].notna() & (df['Ulasan'].str.strip() != '')].copy()

    if valid_reviews_df.empty:
        df['Sentimen'] = 'N/A'
        return df

    texts_to_analyze = valid_reviews_df['Ulasan'].tolist()
    sentiments = analyzer(texts_to_analyze, truncation=True, max_length=512)

    sentiment_labels = [result['label'] for result in sentiments]
    
    label_map = {'positive': 'Positif', 'negative': 'Negatif', 'neutral': 'Netral'}
    processed_labels = [label_map.get(label, 'N/A') for label in sentiment_labels]

    df.loc[valid_reviews_df.index, 'Sentimen'] = processed_labels
    
    df['Sentimen'].fillna('N/A', inplace=True)
    
    return df

@st.cache_data
def preprocess_text(_df, text_column):
    """Membersihkan dan melakukan stemming pada teks ulasan dengan cara yang lebih aman."""
    factory = StemmerFactory()
    stemmer = factory.create_stemmer()
    stopwords_indonesia = ['yang', 'di', 'dan', 'dari', 'ke', 'ini', 'itu', 'dengan', 'untuk', 'pada', 'juga', 'saya', 'dia', 'kita', 'kami', 'anda', 'saja', 'seperti', 'karena', 'adalah', 'yg', 'ga', 'gak', 'enggak', 'tidak', 'ya', 'sih', 'aja', 'deh', 'kok', 'bisa', 'akan', 'atau', 'tapi', 'kalau', 'sudah', 'belum']
    
    cleaned_text_list = []
    text_series = _df[text_column].dropna()
    
    for text in text_series:
        text = str(text).lower()
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'[^\w\s]', '', text)
        text = stemmer.stem(text)
        cleaned_text = ' '.join([word for word in text.split() if word not in stopwords_indonesia])
        cleaned_text_list.append(cleaned_text)
        
    _df.loc[text_series.index, 'Ulasan_Bersih'] = cleaned_text_list
    return _df

def generate_visuals(df, text_column):
    """Membuat WordCloud dan tabel bigram dari teks ulasan."""
    visuals = {}
    df_filtered = df.dropna(subset=[text_column, 'Sentimen'])
    
    positive_text = ' '.join(df_filtered[df_filtered['Sentimen'] == 'Positif'][text_column])
    negative_text = ' '.join(df_filtered[df_filtered['Sentimen'] == 'Negatif'][text_column])

    def get_top_phrases(corpus, main_text_index=0, top_n=5):
        try:
            vectorizer = TfidfVectorizer(ngram_range=(1, 2))
            tfidf_matrix = vectorizer.fit_transform(corpus)
            feature_names = vectorizer.get_feature_names_out()
            scores = tfidf_matrix[main_text_index].toarray().flatten()
            freqs = {word: score for word, score in zip(feature_names, scores) if score > 0}
            sorted_freqs = sorted(freqs.items(), key=lambda item: item[1], reverse=True)
            return freqs, pd.DataFrame(sorted_freqs[:top_n], columns=['Frasa Khas', 'Skor TF-IDF'])
        except ValueError:
            return None, pd.DataFrame()

    if positive_text:
        pos_freqs, pos_bigrams = get_top_phrases([positive_text, negative_text or " "])
        if pos_freqs:
            visuals['wordcloud_Positif'] = WordCloud(width=800, height=400, background_color='black', collocations=False).generate_from_frequencies(pos_freqs)
            visuals['bigram_Positif'] = pos_bigrams
            
    if negative_text:
        neg_freqs, neg_bigrams = get_top_phrases([negative_text, positive_text or " "])
        if neg_freqs:
            visuals['wordcloud_Negatif'] = WordCloud(width=800, height=400, background_color='black', collocations=False).generate_from_frequencies(neg_freqs)
            visuals['bigram_Negatif'] = neg_bigrams

    return visuals

def summarize_text(comments, summarizer_model):
    """Membuat ringkasan dari daftar komentar."""
    full_text = '. '.join(comments)
    if not full_text: return ""
    max_input_length = 1024
    if len(full_text) > max_input_length:
        full_text = full_text[:max_input_length]
    summary = summarizer_model(full_text, max_length=150, min_length=30, do_sample=False)
    return summary[0]['summary_text']

def generate_ai_insights(api_key, positive_summary, negative_summary):
    """Menghasilkan insight bisnis menggunakan Gemini AI."""
    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-flash-latest')
        prompt = f"""
        Anda adalah seorang konsultan bisnis yang cerdas dan ringkas. Tugas Anda adalah menganalisis ringkasan ulasan pelanggan dan mengubahnya menjadi laporan poin-poin yang mudah dibaca untuk pemilik usaha.
        Data Ulasan Pelanggan:
        1. Ringkasan Pujian Utama (Hal-hal yang disukai pelanggan): "{positive_summary}"
        2. Ringkasan Keluhan Utama (Hal-hal yang tidak disukai pelanggan): "{negative_summary}"
        
        Instruksi:
        1. Dari ringkasan Pujian Utama, ekstrak semua poin penting yang menjadi kekuatan bisnis ini. Sebut ini "Pujian Utama (Praise Points)".
        2. Dari ringkasan Keluhan Utama, ekstrak semua poin penting yang menjadi masalah bisnis ini. Sebut ini "Masalah Utama (Pain Points)".
        3. Berdasarkan "Masalah Utama", berikan 3 rekomendasi aksi yang paling berdampak, konkret, dan praktis untuk memperbaikinya. Sebut ini "Rekomendasi Aksi".
        
        Format output Anda HARUS seperti ini, dan JANGAN menambahkan teks lain di luar format ini:
        ### Pujian Utama (Praise Points)
        - Poin pujian 1
        - Poin pujian 2
        ### Masalah Utama (Pain Points)
        - Poin masalah 1
        - Poin masalah 2
        ### Rekomendasi Aksi
        - Rekomendasi 1
        - Rekomendasi 2
        """
        response = model.generate_content(prompt, request_options={'timeout': 120})
        return response.text
    except Exception as e:
        return f"Terjadi error saat menghubungi AI: {e}. Pastikan API Key Anda valid."

def analyze_aspects(comments_list, api_key):
    """Menganalisis aspek dan sentimen dari daftar ulasan menggunakan Gemini dengan kategori yang ditentukan."""
    full_text = "\n".join(f"- {comment}" for comment in comments_list)
    if not full_text:
        return pd.DataFrame(columns=['Aspek', 'Sentimen', 'Kutipan'])

    try:
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-flash-latest')
        
        prompt = f"""
        Tugas Anda adalah sebagai analis ulasan yang sangat teliti.
        Dari kumpulan ulasan pelanggan berikut, ekstrak SEMUA aspek spesifik yang dibicarakan.
        Setelah menemukan sebuah aspek, petakan aspek tersebut ke salah satu KATEGORI UTAMA yang paling relevan dari daftar di bawah ini.

        KUMPULAN ULASAN:
        {full_text}

        KATEGORI UTAMA (Pilih salah satu):
        - Harga (untuk komentar tentang mahal, murah, diskon, value for money)
        - Rasa (untuk komentar tentang rasa makanan/minuman, enak, hambar, manis)
        - Pelayanan (untuk komentar tentang staf, kasir, keramahan, kecepatan layanan)
        - Suasana (untuk komentar tentang tempat, kenyamanan, musik, dekorasi, keramaian)
        - Kebersihan (untuk komentar tentang kebersihan tempat, toilet, meja)
        - Fasilitas (untuk komentar tentang AC, wifi, parkir, toilet, colokan listrik)
        - Lokasi (untuk komentar tentang kemudahan akses, letak strategis)
        - Lainnya (jika tidak cocok dengan kategori di atas)

        ATURAN PENTING:
        1. Jawabanmu HARUS berupa JSON string valid.
        2. Format JSON adalah sebuah list dari objek-objek.
        3. Setiap objek harus memiliki tiga key: "aspek" (yang berisi salah satu KATEGORI UTAMA), "sentimen" (Positif/Negatif/Netral), dan "kutipan" (potongan kalimat asli dari ulasan).

        Contoh format JSON yang diinginkan:
        [
          {{"aspek": "Rasa", "sentimen": "Positif", "kutipan": "kopinya enak banget pas"}},
          {{"aspek": "Harga", "sentimen": "Negatif", "kutipan": "harganya agak mahal"}},
          {{"aspek": "Suasana", "sentimen": "Positif", "kutipan": "tempatnya nyaman buat kerja"}},
          {{"aspek": "Fasilitas", "sentimen": "Negatif", "kutipan": "AC nya panas banget bikin gerah"}}
        ]
        """
        
        response = model.generate_content(prompt, request_options={'timeout': 180})
        cleaned_response = response.text.strip().replace('```json', '').replace('```', '')
        aspects_data = json.loads(cleaned_response)
        
        df = pd.DataFrame(aspects_data)
        df.rename(columns={'aspek': 'Aspek', 'sentimen': 'Sentimen', 'kutipan': 'Kutipan'}, inplace=True)
        return df

    except Exception as e:
        st.warning(f"Gagal melakukan analisis aspek: {e}")
        return pd.DataFrame(columns=['Aspek', 'Sentimen', 'Kutipan'])

@st.cache_data
def convert_df_to_csv(df):
    """Mengubah DataFrame menjadi file CSV untuk diunduh."""
    return df.to_csv(index=False).encode('utf-8')

@st.cache_data
def convert_df_to_excel(df):
    """Mengubah DataFrame menjadi file Excel untuk diunduh."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Ulasan')
    processed_data = output.getvalue()
    return processed_data

# --- Tampilan Aplikasi (UI) ---

st.set_page_config(layout="wide", page_title="Analisis Ulasan Google Maps")
st.title("Dashboard Analisis Ulasan Google Maps 🗺️")
st.markdown("Aplikasi untuk analisis sentimen, topik, dan ringkasan ulasan pelanggan secara otomatis.")
st.markdown("---")

# Muat model sekali dan simpan di session state
if 'models_loaded' not in st.session_state:
    st.session_state.sentiment_analyzer, st.session_state.summarizer = load_models()
    st.session_state.models_loaded = True
sentiment_analyzer = st.session_state.sentiment_analyzer
summarizer = st.session_state.summarizer

with st.sidebar:
    st.header("⚙️ Panel Kontrol")
    url_input = st.text_input("Masukkan URL Google Maps:", placeholder="Contoh: https://maps.app.goo.gl/...")
    limit_input = st.number_input("Jumlah Maksimal Ulasan untuk Diambil:", min_value=10, max_value=1000, value=100)
    time_filter = st.selectbox("Pilih Rentang Waktu Ulasan:", ('Semua Waktu', '1 Bulan Terakhir', '3 Bulan Terakhir', '6 Bulan Terakhir','1 Tahun Terakhir'))
    analyze_button = st.button("🚀 Mulai Analisis")

# Inisialisasi session state
if 'analysis_done' not in st.session_state:
    st.session_state.analysis_done = False
    st.session_state.full_df = pd.DataFrame()
    st.session_state.analysis_result = pd.DataFrame()
    st.session_state.visuals = {}
    st.session_state.summaries = {}
    st.session_state.ai_report = ""
    st.session_state.absa_results = pd.DataFrame()

if analyze_button:
    if not url_input or not re.search(r"https://maps\.app\.goo\.gl/|g.co/kgs/", url_input):
        st.error("Harap masukkan URL Google Maps yang valid (dari tombol 'Share').")
    else:
        st.session_state.analysis_done = False
        status_placeholder = st.empty()
        
        with st.spinner("Harap tunggu, proses analisis sedang berjalan..."):
            all_scraped_df = scrape_google_maps_reviews(url_input, limit_input, status_placeholder)
            
            if all_scraped_df is None or all_scraped_df.empty:
                status_placeholder.empty()
                st.error("Gagal mendapatkan data ulasan. Periksa kembali URL atau coba lagi nanti.")
                st.session_state.analysis_done = False
                st.stop()

            st.session_state.full_df = all_scraped_df.copy()
            st.session_state.full_df['Sentimen'] = pd.NA
            st.session_state.full_df['Ulasan_Bersih'] = pd.NA

            df_filtered_by_time = st.session_state.full_df.copy()
            if time_filter != 'Semua Waktu':
                df_filtered_by_time.dropna(subset=['Tanggal'], inplace=True)
                if not df_filtered_by_time.empty:
                    try:
                        target_tz = df_filtered_by_time['Tanggal'].dt.tz
                        now = datetime.now(target_tz) if target_tz else datetime.now()
                        days_to_subtract = {'1 Bulan Terakhir': 30, '3 Bulan Terakhir': 90, '6 Bulan Terakhir': 180 ,'1 Tahun Terakhir':365}
                        cutoff_date = now - timedelta(days=days_to_subtract.get(time_filter, 0))

                        if target_tz:
                            df_filtered_by_time = df_filtered_by_time[df_filtered_by_time['Tanggal'] >= cutoff_date]
                        else:
                            df_filtered_by_time = df_filtered_by_time[df_filtered_by_time['Tanggal'] >= cutoff_date.replace(tzinfo=None)]

                    except Exception as e:
                        st.warning(f"Gagal memfilter tanggal, menampilkan semua waktu. Error: {e}")
            
            indices_to_analyze = df_filtered_by_time[
                df_filtered_by_time['Ulasan'].astype(str).str.strip().astype(bool)
            ].index

            if len(indices_to_analyze) == 0:
                st.warning(f"Tidak ditemukan ulasan berisi teks dalam rentang waktu '{time_filter}'.")
                st.session_state.analysis_result = pd.DataFrame()
                st.session_state.absa_results = pd.DataFrame()
                st.session_state.analysis_done = True 
                status_placeholder.empty()
            else:
                df_for_analysis = st.session_state.full_df.loc[indices_to_analyze].copy()
                
                status_placeholder.info(f"Menganalisis sentimen dari {len(df_for_analysis)} ulasan...")
                df_for_analysis = analyze_sentiment(df_for_analysis, sentiment_analyzer)
                
                status_placeholder.info("Membersihkan dan melakukan stemming teks ulasan...")
                df_for_analysis = preprocess_text(df_for_analysis, 'Ulasan')
                
                st.session_state.full_df.loc[indices_to_analyze, 'Sentimen'] = df_for_analysis['Sentimen']
                st.session_state.full_df.loc[indices_to_analyze, 'Ulasan_Bersih'] = df_for_analysis['Ulasan_Bersih']

                st.session_state.analysis_result = st.session_state.full_df.loc[indices_to_analyze].copy()
                
                status_placeholder.info("Membuat visualisasi data...")
                st.session_state.visuals = generate_visuals(st.session_state.analysis_result, 'Ulasan_Bersih')
                
                status_placeholder.info("Membuat ringkasan ulasan...")
                summaries = {}
                for sentiment in ['Positif', 'Negatif', 'Netral']:
                    comments_list = st.session_state.analysis_result[st.session_state.analysis_result['Sentimen'] == sentiment]['Ulasan'].tolist()
                    if comments_list:
                        summaries[sentiment] = summarize_text(comments_list, summarizer)
                st.session_state.summaries = summaries
                
                api_key = st.secrets.get("GOOGLE_API_KEY")
                if api_key:
                    if summaries.get('Positif') or summaries.get('Negatif'):
                        status_placeholder.info("Menghasilkan laporan insight dan rekomendasi AI...")
                        st.session_state.ai_report = generate_ai_insights(api_key, summaries.get('Positif', ''), summaries.get('Negatif', ''))
                    
                    if not st.session_state.analysis_result.empty:
                        status_placeholder.info("Menganalisis aspek ulasan (ABSA)...")
                        reviews_for_absa = st.session_state.analysis_result['Ulasan'].tolist()
                        st.session_state.absa_results = analyze_aspects(reviews_for_absa, api_key)

                st.session_state.analysis_done = True
                status_placeholder.empty()
                st.success("Analisis selesai!")
    
if st.session_state.analysis_done:
    full_df = st.session_state.full_df
    analysis_result = st.session_state.analysis_result
    visuals = st.session_state.visuals
    summaries = st.session_state.summaries
    ai_report = st.session_state.ai_report
    absa_df = st.session_state.absa_results

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "💡 Laporan & Rekomendasi", "📈 Ringkasan Kuantitatif", 
        "🔍 Analisis Topik", "✍️ Ringkasan Kualitatif", 
        "📑 Semua Data", "📊 Analisis Aspek (ABSA)"
    ])
    
    with tab1:
        st.header("💡 Laporan Intelijen Bisnis")
        if ai_report:
            st.markdown(ai_report)
        else:
            st.info("Untuk mendapatkan laporan ini, pastikan file `.streamlit/secrets.toml` berisi `GOOGLE_API_KEY` Anda dan ada ulasan untuk dianalisis.")
    
    with tab2:
        st.header("Ringkasan Kuantitatif Ulasan")
        st.subheader("Distribusi Rating Bintang (dari semua ulasan)")
        rating_counts = full_df['Rating'].value_counts().sort_index(ascending=False)
        st.bar_chart(rating_counts)
        st.markdown("---")
        
        if not analysis_result.empty:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Distribusi Sentimen (dari ulasan teks)")
                sentiment_counts = analysis_result['Sentimen'].value_counts()
                fig_pie = px.pie(sentiment_counts, values=sentiment_counts.values, names=sentiment_counts.index, hole=.3, color_discrete_map={'Positif':'green', 'Negatif':'red', 'Netral':'grey'})
                fig_pie.update_traces(textinfo='percent+label')
                st.plotly_chart(fig_pie, use_container_width=True)
            with col2:
                st.subheader("Metrik Utama")
                total_reviews_with_text = len(analysis_result)
                pos_count = sentiment_counts.get('Positif', 0)
                neg_count = sentiment_counts.get('Negatif', 0)
                st.metric("Total Ulasan Teks", f"{total_reviews_with_text} 💬")
                if total_reviews_with_text > 0:
                    st.metric("Positif", f"{pos_count} 👍", f"{pos_count/total_reviews_with_text:.1%}")
                    st.metric("Negatif", f"{neg_count} 👎", f"{-neg_count/total_reviews_with_text:.1%}", delta_color="inverse")
        else:
            st.info("Tidak ada ulasan berisi teks untuk dianalisis.")

    with tab3:
        st.header("Analisis Topik per Sentimen")
        if not analysis_result.empty:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Topik Khas Sentimen Positif 👍")
                if 'wordcloud_Positif' in visuals:
                    fig, ax = plt.subplots()
                    ax.imshow(visuals['wordcloud_Positif'], interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    plt.close(fig)
                    st.write("**Frasa Khas (Positif):**")
                    st.dataframe(visuals.get('bigram_Positif'))
                else:
                    st.info("Tidak cukup data positif untuk dianalisis.")
            with col2:
                st.subheader("Topik Khas Sentimen Negatif 👎")
                if 'wordcloud_Negatif' in visuals:
                    fig, ax = plt.subplots()
                    ax.imshow(visuals['wordcloud_Negatif'], interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
                    plt.close(fig)
                    st.write("**Frasa Khas (Negatif):**")
                    st.dataframe(visuals.get('bigram_Negatif'))
                else:
                    st.info("Tidak cukup data negatif untuk dianalisis.")
        else:
            st.info("Tidak ada ulasan berisi teks untuk dianalisis.")
    
    with tab4:
        st.header("Ringkasan Kualitatif (dihasilkan oleh AI)")
        if not analysis_result.empty:
            st.subheader("✅ Ringkasan Ulasan Positif")
            st.success(summaries.get('Positif', "Tidak cukup ulasan positif untuk dirangkum."))
            st.subheader("❌ Ringkasan Ulasan Negatif")
            st.error(summaries.get('Negatif', "Tidak cukup ulasan negatif untuk dirangkum."))
            st.subheader("💬 Ringkasan Ulasan Netral")
            st.info(summaries.get('Netral', "Tidak cukup ulasan netral untuk dirangkum."))
        else:
            st.info("Tidak ada ulasan berisi teks untuk dirangkum.")

    with tab5:
        st.header("Tabel Data Ulasan")
        st.dataframe(full_df)
        
        col1, col2 = st.columns(2)
        with col1:
            csv = convert_df_to_csv(full_df)
            st.download_button(
                label="📥 Unduh Semua Hasil sebagai CSV",
                data=csv,
                file_name="analisis_gmaps_lengkap.csv",
                mime="text/csv"
            )
        with col2:
            excel_data = convert_df_to_excel(full_df)
            st.download_button(
                label="📤 Unduh Hasil sebagai Excel",
                data=excel_data,
                file_name="analisis_gmaps_lengkap.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

    with tab6:
        st.header("📊 Analisis Aspek (ABSA)")
        st.markdown("Analisis ini mengidentifikasi topik-topik spesifik yang dibicarakan dalam ulasan dan sentimen terkaitnya.")

        if not absa_df.empty:
            st.subheader("Aspek Paling Sering Dibicarakan")
            aspect_counts = absa_df['Aspek'].value_counts()
            st.bar_chart(aspect_counts)

            st.subheader("Rincian Sentimen per Aspek")
            top_aspects = aspect_counts.head(7).index.tolist()
            
            for aspect in top_aspects:
                with st.expander(f"💬 Lihat ulasan tentang **{aspect}** ({aspect_counts[aspect]} sebutan)"):
                    aspect_reviews_df = absa_df[absa_df['Aspek'] == aspect]
                    
                    st.write("**Distribusi Sentimen:**")
                    sentiment_counts = aspect_reviews_df['Sentimen'].value_counts()
                    
                    if not sentiment_counts.empty:
                        fig_bar = px.bar(
                            sentiment_counts, 
                            x=sentiment_counts.index, 
                            y=sentiment_counts.values,
                            color=sentiment_counts.index,
                            color_discrete_map={
                                'Positif': '#00B28C',
                                'Negatif': '#FF4B4B',
                                'Netral': '#B0B0B0'
                            },
                            labels={'x': 'Sentimen', 'y': 'Jumlah'}
                        )
                        fig_bar.update_layout(showlegend=False)
                        st.plotly_chart(fig_bar, use_container_width=True, key=f"bar_chart_{aspect}")

                    st.write("**Kutipan Ulasan:**")
                    for _, row in aspect_reviews_df.iterrows():
                        if row['Sentimen'] == 'Positif':
                            st.success(f"> {row['Kutipan']}")
                        elif row['Sentimen'] == 'Negatif':
                            st.error(f"> {row['Kutipan']}")
                        else:
                            st.info(f"> {row['Kutipan']}")
        else:
            st.info("Tidak ada data aspek yang berhasil dianalisis.")
else:
    st.info("Silakan masukkan URL Google Maps di panel kontrol dan klik 'Mulai Analisis'.")