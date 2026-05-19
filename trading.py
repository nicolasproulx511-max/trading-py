import streamlit as st
import pandas as pd
import yfinance as yf
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import winsound
import os
import time

st.set_page_config(page_title="Investing.com Clone - Nicolas Proulx", page_icon="📊", layout="wide")

st.markdown("""
    <style>
    .reportview-container { background: #f8f9fa; }
    .sidebar .sidebar-content { background: #ffffff; border-right: 1px solid #e0e0e0; }
    h1, h2, h3 { color: #333333; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; }
    </style>
    """, unsafe_allow_html=True)

LISTE_DEFAUT = [
    "QQD.TO", "TQQQ", "SQQQ", "HOU.TO", "HOD.TO", 
    "SOXL.TO", "VOLX.TO", "HNU.TO", "HND.TO", "GLDU.TO", 
    "SLVU.TO", "SLVD.TO", "CFOU.TO", "NRGU.TO", "NRGD.TO",
    "SPXI.TO", "SPXD.TO", "SPXU.TO", "GDXD.TO", "GDXU.TO"
]

if "titres_actifs" not in st.session_state:
    st.session_state.titres_actifs = LISTE_DEFAUT.copy()

st.title("📊 Station d'Analyse Avancée — Style Investing.com")
st.markdown("---")

# BARRE LATÉRALE
st.sidebar.header("⚙️ Configuration")
echelle_selectionnee = st.sidebar.selectbox("Intervalle temporel", ["1 jour", "1h", "30 min", "5 min"])

MAP_ECHELLES = {"5 min": "5m", "30 min": "30m", "1h": "1h", "1 jour": "1d"}
code_ech = MAP_ECHELLES[echelle_selectionnee]
periode = "1mo" if code_ech != "1d" else "1y"

st.sidebar.markdown("---")
st.sidebar.header("🛠️ Gérer la Watchlist")
nouveau_titre = st.sidebar.text_input("Ajouter un FNB / Action :").upper().strip()
if st.sidebar.button("➕ Ajouter") and nouveau_titre:
    if nouveau_titre not in st.session_state.titres_actifs:
        st.session_state.titres_actifs.append(nouveau_titre)
        st.rerun()

titres_a_supprimer = st.sidebar.multiselect("Retirer de la liste :", st.session_state.titres_actifs)
if st.sidebar.button("🗑️ Supprimer") and titres_a_supprimer:
    st.session_state.titres_actifs = [t for t in st.session_state.titres_actifs if t not in titres_a_supprimer]
    st.rerun()


def calculer_pente_normalisee(df, nom_colonna, nb_bougies=3):
    """Calcule le pourcentage de variation d'une EMA pour mesurer la dynamique."""
    if len(df) < nb_bougies:
        return "N/A", "Neutre ➡️"
    
    valeur_actuelle = float(df[nom_colonna].iloc[-1])
    valeur_passee = float(df[nom_colonna].iloc[-nb_bougies])
    
    if valeur_passee == 0:
        return "0.000%", "Neutre ➡️"
        
    variation_pct = ((valeur_actuelle - valeur_passee) / valeur_passee) * 100
    
    if variation_pct > 0.05:
        amplitude = "Forte Hausse 🚀"
    elif variation_pct > 0.01:
        amplitude = "Montée ↗️"
    elif variation_pct < -0.05:
        amplitude = "Chute Brutale 📉"
    elif variation_pct < -0.01:
        amplitude = "Baisse ↘️"
    else:
        amplitude = "Stable ➡️"
        
    return f"{variation_pct:+.3f}%", amplitude


# CALCULS TECHNIQUES
donnees_dashboard = []
dictionnaire_df_complets = {}
declencher_bip = False

for ticker in st.session_state.titres_actifs:
    try:
        df = yf.download(ticker, interval=code_ech, period=periode, progress=False)
        if df.empty or len(df) < 52:
            continue

        open_p = df["Open"].values.flatten()
        high_p = df["High"].values.flatten()
        low_p = df["Low"].values.flatten()
        close_p = df["Close"].values.flatten()
        volume_p = df["Volume"].values.flatten()

        df_calcul = pd.DataFrame({
            "Open": open_p, "High": high_p, "Low": low_p, "Close": close_p, "Volume": volume_p
        }, index=df.index)

        # RSI (14)
        delta = df_calcul["Close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        perte = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        df_calcul["RSI"] = 100 - (100 / (1 + (gain / perte)))

        # MACD (12, 26, 9)
        ema12 = df_calcul["Close"].ewm(span=12, adjust=False).mean()
        ema26 = df_calcul["Close"].ewm(span=26, adjust=False).mean()
        df_calcul["MACD"] = ema12 - ema26
        df_calcul["Signal_MACD"] = df_calcul["MACD"].ewm(span=9, adjust=False).mean()
        df_calcul["MACD_Hist"] = df_calcul["MACD"] - df_calcul["Signal_MACD"]

        # BANDES DE BOLLINGER (20, 2)
        df_calcul["BB_Milieu"] = df_calcul["Close"].rolling(window=20).mean()
        std_dev = df_calcul["Close"].rolling(window=20).std()
        df_calcul["BB_Haut"] = df_calcul["BB_Milieu"] + (2 * std_dev)
        df_calcul["BB_Bas"] = df_calcul["BB_Milieu"] - (2 * std_dev)

        # EMA 21 & EMA 9
        df_calcul["EMA21"] = df_calcul["Close"].ewm(span=21, adjust=False).mean()
        df_calcul["EMA9"] = df_calcul["Close"].ewm(span=9, adjust=False).mean()

        # Calcul des dynamiques de pente (Écart %)
        ema9_pct, ema9_dyn = calculer_pente_normalisee(df_calcul, "EMA9")
        ema21_pct, ema21_dyn = calculer_pente_normalisee(df_calcul, "EMA21")

        # Signaux et Justifications
        prix = float(df_calcul["Close"].iloc[-1])
        rsi_val = float(df_calcul["RSI"].iloc[-1])
        macd_hist = float(df_calcul["MACD_Hist"].iloc[-1])
        bb_bas_val = float(df_calcul["BB_Bas"].iloc[-1])

        type_signal = "⚪ Calme (Pas de configuration)"
        if rsi_val < 35 and macd_hist > 0:
            type_signal = "🔥 ACHAT FORT (RSI Survente + MACD Vert)"
            declencher_bip = True
        elif prix <= bb_bas_val * 1.01 and rsi_val < 40:
            type_signal = "🚨 SUPP. BOLLINGER (Prix proche BB Bas + RSI Faible)"
            declencher_bip = True

        donnees_dashboard.append({
            "FNB (Ticker)": ticker, 
            "Prix Actuel": f"{prix:.2f} $", 
            "RSI (14)": round(rsi_val, 1), 
            "MACD Hist": round(macd_hist, 2), 
            "EMA 9 Tendance": f"{ema9_pct} ({ema9_dyn})",
            "EMA 21 Tendance": f"{ema21_pct} ({ema21_dyn})",
            "Signal Pro": type_signal
        })
        dictionnaire_df_complets[ticker] = df_calcul
    except:
        continue

if declencher_bip:
    try:
        winsound.Beep(1000, 500)
    except:
        pass

if donnees_dashboard:
    st.subheader("📋 Vue d'ensemble des marchés")
    st.dataframe(pd.DataFrame(donnees_dashboard), use_container_width=True, height=250)

# MODULE GRAPHIC CHANDELIER (SCREENER MODE)
st.markdown("---")
st.header("📈 Flux Continu des Graphiques (Screener Défilant)")

# Création de la liste triée pour mettre le choix de l'utilisateur en tête du scroll
titres_disponibles = [t for t in st.session_state.titres_actifs if t in dictionnaire_df_complets]
if titres_disponibles:
    ticker_visuel = st.selectbox("Actif à placer en premier dans le flux :", titres_disponibles)
    
    # Ordonner la liste pour commencer par le choix du menu déroulant
    liste_defilement = [ticker_visuel] + [t for t in titres_disponibles if t != ticker_visuel]
    
    for ticker_courant in liste_defilement:
        df_chart = dictionnaire_df_complets[ticker_courant].tail(70)
        
        st.subheader(f"🔍 Analyse Graphique : {ticker_courant}")
        
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, 
                            vertical_spacing=0.03, 
                            row_width=[0.15, 0.15, 0.1, 0.6])
        
        # CHANDELIERS VERT ET ROUGE TRADITIONNELS
        fig.add_trace(go.Candlestick(
            x=df_chart.index, open=df_chart['Open'], high=df_chart['High'],
            low=df_chart['Low'], close=df_chart['Close'],
            increasing_line_color='#2ecc71', decreasing_line_color='#ff4d4d',
            increasing_fillcolor='#2ecc71', decreasing_fillcolor='#ff4d4d',
            name="Bougies"
        ), row=1, col=1)
        
        # Bollinger Zones
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['BB_Haut'], line=dict(color='#4a90e2', width=1), name="BB Haut"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['BB_Bas'], line=dict(color='#531429', width=1), fill='tonexty', fillcolor='rgba(74, 144, 226, 0.03)', name="BB Bas"), row=1, col=1)
        
        # EMA 9 Line (Bleue)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA9'], line=dict(color='#2980b9', width=1.5), name="EMA 9 (Bleu)"), row=1, col=1)
        
        # EMA 21 Line (Jaune)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA21'], line=dict(color='#f1c40f', width=1.5), name="EMA 21 (Jaune)"), row=1, col=1)

        # VOLUMES
        couleurs_vol = ['#2ecc71' if df_chart['Close'].iloc[i] >= df_chart['Open'].iloc[i] else '#ff4d4d' for i in range(len(df_chart))]
        fig.add_trace(go.Bar(x=df_chart.index, y=df_chart['Volume'], marker_color=couleurs_vol, name="Volume"), row=2, col=1)
        
        # MACD lines
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MACD'], line=dict(color='blue', width=1), name="MACD"), row=3, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['Signal_MACD'], line=dict(color='red', width=1), name="Signal"), row=3, col=1)
        
        # RSI Line (Mauve)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['RSI'], line=dict(color='#a29bfe', width=1.5), name="RSI (14)"), row=4, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#ff4d4d", row=4, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#2ecc71", row=4, col=1)
        
        fig.update_layout(
            height=700, # Taille légèrement optimisée pour faciliter le défilement vertical
            xaxis_rangeslider_visible=False, template="plotly_white",
            paper_bgcolor="#f8f9fa", plot_bgcolor="#ffffff",
            margin=dict(l=20, r=20, t=10, b=10)
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("<br><hr style='border:1px dashed #ccc;'><br>", unsafe_allow_html=True)
else:
    st.info("Aucune donnée disponible pour afficher les graphiques.")
