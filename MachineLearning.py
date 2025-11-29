import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

plt.switch_backend('Agg')
sns.set_style("whitegrid")

class DataApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Data Dashboard - Tkinter")
        self.root.geometry("1100x720")
        self.df = None
        self.features_numeric = []
        self.features_categorical = []
        self.text_metrics = []
        self.model = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self._build_ui()

    def _build_ui(self):
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        toolbar = ttk.Frame(main)
        toolbar.pack(side="top", fill="x", padx=6, pady=6)

        load_btn = ttk.Button(toolbar, text="Cargar CSV", command=self.load_csv)
        load_btn.pack(side="left", padx=4)

        clean_btn = ttk.Button(toolbar, text="Limpiar & Preparar", command=self.prepare_data)
        clean_btn.pack(side="left", padx=4)

        eda_btn = ttk.Button(toolbar, text="Ejecutar EDA", command=self.run_eda)
        eda_btn.pack(side="left", padx=4)

        model_btn = ttk.Button(toolbar, text="Entrenar Modelo", command=self.run_model)
        model_btn.pack(side="left", padx=4)

        save_btn = ttk.Button(toolbar, text="Exportar CSV limpio", command=self.save_clean_csv)
        save_btn.pack(side="left", padx=4)

        exit_btn = ttk.Button(toolbar, text="Salir", command=self.root.quit)
        exit_btn.pack(side="right", padx=4)

        content = ttk.Frame(main)
        content.pack(fill="both", expand=True, padx=6, pady=6)

        self.nb = ttk.Notebook(content)
        self.nb.pack(fill="both", expand=True)

        self.tab_dashboard = ttk.Frame(self.nb)
        self.tab_eda = ttk.Frame(self.nb)
        self.tab_model = ttk.Frame(self.nb)
        self.tab_about = ttk.Frame(self.nb)

        self.nb.add(self.tab_dashboard, text="Dashboard")
        self.nb.add(self.tab_eda, text="EDA")
        self.nb.add(self.tab_model, text="Model")
        self.nb.add(self.tab_about, text="Acerca / Uso")

        self._build_dashboard()
        self._build_eda()
        self._build_model_tab()
        self._build_about_tab()

    def load_csv(self):
        path = filedialog.askopenfilename(title="Selecciona tu CSV", filetypes=[("CSV Files", "*.csv")])
        if not path:
            return
        try:
            self.df = pd.read_csv(path, engine="python", on_bad_lines="skip")
            messagebox.showinfo("Carga exitosa", f"Dataset cargado: {self.df.shape[0]} filas, {self.df.shape[1]} columnas")
            self._detect_types()
            self._refresh_eda_summary()
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo leer el archivo:\n{e}")

    def prepare_data(self):
        if self.df is None:
            messagebox.showwarning("Atención", "Cargue primero un CSV.")
            return
        df = self.df.copy()
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        text_col = None
        target_col = None
        for c in df.columns:
            if c.lower() in ("statement", "text", "message", "tweet"):
                text_col = c
            if c.lower() in ("status", "label", "target"):
                target_col = c
        if text_col is None or target_col is None:
            messagebox.showwarning("Columnas", "No se encontraron columnas 'statement' y 'status'. Ajuste manualmente.")
        df[text_col] = df[text_col].astype(str).str.strip()
        df[target_col] = df[target_col].astype(str).str.strip()
        df[text_col] = df[text_col].replace({"nan": "NA"})
        df[target_col] = df[target_col].replace({"nan": "NA"})
        df[text_col] = df[text_col].fillna("NA")
        df[target_col] = df[target_col].fillna("NA")
        df = df.drop_duplicates()
        df['longitud_texto'] = df[text_col].apply(len)
        df['num_palabras'] = df[text_col].apply(lambda x: len(x.split()))
        df['num_signos'] = df[text_col].apply(lambda x: sum(1 for ch in x if not ch.isalnum() and ch != " "))
        self.df = df
        self._detect_types()
        self._refresh_eda_summary()
        messagebox.showinfo("Preparación", "Limpieza y extracción de métricas textuales completadas.")

    def run_eda(self):
        if self.df is None:
            messagebox.showwarning("Atención", "Cargue y prepare los datos primero.")
            return
        self._plot_dashboard_charts()
        self._plot_eda_visuals()
        self.nb.select(self.tab_dashboard)

    def run_model(self):
        if self.df is None:
            messagebox.showwarning("Atención", "Cargue y prepare los datos primero.")
            return
        if 'status' not in self.df.columns:
            possible = [c for c in self.df.columns if c.lower() in ("status","label","target")]
            if possible:
                self.df.rename(columns={possible[0]:"status"}, inplace=True)
            else:
                messagebox.showwarning("Atención", "No se encontró columna objetivo 'status'.")
                return
        X = self.df[['longitud_texto','num_palabras','num_signos']]
        y = self.df['status']
        try:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
        except Exception:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        model = LogisticRegression(max_iter=200)
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        self.model = model
        self.X_train, self.X_test, self.y_train, self.y_test = X_train_scaled, X_test_scaled, y_train, y_test
        self._show_model_results(acc, prec, rec, f1, y_test, y_pred)
        messagebox.showinfo("Modelo", "Entrenamiento completado; resultados mostrados en pestaña Model.")

    def save_clean_csv(self):
        if self.df is None:
            messagebox.showwarning("Atención", "No hay datos para exportar.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files","*.csv")])
        if not path:
            return
        try:
            self.df.to_csv(path, index=False)
            messagebox.showinfo("Exportado", f"CSV limpio guardado en:\n{path}")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo guardar:\n{e}")

    def _detect_types(self):
        if self.df is None:
            return
        self.features_categorical = self.df.select_dtypes(include='object').columns.tolist()
        self.features_numeric = self.df.select_dtypes(include=['int64','float64']).columns.tolist()

    def _build_dashboard(self):
        left = ttk.Frame(self.tab_dashboard)
        left.pack(side="left", fill="y", padx=6, pady=6)

        btn_refresh = ttk.Button(left, text="Actualizar visualizaciones", command=self.run_eda)
        btn_refresh.pack(fill="x", pady=4)

        btn_export = ttk.Button(left, text="Guardar reporte EDA", command=self._save_report_text)
        btn_export.pack(fill="x", pady=4)

        explanations = tk.Text(left, width=36, height=22, wrap="word")
        explanations.insert("1.0", "Panel de explicaciones:\n\nTítulo: Dashboard de Análisis de Sentimiento y Salud Mental\n\nVisualizaciones incluidas: 1) Frecuencia de estados (status), 2) Histograma de longitud de texto, 3) Top palabras, 4) Boxplots por estado, 5) Mapa de valores faltantes, 6) Matriz de confusión del modelo (si aplica)\n\nCada visualización incluye 2-3 líneas de explicación que describen el insight.\n\nUso y beneficios:\n- Insight clave: patrones de longitud y palabras asociadas a estados.\n- Decisiones: priorizar categorías para intervención, mejorar etiquetado.\n- Público: investigadores, analistas de datos y profesionales de salud mental.")
        explanations.config(state="disabled")
        explanations.pack(padx=4, pady=4)

        self.db_canvas_frame = ttk.Frame(self.tab_dashboard)
        self.db_canvas_frame.pack(side="right", fill="both", expand=True)

    def _build_eda(self):
        top = ttk.Frame(self.tab_eda)
        top.pack(fill="x", padx=6, pady=6)
        self.eda_summary = tk.Text(top, height=10, wrap="word")
        self.eda_summary.pack(fill="x")
        self.eda_plots_frame = ttk.Frame(self.tab_eda)
        self.eda_plots_frame.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_model_tab(self):
        top = ttk.Frame(self.tab_model)
        top.pack(fill="x", padx=6, pady=6)
        self.model_text = tk.Text(top, height=12, wrap="word")
        self.model_text.pack(fill="x")

        self.model_plots_frame = ttk.Frame(self.tab_model)
        self.model_plots_frame.pack(fill="both", expand=True, padx=6, pady=6)

    def _build_about_tab(self):
        txt = tk.Text(self.tab_about, wrap="word")
        txt.insert("1.0", "Cómo usar la aplicación:\n\n1) Cargar CSV con botón 'Cargar CSV'.\n2) Pulsar 'Limpiar & Preparar' para extraer métricas textuales.\n3) Ejecutar 'Ejecutar EDA' para ver las visualizaciones del dashboard.\n4) 'Entrenar Modelo' construye un modelo rápido (LogisticRegression) y muestra métricas.\n5) Exportar CSV limpio o reporte EDA.\n\nEjemplos de entrega:\n- Canva/PowerPoint: exporte capturas desde la pestaña Dashboard.\n- Streamlit: la misma lógica puede transformarse a una app interactiva.\n\nNotas: optimizado para datasets con columna 'statement' y 'status'.")
        txt.config(state="disabled")
        txt.pack(fill="both", expand=True, padx=8, pady=8)

    def _clear_frame(self, frame):
        for w in frame.winfo_children():
            w.destroy()

    def _plot_dashboard_charts(self):
        self._clear_frame(self.db_canvas_frame)
        frame = self.db_canvas_frame

        fig = plt.Figure(figsize=(10,6))
        ax1 = fig.add_subplot(221)
        if 'status' in self.df.columns:
            top_status = self.df['status'].value_counts().nlargest(8)
            sns.barplot(x=top_status.values, y=top_status.index, ax=ax1)
            ax1.set_title("Frecuencia de estados (Top 8)")
            ax1.set_xlabel("Frecuencia")
        else:
            ax1.text(0.5,0.5,"No hay columna 'status'", ha='center', va='center')
        ax2 = fig.add_subplot(222)
        sns.histplot(self.df['longitud_texto'], bins=40, kde=True, ax=ax2)
        ax2.set_title("Histograma de longitud de texto")
        ax2.set_xlabel("Longitud (caracteres)")
        ax3 = fig.add_subplot(223)
        words = Counter()
        sample_texts = self.df['statement'].astype(str).dropna().sample(min(len(self.df), 5000), random_state=1)
        stop = set(["the","and","to","a","i","is","it","of","in","you","that","for","on","my","me","with","was","not","this","be"])
        for s in sample_texts:
            words.update([w.lower().strip(".,!?:;\"'()[]") for w in s.split() if w.lower() not in stop and len(w)>1])
        top_words = words.most_common(12)
        if top_words:
            labels, vals = zip(*top_words)
            sns.barplot(x=list(vals), y=list(labels), ax=ax3)
            ax3.set_title("Top palabras (muestreo)")
            ax3.set_xlabel("Frecuencia")
        else:
            ax3.text(0.5,0.5,"No hay palabras", ha='center', va='center')
        ax4 = fig.add_subplot(224)
        sns.heatmap(self.df.isnull(), cbar=False, cmap=sns.color_palette(["#EDEDED","#D94E4E"]), yticklabels=False, ax=ax4)
        ax4.set_title("Mapa de valores faltantes (gris=presente, rojo=nulo)")

        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

        explanations = ttk.Frame(frame)
        explanations.pack(fill="x", padx=6, pady=6)
        texts = [
            ("Frecuencia de estados", "Muestra las etiquetas más frecuentes; útil para detectar desbalanceo en el dataset."),
            ("Longitud de texto", "Revela distribución y picos; textos muy largos o cortos influyen en el modelo."),
            ("Top palabras", "Identifica términos recurrentes asociados con estados emocionales."),
            ("Mapa de faltantes", "Visualiza columnas con ausencias para decidir imputación o limpieza.")
        ]
        for t, d in texts:
            lbl = ttk.Label(explanations, text=f"{t}: {d}", wraplength=760, justify="left")
            lbl.pack(anchor="w", pady=2)

    def _plot_eda_visuals(self):
        self._clear_frame(self.eda_plots_frame)
        frame = self.eda_plots_frame

        txt = f"Análisis Exploratorio de Datos (EDA)\n\nFilas: {self.df.shape[0]} | Columnas: {self.df.shape[1]}\n\nVariables categóricas: {', '.join(self.features_categorical)}\nVariables numéricas: {', '.join(self.features_numeric + ['longitud_texto','num_palabras','num_signos'])}\n\nValores nulos por columna:\n{self.df.isnull().sum().to_dict()}\n\nDuplicados eliminados: {self.df.duplicated().sum()}\n"
        self.eda_summary.config(state="normal")
        self.eda_summary.delete("1.0", "end")
        self.eda_summary.insert("1.0", txt)
        self.eda_summary.config(state="disabled")

        fig = plt.Figure(figsize=(10,6))
        ax1 = fig.add_subplot(121)
        if 'status' in self.df.columns:
            sns.countplot(data=self.df, y='status', order=self.df['status'].value_counts().index[:12], ax=ax1)
            ax1.set_title("Conteo por estado (Top 12)")
        ax2 = fig.add_subplot(122)
        sns.boxplot(x='status', y='longitud_texto', data=self.df.sample(min(len(self.df),2000), random_state=2), order=self.df['status'].value_counts().index[:8], ax=ax2)
        ax2.set_title("Boxplot longitud por estado (muestreo)")
        ax2.tick_params(axis='x', rotation=45)
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _show_model_results(self, acc, prec, rec, f1, y_test, y_pred):
        self._clear_frame(self.model_plots_frame)
        txt = f"Resultados del modelo:\n\nAccuracy: {acc:.4f}\nPrecision (weighted): {prec:.4f}\nRecall (weighted): {rec:.4f}\nF1-score (weighted): {f1:.4f}\n\nReporte de clasificación:\n\n{classification_report(y_test, y_pred, zero_division=0)}"
        self.model_text.config(state="normal")
        self.model_text.delete("1.0","end")
        self.model_text.insert("1.0", txt)
        self.model_text.config(state="disabled")

        fig = plt.Figure(figsize=(8,5))
        cm = confusion_matrix(y_test, y_pred)
        ax = fig.add_subplot(111)
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", ax=ax)
        ax.set_title("Matriz de confusión")
        canvas = FigureCanvasTkAgg(fig, master=self.model_plots_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _save_report_text(self):
        if self.df is None:
            messagebox.showwarning("Atención", "No hay reporte para guardar.")
            return
        text = f"EDA Report\nRows: {self.df.shape[0]}\nCols: {self.df.shape[1]}\nNulls:\n{self.df.isnull().sum().to_string()}\n\nTop status:\n{self.df['status'].value_counts().to_string() if 'status' in self.df.columns else 'N/A'}"
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        messagebox.showinfo("Guardado", f"Reporte EDA guardado en:\n{path}")

if __name__ == "__main__":
    root = tk.Tk()
    app = DataApp(root)
    root.mainloop()
