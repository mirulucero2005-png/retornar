"""
RetornAR — ¿Me conviene estudiar? (app web en Streamlit)
Programación para Economistas — Segundo Parcial

Cómo correrla:
    1) Ejecutar el notebook completo: genera el archivo modelo_retornar.json
    2) Poner app.py, modelo_retornar.json y requirements.txt en la misma carpeta
    3) En la terminal:  streamlit run app.py
    (o subir la carpeta a GitHub y publicarla gratis en share.streamlit.io)
"""
import json
import os

import numpy as np
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="RetornAR", page_icon="🎓", layout="centered")


# ---------------------------------------------------------------- modelo
@st.cache_data
def cargar_modelo(ruta="modelo_retornar.json"):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


M = cargar_modelo()
P = M["params"]
NIVELES = ["Primario incompleto", "Primario completo", "Secundario incompleto",
           "Secundario completo", "Superior incompleto", "Superior completo"]
REGIONES = ["GBA", "Pampeana", "Cuyo", "NOA", "NEA", "Patagonia"]


def pesos(x):
    return "$" + f"{x:,.0f}".replace(",", ".")


def retorno(b):
    return 100 * (np.exp(b) - 1)


# ---------------------------------------------------------------- explicación
def explicar(texto_base):
    """Si hay una API key de Gemini, le pide que reescriba la explicación; si no, devuelve las reglas."""
    clave = os.environ.get("GEMINI_API_KEY")
    if not clave:
        try:
            clave = st.secrets.get("GEMINI_API_KEY")
        except Exception:      # no hay archivo de secretos
            clave = None
    if not clave:
        return texto_base
    try:
        from google import genai
        cliente = genai.Client(api_key=clave)
        prompt = ("Sos un orientador laboral argentino. Reescribí este resultado de un modelo económico en un "
                  "párrafo claro y cercano, sin inventar números nuevos:\n\n" + texto_base)
        return cliente.models.generate_content(model="gemini-2.5-flash", contents=prompt).text
    except Exception:
        return texto_base


# ---------------------------------------------------------------- TIR de estudiar
DURACION = {"Primario completo": 5, "Secundario incompleto": 2, "Secundario completo": 5, "Superior incompleto": 2}


def salario_anual(nivel, exper, mujer, formal, region, horas):
    """Salario anual: 13 sueldos (con aguinaldo), en pesos del 4° trimestre de 2025."""
    niv = P.get(f"C(nivel, Treatment('Primario completo'))[T.{nivel}]", 0)
    reg = P.get(f"C(region, Treatment('GBA'))[T.{region}]", 0)
    lw = (P["Intercept"] + niv + P["exper"] * exper + P["exper2"] * exper ** 2
          + P["mujer"] * mujer + P["formal"] * formal + reg)
    return np.exp(lw) * horas * 4.33 * 13


def flujos_estudiar(edad, nivel_act, nivel_obj, anios, mujer, formal, region, horas, cuota, pct_trabaja):
    exper0 = max(edad - M["educ_tipica"][nivel_act] - 6, 0)
    edades, no_est, est = [], [], []
    for t in range(edad, 65):
        a = salario_anual(nivel_act, exper0 + (t - edad), mujer, formal, region, horas)
        if t < edad + anios:
            b = pct_trabaja * a - cuota * 12
        else:
            b = salario_anual(nivel_obj, exper0 + (t - edad - anios), mujer, formal, region, horas)
        edades.append(t); no_est.append(a); est.append(b)
    return np.array(edades), np.array(no_est), np.array(est)


def van(flujos, tasa):
    return float(np.sum(flujos / (1 + tasa) ** np.arange(len(flujos))))


def tir(flujos):
    """Busca por bisección la tasa que hace VAN = 0."""
    lo, hi = -0.9, 1.0
    if van(flujos, lo) * van(flujos, hi) > 0:
        return None
    for _ in range(200):
        mid = (lo + hi) / 2
        if van(flujos, lo) * van(flujos, mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def coma(x, dec=1):
    return f"{x:.{dec}f}".replace(".", ",")


# ---------------------------------------------------------------- interfaz
st.title("🎓 RetornAR")
st.subheader("¿Me conviene estudiar? El retorno de la educación en Argentina")
st.caption(f"Modelo estimado con {M['n']:,} ocupados de la EPH (INDEC), {M['periodo']}. "
           "Errores robustos; resultados orientativos.".replace(",", "."))

with st.sidebar:
    st.header("Tu perfil")
    edad = st.slider("Edad", 18, 50, 18)
    nivel = st.selectbox("Nivel educativo actual", list(DURACION.keys()), index=2)
    sexo = st.radio("Sexo", ["Varón", "Mujer"], horizontal=True)
    region = st.selectbox("Región", REGIONES)
    formal = st.radio("¿Empleo registrado (con aportes)?", ["Sí", "No"], horizontal=True)
    horas = st.slider("Horas semanales", 5, 70, 40)

mujer = int(sexo == "Mujer")
f = int(formal == "Sí")
sig = M["siguiente"][nivel]

st.markdown(f"Evaluamos **llegar a {sig.lower()}** como una inversión: mientras estudiás dejás de cobrar "
            "(y quizás pagás una cuota), y después ganás más. ¿Cuánto rinde?")
c1, c2, c3, c4 = st.columns(4)
anios = c1.number_input("Años de estudio", 1, 8, DURACION[nivel])
cuota = c2.number_input("Cuota mensual ($)", 0, 5_000_000, 0, step=50_000)
pct = c3.slider("% del salario que cobrás mientras estudiás", 0, 100, 0, step=10) / 100
tasa = c4.slider("Tasa de descuento real (%)", 0.0, 15.0, 5.0, step=0.5) / 100

edades, no_est, est = flujos_estudiar(edad, nivel, sig, int(anios), mujer, f, region, horas, cuota, pct)
dif = est - no_est
acum = np.cumsum(dif)
t = tir(dif)
v = van(dif, tasa)
rec = int(edades[np.argmax(acum > 0)]) if (acum > 0).any() else None
costo = -dif[edades < edad + anios].sum()
hoy = no_est[0] / 13
recibido = est[int(anios)] / 13 if int(anios) < len(est) else None

m1, m2, m3 = st.columns(3)
m1.metric("TIR de estudiar", f"{coma(100 * t)}% anual" if t is not None else "No se recupera")
m2.metric(f"VAN al {coma(100 * tasa)}%", pesos(v))
m3.metric("Recuperás la inversión a los", f"{rec} años" if rec else "—")
s1, s2 = st.columns(2)
s1.metric("Tu salario típico hoy", pesos(hoy) + " /mes")
if recibido:
    s2.metric(f"Al llegar a {sig.lower()}", pesos(recibido) + " /mes", f"+{100 * (recibido / hoy - 1):.0f}%")

if t is None:
    texto = f"Con estos datos, llegar a {sig.lower()} no recupera lo que se deja de cobrar antes de los 65 años."
else:
    conv = "conviene" if t > tasa else "no conviene"
    texto = (f"Llegar a **{sig.lower()}** ({int(anios)} años de estudio) cuesta **{pesos(costo)}** entre lo que "
             f"dejás de cobrar y la cuota, y rinde una **TIR de {coma(100 * t)}% anual real**. "
             f"Comparado con una tasa del {coma(100 * tasa)}%, **{conv}**: el VAN es {pesos(v)}."
             + (f" Recuperás la inversión a los {rec} años." if rec else ""))
texto += ("\n\nℹ️ En pesos constantes del 4° trimestre de 2025. Supone la misma formalidad en los dos caminos, "
          "así que es una estimación conservadora.")
st.info(explicar(texto))

g = go.Figure()
g.add_trace(go.Scatter(x=edades, y=no_est / 1e6, name="No estudiar", line=dict(color="#7f8c8d", width=3)))
g.add_trace(go.Scatter(x=edades, y=est / 1e6, name="Estudiar", line=dict(color="#2f6fa7", width=3)))
g.update_layout(title="Ingresos anuales de los dos caminos", xaxis_title="Edad",
                yaxis_title="Millones de pesos por año", height=380, margin=dict(t=60, b=40))
st.plotly_chart(g, width="stretch")

g2 = go.Figure(go.Scatter(x=edades, y=acum / 1e6, fill="tozeroy", line=dict(color="#2c3e50")))
if rec:
    g2.add_vline(x=rec, line_dash="dash", line_color="#c4621a", annotation_text=f"Recupero: {rec} años")
g2.update_layout(title="Ganancia acumulada de estudiar", xaxis_title="Edad",
                 yaxis_title="Millones de pesos", height=320, margin=dict(t=60, b=40))
st.plotly_chart(g2, width="stretch")

with st.expander("📊 Cómo se estimó (para curiosos)"):
    st.markdown(
        f"- **Retorno promedio por año de estudio (MCO):** {coma(M['retorno_mco'])}%\n"
        f"- **Retorno con variables instrumentales** (educación de los padres): {coma(M['retorno_iv'])}% → "
        "el valor de MCO es un piso conservador.\n"
        "- Salarios: modelo por niveles (ln salario horario sobre nivel educativo, experiencia potencial y su cuadrado, "
        "sexo, formalidad y región), con errores robustos HC1.\n"
        "- La TIR compara, año por año hasta los 65, los ingresos de estudiar y de no estudiar (13 sueldos por año).")
    serie = M["serie"]
    fig2 = go.Figure(go.Scatter(x=list(serie.keys()), y=list(serie.values()), mode="lines+markers"))
    fig2.update_layout(title="Retorno por año de educación, 2024-2025 (%)", yaxis_range=[0, 10], height=300)
    st.plotly_chart(fig2, width="stretch")
