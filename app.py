# app.py
# PyME Decision Copilot (Portfolio) — Single-file Streamlit app
# Features:
# - Load any CSV/XLSX
# - Auto-detect schema with heuristics + synonym dictionary (Retail/Service/Commerce in MX)
# - Guided mapping if missing
# - Optional LLM assist (OpenAI-compatible) to propose mapping + cleaning rules
# - Cleaning pipeline is SAFE (no executing code from LLM)
# - 3 automations: Executive Report, Margin Control, Forecast

import re
import json
from dataclasses import dataclass
from typing import Dict, Optional, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import requests


# ----------------------------
# Config
# ----------------------------
st.set_page_config(page_title="PyME Decision Copilot (Portfolio)", layout="wide")
st.title("PyME Decision Copilot — Retail / Servicios / Comercio (Portfolio)")
st.caption("Sube CSV/XLSX → el sistema mapea columnas, limpia datos y corre: Executive / Margin / Forecast. Todo en 1 archivo.")


# ----------------------------
# Utilities
# ----------------------------
def load_file(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        # Robust CSV read (tries utf-8 then latin-1)
        try:
            return pd.read_csv(uploaded_file)
        except Exception:
            uploaded_file.seek(0)
            return pd.read_csv(uploaded_file, encoding="latin-1")
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Formato no soportado. Sube un CSV o XLSX.")


def normalize_col(c: str) -> str:
    c = str(c).strip().lower()
    c = re.sub(r"\s+", " ", c)
    c = c.replace("á", "a").replace("é", "e").replace("í", "i").replace("ó", "o").replace("ú", "u").replace("ñ", "n")
    return c


def coerce_numeric(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    s = series.astype(str)
    # remove currency symbols and spaces; keep digits, minus, dot, comma
    s = s.str.replace(r"[^0-9\-\.,]", "", regex=True)
    # remove thousands separators commas (best-effort)
    s = s.str.replace(",", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def to_datetime(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    return pd.to_datetime(series, errors="coerce", infer_datetime_format=True)


def safe_ratio(num: float, den: float) -> float:
    if den is None or den == 0 or (isinstance(den, float) and np.isnan(den)):
        return np.nan
    return num / den


def find_best_col(cols: List[str], synonyms: List[str]) -> Optional[str]:
    # exact or contains, using normalized matching
    norm_to_orig = {normalize_col(c): c for c in cols}
    norm_cols = list(norm_to_orig.keys())

    # exact match
    for syn in synonyms:
        s = normalize_col(syn)
        if s in norm_to_orig:
            return norm_to_orig[s]

    # contains match (prioritize shortest distance)
    best = None
    best_score = 10**9
    for syn in synonyms:
        s = normalize_col(syn)
        for nc in norm_cols:
            if s in nc:
                score = abs(len(nc) - len(s))
                if score < best_score:
                    best_score = score
                    best = norm_to_orig[nc]
    return best


def guess_date_columns(df: pd.DataFrame) -> List[str]:
    candidates = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            candidates.append(col)
            continue
        if s.dtype == object:
            sample = s.dropna().astype(str).head(50)
            if len(sample) == 0:
                continue
            parsed = pd.to_datetime(sample, errors="coerce", infer_datetime_format=True)
            if parsed.notna().mean() >= 0.7:
                candidates.append(col)
    return candidates


def guess_amount_columns(df: pd.DataFrame) -> List[str]:
    # numeric or coercible numeric columns
    candidates = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s):
            candidates.append(col)
        elif s.dtype == object:
            sample = s.dropna().astype(str).head(200)
            if len(sample) == 0:
                continue
            cleaned = sample.str.replace(r"[^0-9\-\.,]", "", regex=True).str.replace(",", "", regex=False)
            coerced = pd.to_numeric(cleaned, errors="coerce")
            if coerced.notna().mean() >= 0.7:
                candidates.append(col)
    return candidates


# ----------------------------
# Schema model
# ----------------------------
@dataclass
class Mapping:
    date_col: Optional[str] = None
    revenue_col: Optional[str] = None
    cost_col: Optional[str] = None
    qty_col: Optional[str] = None
    category_col: Optional[str] = None
    customer_col: Optional[str] = None
    channel_col: Optional[str] = None
    store_col: Optional[str] = None
    payment_col: Optional[str] = None


RETAIL_SYNONYMS = {
    "date_col": ["fecha", "date", "dia", "timestamp", "created_at", "fecha_venta", "fecha venta", "fecha compra", "fecha factura"],
    "revenue_col": ["venta", "ventas", "importe", "total", "monto", "amount", "revenue", "sales", "total_venta", "total venta", "subtotal", "neto", "precio_total", "precio total"],
    "cost_col": ["costo", "cost", "cogs", "cost of goods", "costo_unitario", "costo unitario", "costo total", "cost_total", "purchase_cost", "costo_compra", "costo compra"],
    "qty_col": ["cantidad", "qty", "quantity", "unidades", "units", "piezas", "cant", "cantidad_vendida", "cantidad vendida"],
    "category_col": ["producto", "product", "sku", "articulo", "item", "servicio", "service", "categoria", "category", "linea", "brand", "marca", "descripcion"],
    "customer_col": ["cliente", "customer", "razon social", "razon_social", "nombre cliente", "customer_name", "id_cliente", "cliente_id", "rfc"],
    "channel_col": ["canal", "channel", "origen", "source", "marketplace", "plataforma", "tienda online", "online", "ecommerce"],
    "store_col": ["sucursal", "store", "branch", "ubicacion", "location", "punto de venta", "pos", "tienda"],
    "payment_col": ["pago", "payment", "metodo de pago", "metodo_pago", "forma de pago", "forma_pago", "tarjeta", "efectivo"],
}


def auto_map(df: pd.DataFrame) -> Mapping:
    cols = list(df.columns)

    # Date: use date candidates then synonyms
    date_candidates = guess_date_columns(df)
    date_col = None
    if date_candidates:
        date_col = find_best_col(date_candidates, RETAIL_SYNONYMS["date_col"]) or date_candidates[0]

    # Revenue and others by synonyms
    revenue_col = find_best_col(cols, RETAIL_SYNONYMS["revenue_col"])
    cost_col = find_best_col(cols, RETAIL_SYNONYMS["cost_col"])
    qty_col = find_best_col(cols, RETAIL_SYNONYMS["qty_col"])
    category_col = find_best_col(cols, RETAIL_SYNONYMS["category_col"])
    customer_col = find_best_col(cols, RETAIL_SYNONYMS["customer_col"])
    channel_col = find_best_col(cols, RETAIL_SYNONYMS["channel_col"])
    store_col = find_best_col(cols, RETAIL_SYNONYMS["store_col"])
    payment_col = find_best_col(cols, RETAIL_SYNONYMS["payment_col"])

    # If revenue_col not found, fallback to numeric candidates (pick the “largest” by sum)
    if revenue_col is None:
        num_candidates = guess_amount_columns(df)
        if num_candidates:
            sums = []
            for c in num_candidates:
                s = coerce_numeric(df[c]).sum(skipna=True)
                sums.append((c, s))
            sums.sort(key=lambda x: (0 if pd.isna(x[1]) else x[1]), reverse=True)
            revenue_col = sums[0][0] if sums else None

    return Mapping(
        date_col=date_col,
        revenue_col=revenue_col,
        cost_col=cost_col,
        qty_col=qty_col,
        category_col=category_col,
        customer_col=customer_col,
        channel_col=channel_col,
        store_col=store_col,
        payment_col=payment_col,
    )


# ----------------------------
# Cleaning rules (safe, LLM can suggest these)
# ----------------------------
ALLOWED_RULES = {"drop_na", "fill_na", "strip_whitespace", "to_numeric", "to_datetime"}

def apply_cleaning(df: pd.DataFrame, rules: List[dict]) -> Tuple[pd.DataFrame, List[str]]:
    warnings = []
    out = df.copy()

    for r in rules:
        rule = r.get("rule")
        col = r.get("col")
        if rule not in ALLOWED_RULES:
            warnings.append(f"Regla ignorada (no permitida): {rule}")
            continue
        if col is not None and col not in out.columns:
            warnings.append(f"Regla ignorada (columna no existe): {col}")
            continue

        try:
            if rule == "strip_whitespace":
                if col:
                    out[col] = out[col].astype(str).str.strip()
                else:
                    for c in out.columns:
                        if out[c].dtype == object:
                            out[c] = out[c].astype(str).str.strip()

            elif rule == "drop_na":
                subset = [col] if col else None
                out = out.dropna(subset=subset)

            elif rule == "fill_na":
                value = r.get("value", 0)
                if col:
                    out[col] = out[col].fillna(value)
                else:
                    out = out.fillna(value)

            elif rule == "to_numeric":
                if col:
                    out[col] = coerce_numeric(out[col])

            elif rule == "to_datetime":
                if col:
                    out[col] = to_datetime(out[col])

        except Exception as e:
            warnings.append(f"Error aplicando regla {rule} en {col}: {e}")

    return out, warnings


def build_core_frame(df: pd.DataFrame, m: Mapping) -> Tuple[pd.DataFrame, List[str]]:
    warnings = []
    out = df.copy()

    # coerce key columns safely
    if m.date_col:
        out[m.date_col] = to_datetime(out[m.date_col])
        if out[m.date_col].isna().mean() > 0.7:
            warnings.append(f"⚠️ La fecha '{m.date_col}' tiene muchos valores no parseables.")

    if m.revenue_col:
        out[m.revenue_col] = coerce_numeric(out[m.revenue_col])

    if m.cost_col:
        out[m.cost_col] = coerce_numeric(out[m.cost_col])

    if m.qty_col:
        out[m.qty_col] = coerce_numeric(out[m.qty_col])

    return out, warnings


# ----------------------------
# Optional LLM assist (OpenAI-compatible)
# ----------------------------
def llm_suggest(api_key: str, base_url: str, model: str, columns: List[str], sample_rows: List[dict]) -> dict:
    """
    Returns JSON:
      {
        "mapping": { ... keys of Mapping ... },
        "rules": [ { "rule": "...", "col": "...", "value": ... }, ... ]
      }
    Notes:
      - mapping values must be EXACT column names or null
      - rules must be from ALLOWED_RULES
    """
    system = (
        "You are a data cleaning/mapping assistant for a small-business analytics app (retail/services/commerce in Mexico). "
        "Given the dataset columns and sample rows, return ONLY valid JSON with two keys: "
        "'mapping' and 'rules'. "
        "mapping keys: date_col, revenue_col, cost_col, qty_col, category_col, customer_col, channel_col, store_col, payment_col. "
        "Mapping values must be existing column names EXACTLY or null. "
        "rules is a list of cleaning steps using ONLY these rule names: "
        f"{sorted(list(ALLOWED_RULES))}. "
        "Do NOT include any code, only JSON."
    )
    user = {"columns": columns, "sample_rows": sample_rows}

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user, ensure_ascii=False)}
        ],
        "temperature": 0
    }

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, json=payload, timeout=45)
    r.raise_for_status()
    data = r.json()
    content = data["choices"][0]["message"]["content"]

    try:
        out = json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise ValueError("LLM no devolvió JSON válido.")
        out = json.loads(m.group(0))

    if "mapping" not in out:
        out["mapping"] = {}
    if "rules" not in out:
        out["rules"] = []

    return out


# ----------------------------
# Analytics blocks
# ----------------------------
def executive_metrics(df: pd.DataFrame, m: Mapping) -> Dict[str, float]:
    metrics = {}
    if not m.revenue_col:
        return metrics

    rev = df[m.revenue_col].sum(skipna=True)
    metrics["Ventas (suma)"] = float(rev) if pd.notna(rev) else np.nan

    if m.cost_col:
        margin = (df[m.revenue_col] - df[m.cost_col]).sum(skipna=True)
        metrics["Margen Bruto (suma)"] = float(margin) if pd.notna(margin) else np.nan
        metrics["% Margen Bruto"] = float(safe_ratio(margin, rev))

    # Count transactions/rows
    metrics["Registros"] = float(len(df))

    # If qty exists
    if m.qty_col:
        qty = df[m.qty_col].sum(skipna=True)
        metrics["Unidades (suma)"] = float(qty) if pd.notna(qty) else np.nan
        metrics["Ticket promedio (aprox)"] = float(safe_ratio(rev, len(df)))

    return metrics


def top_breakdown(df: pd.DataFrame, dim_col: str, value_col: str, n: int = 15) -> pd.DataFrame:
    tmp = df[[dim_col, value_col]].dropna()
    tmp[value_col] = coerce_numeric(tmp[value_col])
    g = tmp.groupby(dim_col, as_index=False)[value_col].sum().sort_values(value_col, ascending=False).head(n)
    return g


def aggregate_ts(df: pd.DataFrame, date_col: str, value_col: str, freq: str) -> pd.DataFrame:
    tmp = df[[date_col, value_col]].dropna()
    tmp = tmp.sort_values(date_col)
    tmp = tmp.set_index(date_col)
    agg = tmp.resample(freq)[value_col].sum().to_frame("y").reset_index().rename(columns={date_col: "ds"})
    return agg


def baseline_forecast(ts: pd.DataFrame, periods: int) -> pd.DataFrame:
    # simple linear regression baseline + safeguards
    if len(ts) < 8:
        ts = ts.copy()
        ts["yhat"] = np.nan
        return ts

    t = np.arange(len(ts))
    y = ts["y"].astype(float).values
    mask = np.isfinite(y)
    if mask.sum() < 6:
        ts = ts.copy()
        ts["yhat"] = np.nan
        return ts

    t_fit = t[mask]
    y_fit = y[mask]
    A = np.vstack([t_fit, np.ones_like(t_fit)]).T
    slope, intercept = np.linalg.lstsq(A, y_fit, rcond=None)[0]

    hist = ts.copy()
    hist["yhat"] = slope * t + intercept

    # infer step
    ds = ts["ds"]
    step = (ds.iloc[-1] - ds.iloc[-2]) if len(ds) >= 2 else pd.Timedelta(days=7)
    future_ds = [ds.iloc[-1] + step * (i + 1) for i in range(periods)]
    t_future = np.arange(len(ts), len(ts) + periods)
    future = pd.DataFrame({"ds": future_ds, "y": [np.nan]*periods, "yhat": slope * t_future + intercept})
    return pd.concat([hist, future], ignore_index=True)


# ----------------------------
# UI: Upload + Preview
# ----------------------------
uploaded = st.file_uploader("Sube un archivo CSV o XLSX", type=["csv", "xlsx", "xls"])

if not uploaded:
    st.info("Sube un archivo para comenzar.")
    st.stop()

try:
    df_raw = load_file(uploaded)
except Exception as e:
    st.error(f"No pude leer el archivo: {e}")
    st.stop()

st.subheader("Vista previa")
st.dataframe(df_raw.head(30), use_container_width=True)

# Auto mapping
auto = auto_map(df_raw)

# ----------------------------
# UI: Mapping + Guided mode + LLM optional
# ----------------------------
st.markdown("## 1) Mapeo de columnas (Auto → Guiado → LLM opcional)")

cols = list(df_raw.columns)

def selectbox_col(label: str, suggested: Optional[str]):
    options = ["(none)"] + cols
    idx = (options.index(suggested) if suggested in options else 0)
    return st.selectbox(label, options, index=idx)

with st.expander("🧭 Mapeo (editable)", expanded=True):
    c1, c2, c3 = st.columns(3)
    c4, c5, c6 = st.columns(3)
    c7, c8, c9 = st.columns(3)

    date_col = c1.selectbox("Fecha", ["(none)"] + cols, index=(cols.index(auto.date_col)+1) if auto.date_col in cols else 0)
    revenue_col = c2.selectbox("Ventas / Importe", ["(none)"] + cols, index=(cols.index(auto.revenue_col)+1) if auto.revenue_col in cols else 0)
    cost_col = c3.selectbox("Costo / COGS", ["(none)"] + cols, index=(cols.index(auto.cost_col)+1) if auto.cost_col in cols else 0)

    qty_col = c4.selectbox("Cantidad / Unidades", ["(none)"] + cols, index=(cols.index(auto.qty_col)+1) if auto.qty_col in cols else 0)
    category_col = c5.selectbox("Producto/Categoría/Servicio", ["(none)"] + cols, index=(cols.index(auto.category_col)+1) if auto.category_col in cols else 0)
    customer_col = c6.selectbox("Cliente (opcional)", ["(none)"] + cols, index=(cols.index(auto.customer_col)+1) if auto.customer_col in cols else 0)

    channel_col = c7.selectbox("Canal (opcional)", ["(none)"] + cols, index=(cols.index(auto.channel_col)+1) if auto.channel_col in cols else 0)
    store_col = c8.selectbox("Sucursal (opcional)", ["(none)"] + cols, index=(cols.index(auto.store_col)+1) if auto.store_col in cols else 0)
    payment_col = c9.selectbox("Método de pago (opcional)", ["(none)"] + cols, index=(cols.index(auto.payment_col)+1) if auto.payment_col in cols else 0)

m = Mapping(
    date_col=None if date_col == "(none)" else date_col,
    revenue_col=None if revenue_col == "(none)" else revenue_col,
    cost_col=None if cost_col == "(none)" else cost_col,
    qty_col=None if qty_col == "(none)" else qty_col,
    category_col=None if category_col == "(none)" else category_col,
    customer_col=None if customer_col == "(none)" else customer_col,
    channel_col=None if channel_col == "(none)" else channel_col,
    store_col=None if store_col == "(none)" else store_col,
    payment_col=None if payment_col == "(none)" else payment_col,
)

# Guided mode: if revenue missing, force user to choose numeric candidate
guided_needed = (m.revenue_col is None)
if guided_needed:
    st.warning("No detecté claramente la columna de Ventas/Importe. En modo guiado, elige cuál es el monto principal.")
    num_candidates = guess_amount_columns(df_raw)
    if num_candidates:
        pick = st.selectbox("Elige la columna que representa el monto/ventas principal", ["(none)"] + num_candidates, index=1)
        if pick != "(none)":
            m.revenue_col = pick
    else:
        st.error("No encontré columnas numéricas claras. Si tu monto está como texto, revisa el archivo o usa LLM Assist.")

# Optional LLM Assist
with st.expander("🤖 LLM Assist (opcional para mapeo + limpieza)", expanded=False):
    st.caption("Esto sirve si tus headers son raros. El LLM solo propone mapeo y reglas seguras; NO ejecutamos código del LLM.")
    use_llm = st.checkbox("Activar LLM Assist", value=False)
    llm_out = None
    rules = []

    if use_llm:
        c1, c2, c3 = st.columns(3)
        api_key = c1.text_input("API Key", type="password")
        base_url = c2.text_input("Base URL (OpenAI-compatible)", value="https://api.openai.com/v1")
        model = c3.text_input("Model", value="gpt-4o-mini")

        if st.button("Pedir sugerencia al LLM"):
            try:
                sample = df_raw.head(12).fillna("").to_dict(orient="records")
                llm_out = llm_suggest(api_key, base_url, model, cols, sample)
                st.success("Sugerencia recibida.")
                st.json(llm_out)

                # apply mapping suggestions softly
                mm = llm_out.get("mapping", {})
                for k, v in mm.items():
                    if v in cols:
                        setattr(m, k, v if v != "null" else None)

                rules = llm_out.get("rules", [])

            except Exception as e:
                st.error(f"LLM error: {e}")

    st.markdown("### Reglas de limpieza (editables)")
    st.caption("Puedes agregar 1–3 reglas típicas sin LLM también.")
    default_rules = [
        {"rule": "strip_whitespace", "col": None},
    ]
    # show editable JSON
    rules_json = st.text_area("Rules JSON", value=json.dumps(rules or default_rules, ensure_ascii=False, indent=2), height=180)
    try:
        rules = json.loads(rules_json)
        if not isinstance(rules, list):
            st.warning("Rules debe ser una lista.")
            rules = default_rules
    except Exception:
        st.warning("JSON inválido; usando reglas por defecto.")
        rules = default_rules


# Apply cleaning rules
df_clean, rule_warns = apply_cleaning(df_raw, rules if 'rules' in locals() else [{"rule": "strip_whitespace", "col": None}])
df_core, core_warns = build_core_frame(df_clean, m)

for w in rule_warns + core_warns:
    st.warning(w)

st.markdown("## 2) Resultados (3 automatizaciones)")
tabs = st.tabs(["Executive Report", "Margin Control", "Forecast"])


# ----------------------------
# TAB 1: Executive
# ----------------------------
with tabs[0]:
    st.header("Executive Report (para dueño/gerente)")
    metrics = executive_metrics(df_core, m)

    if not metrics:
        st.info("Necesito al menos la columna Ventas/Importe para generar el reporte.")
    else:
        # KPIs
        show = []
        for k, v in metrics.items():
            show.append((k, v))

        kpi_cols = st.columns(min(4, len(show)))
        for i, (k, v) in enumerate(show):
            with kpi_cols[i % len(kpi_cols)]:
                if isinstance(v, float) and ("%" in k):
                    st.metric(k, f"{v:.2%}" if pd.notna(v) else "N/A")
                else:
                    st.metric(k, f"{v:,.2f}" if pd.notna(v) else "N/A")

        # Breakdowns that matter for retail/services
        rev_col = m.revenue_col
        st.subheader("Desglose rápido (si existe dimensión)")

        dims = []
        for label, col in [
            ("Producto/Categoría", m.category_col),
            ("Cliente", m.customer_col),
            ("Canal", m.channel_col),
            ("Sucursal", m.store_col),
            ("Método de pago", m.payment_col),
        ]:
            if col and rev_col:
                dims.append((label, col))

        if not dims:
            st.info("No detecté columnas de dimensión (producto/cliente/canal/etc.). Si tu archivo las tiene, mapéalas arriba.")
        else:
            d1, d2 = st.columns(2)
            left = dims[: max(1, len(dims)//2)]
            right = dims[max(1, len(dims)//2):]

            with d1:
                for label, col in left:
                    st.markdown(f"**Top {label} por ventas**")
                    st.dataframe(top_breakdown(df_core, col, rev_col, n=10), use_container_width=True)

            with d2:
                for label, col in right:
                    st.markdown(f"**Top {label} por ventas**")
                    st.dataframe(top_breakdown(df_core, col, rev_col, n=10), use_container_width=True)

        # Simple anomaly: days with very low sales (if date exists)
        if m.date_col and m.revenue_col:
            st.subheader("Alerta simple (ventas bajas) — si hay fecha")
            tmp = df_core[[m.date_col, m.revenue_col]].dropna()
            if len(tmp) > 10:
                tmp[m.date_col] = to_datetime(tmp[m.date_col])
                tmp[m.revenue_col] = coerce_numeric(tmp[m.revenue_col])
                tmp = tmp.dropna(subset=[m.date_col])
                daily = tmp.set_index(m.date_col)[m.revenue_col].resample("D").sum()
                if daily.notna().sum() >= 10:
                    p10 = np.nanpercentile(daily.values, 10)
                    lows = daily[daily <= p10].tail(10)
                    st.write("Días en el percentil bajo de ventas (últimos):")
                    st.dataframe(lows.reset_index().rename(columns={m.date_col: "fecha", m.revenue_col: "ventas"}), use_container_width=True)
            else:
                st.caption("No hay suficientes datos para alertas por fecha.")


# ----------------------------
# TAB 2: Margin
# ----------------------------
with tabs[1]:
    st.header("Margin Control (fugas / rentabilidad)")
    if not (m.revenue_col and m.cost_col):
        st.info("Para margen necesito Ventas/Importe + Costo/COGS. Si no tienes costo, esta sección se degrada.")
        if m.revenue_col and m.qty_col:
            st.caption("Tip: si solo tienes precio unitario y cantidad, puedes convertir a ventas; si tienes costo unitario, mapéalo como costo.")
    else:
        tmp = df_core.copy()
        tmp[m.revenue_col] = coerce_numeric(tmp[m.revenue_col])
        tmp[m.cost_col] = coerce_numeric(tmp[m.cost_col])
        tmp["margen"] = tmp[m.revenue_col] - tmp[m.cost_col]
        tmp["%margen"] = np.where(tmp[m.revenue_col].abs() > 1e-9, tmp["margen"] / tmp[m.revenue_col], np.nan)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ventas", f"{tmp[m.revenue_col].sum():,.2f}")
        c2.metric("Costo", f"{tmp[m.cost_col].sum():,.2f}")
        c3.metric("Margen bruto", f"{tmp['margen'].sum():,.2f}")
        c4.metric("% margen (prom)", f"{np.nanmean(tmp['%margen']):.2%}" if np.isfinite(np.nanmean(tmp["%margen"])) else "N/A")

        st.subheader("Registros con margen negativo")
        neg = tmp[tmp["margen"] < 0]
        st.write(f"Total: **{len(neg)}**")
        st.dataframe(neg.head(50), use_container_width=True)

        if m.category_col:
            st.subheader("Margen por Producto/Categoría (Top 20 por ventas)")
            g = tmp.groupby(m.category_col, as_index=False).agg(
                ventas=(m.revenue_col, "sum"),
                costo=(m.cost_col, "sum"),
                margen=("margen", "sum")
            )
            g["%margen"] = np.where(g["ventas"].abs() > 1e-9, g["margen"] / g["ventas"], np.nan)
            g = g.sort_values("ventas", ascending=False).head(20)
            st.dataframe(g, use_container_width=True)

        st.subheader("Sensibilidad: si suben costos")
        bump = st.slider("Aumento de costo (%)", 0, 30, 5)
        bumped = (tmp[m.revenue_col] - tmp[m.cost_col] * (1 + bump/100)).sum()
        st.write(f"Margen con +{bump}% costos: **{bumped:,.2f}**")


# ----------------------------
# TAB 3: Forecast
# ----------------------------
with tabs[2]:
    st.header("Forecast (baseline, útil para compras/personal/cashflow)")
    if not (m.date_col and m.revenue_col):
        st.info("Para forecast necesito Fecha + Ventas/Importe.")
    else:
        freq_label = st.selectbox("Frecuencia", ["D (diario)", "W (semanal)", "M (mensual)"], index=1)
        freq = {"D (diario)": "D", "W (semanal)": "W", "M (mensual)": "M"}[freq_label]

        tmp = df_core[[m.date_col, m.revenue_col]].dropna()
        tmp[m.date_col] = to_datetime(tmp[m.date_col])
        tmp[m.revenue_col] = coerce_numeric(tmp[m.revenue_col])
        tmp = tmp.dropna(subset=[m.date_col])

        ts = aggregate_ts(tmp, m.date_col, m.revenue_col, freq)
        st.subheader("Serie agregada")
        st.dataframe(ts.tail(30), use_container_width=True)

        periods = st.slider("Horizonte (periodos)", 4, 26, 12)
        fc = baseline_forecast(ts, periods=periods)

        st.subheader("Forecast (y vs yhat)")
        st.line_chart(fc.set_index("ds")[["y", "yhat"]])

        st.caption("Nota: este forecast es baseline intencional. Para SaaS, puedes cambiarlo por Prophet/ARIMA/ML sin cambiar la UX.")


# ----------------------------
# Export / Portfolio glue
# ----------------------------
st.divider()
st.markdown("## 3) Export y Portafolio")
st.caption("Exporta el archivo limpio para integrarlo a otros sistemas o compartirlo con tu equipo.")

colA, colB = st.columns(2)
with colA:
    if st.button("Descargar datos limpios (CSV)"):
        st.download_button(
            label="📥 Descargar CSV limpio",
            data=df_core.to_csv(index=False).encode("utf-8"),
            file_name="cleaned_data.csv",
            mime="text/csv"
        )

with colB:
    st.info("Próximas mejoras: perfiles por empresa para reutilizar reglas y mapeos automáticamente.")
