"""Sw Monte Carlo web app (wells 1, 2 and 4).
Run:  streamlit run app.py      (the folder 'data' must be next to this file)
"""
import io, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Sw Monte Carlo", layout="wide")
LANG = st.sidebar.radio("Language / اللغة", ["English", "العربية"], horizontal=True)
AR = LANG == "العربية"
def t(ar, en):
    return ar if AR else en
if AR:
    st.markdown("<style>[data-testid='stMarkdownContainer']{direction:rtl;text-align:right}</style>",
                unsafe_allow_html=True)

WELLS = ["W1", "W2", "W4"]
ORIG = {"W1": 84, "W2": 74, "W4": 73}      # coverage (%) found with the original lists, all points
DEFAULTS = {"sw": "56, 66, 76, 86, 96, 106, 116", "hc": "16, 17, 18, 19, 20, 21, 22",
            "ma": "7, 7.5, 8, 8.5, 9, 9.5, 10, 10.5, 11", "sl": 0.3, "sp": 0.01}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v

# ------------------------------------------------------------------ data
def read_las(path):
    L = open(path, errors="ignore").read().replace("\r", "").split("\n")
    a_matches = [k for k, l in enumerate(L) if re.search(r"^\s*~A", l, re.I)]
    if not a_matches:
        raise ValueError(f"Missing ~A section in {path}")
    a = a_matches[0]
    c = [k for k, l in enumerate(L) if re.match(r"~C", l.strip(), re.I)]
    names = []
    if c:
        for l in L[c[0] + 1:a]:
            if l.strip() and l[0] not in "#~" and "." in l:
                names.append(l.split(".")[0].strip())
    df = pd.read_csv(io.StringIO("\n".join(L[a + 1:])), sep=r"\s+", header=None, engine="python")
    if len(names) != df.shape[1]:
        names = L[a].split()[1:]
    if len(names) != df.shape[1]:
        names = [f"c{i}" for i in range(df.shape[1])]
    df.columns = names
    return df.replace([-999.25, -9999.0], np.nan)

@st.cache_data
def get_well(w):
    oh = read_las(f"data/{w}_OH.las")
    sg = read_las(f"data/{w}_Sigma.las")
    if oh.columns[0] == "c0":
        oh.columns = ["DEPT", "CALI", "DEN", "GR", "PERM", "POR", "RES_DEP", "RES_MIC", "RES_SLW", "SW"]
    oh = oh.rename(columns={oh.columns[0]: "DEPT", "PHIT": "POR"})
    sg = sg.rename(columns={sg.columns[0]: "DEPT"})
    oh = oh[["DEPT", "POR", "SW"]].dropna().sort_values("DEPT")
    for col in ["POR", "SW"]:
        if oh[col].max() > 1.5:
            oh[col] = oh[col] / 100.0
    sg = sg.sort_values("DEPT").reset_index(drop=True)
    lo, hi = max(sg.DEPT.min(), oh.DEPT.min()), min(sg.DEPT.max(), oh.DEPT.max())
    sg = sg[(sg.DEPT >= lo) & (sg.DEPT <= hi)].copy()
    sg["POR"] = np.interp(sg.DEPT, oh.DEPT, oh.POR)
    sg["SW"] = np.interp(sg.DEPT, oh.DEPT, oh.SW)
    return sg[["DEPT", "SGFC", "POR", "SW"]].dropna().reset_index(drop=True)

# ------------------------------------------------------------------ model
def sw_equation(slog, phi, sw, hc, ma):
    return ((slog - ma) - phi * (hc - ma)) / (phi * (sw - hc))

def draws(L, P, sw, hc, ma, sl, sp, n, rng):
    shape = (L.shape[0], n)
    l = L + sl * rng.standard_normal(shape)
    p = np.maximum(0.01, P + sp * rng.standard_normal(shape))
    return sw_equation(l, p, rng.choice(sw, shape), rng.choice(hc, shape), rng.choice(ma, shape))

@st.cache_data(show_spinner=False)
def mc_well(w, sw, hc, ma, sl, sp, n, chunk=500):
    d, rng = get_well(w), np.random.default_rng(0)
    p10, p50, p90, out = [], [], [], []
    for i in range(0, len(d), chunk):
        part = d.iloc[i:i + chunk]
        raw = draws(part.SGFC.values[:, None], part.POR.values[:, None], sw, hc, ma, sl, sp, n, rng)
        out.append(np.mean((raw < 0) | (raw > 1), axis=1))
        q = np.percentile(np.clip(raw, 0, 1), [10, 50, 90], axis=1)
        p10.append(q[0]); p50.append(q[1]); p90.append(q[2])
    return d, np.concatenate(p10), np.concatenate(p50), np.concatenate(p90), np.concatenate(out)

def parse(s):
    try:
        return tuple(float(x) for x in re.split(r"[,;،\s]+", s.strip()) if x)
    except ValueError:
        return ()

# ------------------------------------------------------------------ sidebar
st.sidebar.header(t("الإعدادات", "Settings"))
st.sidebar.text_input(t("Σ الماء (water)", "Σ water (sigma water)"), key="sw")
st.sidebar.text_input(t("Σ الهيدروكربون (hydrocarbon)", "Σ hydrocarbon"), key="hc")
st.sidebar.text_input(t("Σ الصخر (matrix)", "Σ matrix"), key="ma")
st.sidebar.number_input(t("± Σ log (انحراف معياري)", "± Σ log (std. dev.)"), min_value=0.0, step=0.05, key="sl")
st.sidebar.number_input(t("± φ (انحراف معياري)", "± φ (std. dev.)"), min_value=0.0, step=0.005, format="%.3f", key="sp")
N = st.sidebar.selectbox(t("عدد المحاكاات في كل نقطة", "Simulations per point"), [200, 500, 1000, 2000], index=1)
st.sidebar.button(t("إعادة القوائم الأصلية", "Reset to original lists"), on_click=reset)

SW, HC, MA = parse(st.session_state.sw), parse(st.session_state.hc), parse(st.session_state.ma)
SL, SP = float(st.session_state.sl), float(st.session_state.sp)

st.title(t("محاكي Sw (Monte Carlo)", "Sw Monte Carlo Simulator"))
st.caption(t("عدم اليقين في تشبع الماء المحسوب من Sigma النبضي — الآبار 1 و2 و4 (حجر جيري نظيف)", "Uncertainty of water saturation from pulsed-neutron Sigma: wells 1, 2 and 4 (clean limestone)"))

if not (SW and HC and MA):
    st.error(t("اكتب قيمة واحدة على الأقل في كل قائمة (أرقام مفصولة بفواصل).", "Enter at least one value in each list (numbers separated by commas)."))
    st.stop()
if min(SW) <= max(HC):
    st.error(t("يجب أن تكون أصغر قيمة لـ Σ الماء أكبر من أكبر قيمة لـ Σ الهيدروكربون.", "The smallest Σ water must be larger than the largest Σ hydrocarbon."))
    st.stop()
if (SW, HC, MA) != tuple(parse(DEFAULTS[k]) for k in ("sw", "hc", "ma")):
    st.warning(t("تم تعديل القوائم: النسب أدناه محسوبة بالإعدادات الحالية، وتختلف عن النسب الأصلية.", "Lists were changed: the percentages below use the current settings and differ from the original ones."))

# ------------------------------------------------------------------ coverage per well
with st.spinner(t("جارٍ الحساب...", "Calculating...")):
    res = {w: mc_well(w, SW, HC, MA, SL, SP, N) for w in WELLS}

st.subheader(t("1. نسبة التغطية لكل بئر", "1. Coverage for each well"))
st.write(t("نسبة الأعماق التي وقعت فيها Sw الحقيقية (open-hole) داخل المدى P10 إلى P90. المتوقع نحو 80%.", "Share of depths where the real open-hole Sw fell inside the P10 to P90 range. About 80% is expected."))
rows = []
cols = st.columns(len(WELLS))
for c, w in zip(cols, WELLS):
    d, p10, p50, p90, out = res[w]
    y = d.SW.values
    cov = 100 * np.mean((y >= p10) & (y <= p90))
    c.metric(t(f"بئر {w[1:]}", f"Well {w[1:]}"), f"{cov:.0f}%", t(f"الأصلية {ORIG[w]}%", f"Original {ORIG[w]}%"), delta_color="off")
    rows.append({t("البئر", "Well"): w, t("عدد النقاط", "Points"): len(d), t("التغطية %", "Coverage %"): round(cov, 1),
                 t("عرض المدى", "Band width"): round(float(np.mean(p90 - p10)), 2),
                 t("متوسط P50", "P50 mean"): round(float(p50.mean()), 2),
                 t("متوسط open-hole", "Open-hole mean"): round(float(y.mean()), 2),
                 t("خارج 0-1 %", "Outside 0-1 %"): round(100 * float(out.mean()), 1)})
table = pd.DataFrame(rows)
st.dataframe(table, hide_index=True)
st.download_button(t("تنزيل الجدول (CSV)", "Download table (CSV)"), table.to_csv(index=False).encode("utf-8-sig"), "monte_carlo_results.csv")
st.info(t("ارتفاع التغطية وحده لا يكفي: توسيع القوائم يرفعها لكنه يعرّض المدى. الجيد هو تغطية قريبة من 80% بمدى ضيق.", "High coverage alone is not enough: widening the lists raises it but also widens the band. A good result is coverage near 80% with a narrow band."))

# ------------------------------------------------------------------ plot
st.subheader(t("2. المدى على طول البئر", "2. Band along the well"))
w = st.selectbox(t("اختر البئر", "Choose a well"), WELLS, format_func=lambda x: t(f"بئر {x[1:]}", f"Well {x[1:]}"))
d, p10, p50, p90, out = res[w]
fig, ax = plt.subplots(figsize=(5, 7))
ax.fill_betweenx(d.DEPT, p10, p90, color="tab:cyan", alpha=0.4, label="P10 - P90")
ax.plot(p50, d.DEPT, color="tab:blue", lw=0.8, label="P50")
ax.plot(d.SW, d.DEPT, "k", lw=1, label="Open-hole Sw")
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel("Sw"); ax.set_ylabel("Depth (m)"); ax.legend(fontsize=8)
st.pyplot(fig)

# ------------------------------------------------------------------ single reading
st.subheader(t("3. حساب قراءة واحدة", "3. Single reading"))
MODES = [t("إدخال يدوي", "Manual input"), t("قراءة حقيقية من البئر المختار", "Real reading from the chosen well")]
mode = st.radio(t("مصدر القراءة", "Reading source"), MODES, horizontal=True)
if mode == MODES[0]:
    c1, c2 = st.columns(2)
    slog = c1.number_input("Σ log (c.u.)", value=15.3, step=0.1)
    phi = c2.number_input(t("المسامية φ (كسر)", "Porosity φ (fraction)"), value=0.15, step=0.01, format="%.3f")
    ref = None
else:
    idx = np.linspace(0, len(d) - 1, 25).astype(int)
    k = st.selectbox(t("العمق (م)", "Depth (m)"), idx, format_func=lambda i: f"{d.DEPT[i]:.1f}")
    slog, phi, ref = float(d.SGFC[k]), float(d.POR[k]), float(d.SW[k])
    st.write(t(f"Σ log = {slog:.2f} ، φ = {phi:.3f} ، Sw من open-hole = {ref:.2f}", f"Σ log = {slog:.2f}, φ = {phi:.3f}, open-hole Sw = {ref:.2f}"))
one = np.clip(draws(np.array([[slog]]), np.array([[phi]]), SW, HC, MA, SL, SP, 20000,
                    np.random.default_rng(1)).ravel(), 0, 1)
q10, q50, q90 = np.percentile(one, [10, 50, 90])
m1, m2, m3, m4 = st.columns(4)
m1.metric("P10", f"{q10:.2f}"); m2.metric("P50", f"{q50:.2f}"); m3.metric("P90", f"{q90:.2f}"); m4.metric(t("المتوسط", "Mean"), f"{one.mean():.2f}")
if ref is not None:
    inside = q10 <= ref <= q90
    st.write(t(f"Sw من open-hole = {ref:.2f}: **{'داخل' if inside else 'خارج'}** المدى P10 إلى P90.",
               f"Open-hole Sw = {ref:.2f}: **{'inside' if inside else 'outside'}** the P10 to P90 range."))
fig2, ax2 = plt.subplots(figsize=(6, 2.5))
ax2.hist(one, bins=40, range=(0, 1), color="tab:cyan")
for q in (q10, q50, q90):
    ax2.axvline(q, color="tab:orange")
ax2.set_xlabel("Sw")
st.pyplot(fig2)

# ------------------------------------------------------------------ sensitivity
st.subheader(t("4. ما الذي يسبب عدم اليقين؟ (البئر المختار)", "4. What drives the uncertainty? (chosen well)"))
rng = np.random.default_rng(2)
s = d.iloc[np.linspace(0, len(d) - 1, min(len(d), 400)).astype(int)]
shape = (len(s), 500)
L = s.SGFC.values[:, None] + SL * rng.standard_normal(shape)
P = np.maximum(0.01, s.POR.values[:, None] + SP * rng.standard_normal(shape))
W, H, M = rng.choice(SW, shape), rng.choice(HC, shape), rng.choice(MA, shape)
swv = np.clip(sw_equation(L, P, W, H, M), 0, 1)
sens = {n: float(np.corrcoef(x.ravel(), swv.ravel())[0, 1] ** 2) if x.std() > 0 else 0.0
        for n, x in {"Σ log": L, "φ": P, t("Σ الماء", "Σ water"): W, t("Σ الهيدروكربون", "Σ hydrocarbon"): H, t("Σ الصخر", "Σ matrix"): M}.items()}
st.bar_chart(pd.Series(sens, name=t("حصة تباين Sw", "Share of Sw variance")))

st.caption(t("تقدير لعدم اليقين من محاكاة معادلة Sigma وليس قياساً. صالح للحجر الجيري النظيف بلا shale. "
             "هامش خطأ Σ log وφ تقدير وليس مقيساً. P10 تعني أن 10% من النتائج أقل من هذه القيمة.",
             "An estimate of uncertainty from simulating the Sigma equation, not a measurement. Valid for clean limestone without shale. "
             "The Σ log and φ uncertainties are assumptions, not measured. P10 means 10% of the results are lower than that value."))
