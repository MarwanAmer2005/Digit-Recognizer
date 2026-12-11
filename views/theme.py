"""Look and feel: custom CSS, hero banner and the light / dark switch."""
import streamlit as st
import streamlit.components.v1 as components

CSS = """
<style>
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1250px; }
h1, h2, h3 { letter-spacing: -0.01em; }

/* hero banner */
.hero { background: linear-gradient(120deg, #4f46e5 0%, #7c3aed 55%, #14b8a6 100%);
        padding: 2.1rem 2.3rem; border-radius: 24px; margin-bottom: 1.4rem;
        box-shadow: 0 14px 34px rgba(79,70,229,.28); }
.hero h1 { color: #fff !important; margin: 0; font-size: 2.3rem; font-weight: 800; }
.hero p  { color: rgba(255,255,255,.92) !important; margin: .5rem 0 0; font-size: 1.05rem; }
.hero .chip { display:inline-block; margin: .9rem .4rem 0 0; padding: .22rem .8rem; border-radius: 999px;
        background: rgba(255,255,255,.18); color:#fff; font-size:.82rem; font-weight:600; }

/* cards (work in light and dark) */
.card { border: 1px solid rgba(128,128,128,.25); border-radius: 18px; padding: 1.1rem 1.2rem;
        background: rgba(128,128,128,.07); height: 100%; }
.card .num { display:inline-flex; width: 30px; height: 30px; align-items:center; justify-content:center;
        border-radius: 10px; background: linear-gradient(120deg,#4f46e5,#7c3aed); color:#fff;
        font-weight:800; margin-bottom:.5rem; }
.card h4 { margin: 0 0 .25rem 0; font-size: 1.05rem; }
.card p  { margin: 0; font-size: .92rem; opacity: .85; }
.badge { display:inline-block; padding:.15rem .65rem; border-radius:999px; font-size:.78rem; font-weight:700;
         background: rgba(79,70,229,.14); color:#6366f1; margin-right:.35rem; }
.badge.green { background: rgba(20,184,166,.16); color:#0d9488; }

[data-testid="stMetric"] { border: 1px solid rgba(128,128,128,.25); border-radius: 18px;
        padding: .85rem 1.1rem; background: rgba(128,128,128,.07); }
.stTabs [data-baseweb="tab-list"] { gap: 4px; }
.stTabs [data-baseweb="tab"] { border-radius: 12px 12px 0 0; padding: .55rem 1.05rem; font-weight: 600; }
.stButton > button, .stDownloadButton > button { border-radius: 14px; font-weight: 600; }
[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
img { border-radius: 14px; }
</style>
"""

SWITCH_HTML = """
<style>
  body{margin:0;font-family:system-ui,sans-serif}
  .row{display:flex;gap:8px}
  button{flex:1;padding:8px 6px;border:0;border-radius:12px;color:#fff;font-weight:700;font-size:13px;
         cursor:pointer;background:linear-gradient(120deg,#4f46e5,#7c3aed)}
  button.dark{background:linear-gradient(120deg,#1e1b4b,#312e81)}
  button:hover{filter:brightness(1.12)}
</style>
<div class="row">
  <button onclick="setTheme('Light')">☀️ Light</button>
  <button class="dark" onclick="setTheme('Dark')">🌙 Dark</button>
</div>
<script>
// Streamlit keeps the chosen theme in localStorage. We (1) make LIGHT the default on the first
// visit even when the computer is in dark mode, and (2) let the buttons switch it.
const FLAG = 'digit_theme_init';
function keys(ls) {
  const k = Object.keys(ls).filter(x => x.startsWith('stActiveTheme'));
  return k.length ? k : ['stActiveTheme-/-v2'];
}
function write(ls, name) {
  keys(ls).forEach(k => {
    let old = null; try { old = JSON.parse(ls.getItem(k)); } catch (e) {}
    ls.setItem(k, JSON.stringify(old && typeof old === 'object' ? Object.assign({}, old, {name}) : name));
  });
}
function setTheme(name) {
  try { write(window.parent.localStorage, name); window.parent.location.reload(); }
  catch (e) { alert('Use the menu (three dots, top right) and choose Light or Dark.'); }
}
try {
  const ls = window.parent.localStorage;
  if (!ls.getItem(FLAG)) { ls.setItem(FLAG, '1'); write(ls, 'Light'); window.parent.location.reload(); }
} catch (e) {}
</script>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle, chips=()):
    chips_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p>{chips_html}</div>',
                unsafe_allow_html=True)


def page_header(title, subtitle):
    st.markdown(f"## {title}")
    st.caption(subtitle)


def card(number, title, text):
    st.markdown(f'<div class="card"><div class="num">{number}</div><h4>{title}</h4><p>{text}</p></div>',
                unsafe_allow_html=True)


def theme_switch():
    # st.iframe replaces components.v1.html in recent Streamlit versions
    if hasattr(st, "iframe"):
        st.iframe(SWITCH_HTML, height=48)
    else:
        components.html(SWITCH_HTML, height=48)
