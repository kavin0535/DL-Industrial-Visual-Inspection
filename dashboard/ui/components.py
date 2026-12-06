import html
import streamlit as st


def page_header(eyebrow, title, model_ready=None):
    left, status_col = st.columns([5, 1.2])
    with left:
        st.markdown(
            f'<div class="mx-page-eyebrow">{html.escape(str(eyebrow).upper())}</div>'
            f'<h1 class="mx-page-title">{html.escape(str(title))}</h1>',
            unsafe_allow_html=True,
        )
    with status_col:
        if model_ready is not None:
            label = "MODEL READY" if model_ready else "MODEL ISSUE"
            color = "#22C55E" if model_ready else "#EF4444"
            st.markdown(
                f'<div class="mx-model-pill"><span style="background:{color}"></span>{label}</div>',
                unsafe_allow_html=True,
            )
    st.markdown('<div class="mx-page-divider"></div>', unsafe_allow_html=True)


def card_open(extra_class=""):
    st.markdown(
        f'<div class="mx-card {html.escape(extra_class)}">',
        unsafe_allow_html=True,
    )


def card_close():
    st.markdown("</div>", unsafe_allow_html=True)


def kpi_card(label, value, caption, icon="&#9634;", accent="#5B5BF0"):
    st.markdown(
        f"""
        <div class="mx-kpi-card">
          <div class="mx-kpi-top">
            <div>
              <div class="mx-kpi-label">{html.escape(str(label).upper())}</div>
              <div class="mx-kpi-value">{html.escape(str(value))}</div>
            </div>
            <div class="mx-icon-tile" style="color:{html.escape(accent)}">{icon}</div>
          </div>
          <div class="mx-kpi-caption">{html.escape(str(caption))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def banner_card(title, subtitle, status, icon="MX", tag=None):
    status_colors = {"PASS": "#22C55E", "FAIL": "#EF4444", "REVIEW": "#F59E0B"}
    status_color = status_colors.get(status.upper(), "#8B95B5")
    safe_tag = f'<span class="mx-banner-tag">{html.escape(str(tag))}</span>' if tag else ""
    st.markdown(
        f"""
        <div class="mx-banner">
          <div class="mx-banner-left">
            <div class="mx-icon-tile mx-banner-icon">{html.escape(str(icon))}</div>
            <div>
              <div class="mx-banner-title">{html.escape(str(title))} {safe_tag}</div>
              <div class="mx-banner-meta">{html.escape(str(subtitle))}</div>
            </div>
          </div>
          <div class="mx-banner-status" style="color:{status_color}">
            <span style="background:{status_color}"></span>{html.escape(str(status))}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_label(title):
    st.markdown(
        f'<div class="mx-section-label">{html.escape(str(title).upper())}</div>',
        unsafe_allow_html=True,
    )


def score_ring(value, status):
    colors = {"PASS": "#22C55E", "FAIL": "#EF4444", "REVIEW": "#F59E0B"}
    color = colors.get(status, "#5B5BF0")
    pct = max(0.0, min(100.0, float(value)))
    st.markdown(
        f"""
        <div class="mx-score-ring" style="--ring-pct:{pct:.2f}%;--ring-color:{color}">
          <div class="mx-score-ring-inner">
            <strong>{pct:.1f}%</strong>
            <span>CONFIDENCE</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero_card(status, title, caption, stats):
    colors = {"PASS": "#22C55E", "FAIL": "#EF4444", "REVIEW": "#F59E0B"}
    color = colors.get(status, "#5B5BF0")
    stat_html = "".join(
        f'<div class="mx-hero-stat"><span>{html.escape(str(label))}</span><strong>{html.escape(str(value))}</strong></div>'
        for label, value in stats
    )
    st.markdown(
        f"""
        <div class="mx-hero-card">
          <div class="mx-hero-label">{html.escape(str(title).upper())}</div>
          <div class="mx-hero-value" style="color:{color}">{html.escape(str(status))}</div>
          <div class="mx-hero-caption">{html.escape(str(caption))}</div>
          <div class="mx-hero-stats">{stat_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state_card(title, message):
    st.markdown(
        f"""
        <div class="mx-empty-state">
          <div class="mx-empty-icon">MX</div>
          <div class="mx-empty-title">{html.escape(str(title))}</div>
          <div class="mx-empty-message">{html.escape(str(message))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(title, caption=None):
    st.markdown(f"### {html.escape(title)}")
    if caption:
        st.caption(html.escape(caption))


def status_badge(status):
    status = str(status).upper()
    styles = {
        "PASS": ("#218739", "#EAF6ED"),
        "FAIL": ("#C83C43", "#FDEEEF"),
        "REVIEW": ("#B7791F", "#FFF4DA"),
    }
    color, background = styles.get(status, ("#667085", "#EFF2F6"))
    st.markdown(
        f"""
        <span style="
            display:inline-block;
            padding:6px 12px;
            border-radius:999px;
            background:{background};
            color:{color};
            border:1px solid {color};
            font-size:13px;
            font-weight:700;
            letter-spacing:.04em;
        ">{html.escape(status)}</span>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label, value, caption=None, accent=None):
    accent = accent or "#2374AB"
    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))
    safe_caption = html.escape(str(caption)) if caption else ""

    st.markdown(
        f"""
        <div style="
            min-height:112px;
            height:100%;
            box-sizing:border-box;
            padding:16px 18px;
            border:1px solid #DCE3EC;
            border-left:4px solid {accent};
            border-radius:12px;
            background:#FFFFFF;
            box-shadow:0 4px 14px rgba(15,27,45,.05);
            transition:transform 180ms ease, box-shadow 180ms ease;
        ">
            <div style="color:#667085;font-size:13px;font-weight:600;">{safe_label}</div>
            <div style="color:#18202A;font-size:28px;font-weight:700;margin-top:5px;">{safe_value}</div>
            {f'<div style="color:#667085;font-size:12px;margin-top:5px;">{safe_caption}</div>' if safe_caption else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )


def empty_state(title, message, action_label=None, action_key=None):
    safe_title = html.escape(str(title))
    safe_message = html.escape(str(message))
    st.markdown(
        f"""
        <div style="
            padding:28px;
            border:1px solid #DCE3EC;
            border-radius:12px;
            background:#FFFFFF;
            text-align:center;
            box-shadow:0 4px 14px rgba(15,27,45,.04);
        ">
            <div style="color:#18202A;font-size:18px;font-weight:700;">{safe_title}</div>
            <div style="color:#667085;font-size:14px;margin-top:8px;">{safe_message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if action_label:
        return st.button(action_label, type="primary", key=action_key)
    return False
