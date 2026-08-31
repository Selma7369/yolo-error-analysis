"""
Interface graphique — Projet TER
Analyse des erreurs sémantiques des modèles légers de détection d'objets
(YOLOv5s vs YOLOv8n)

Lancer avec :
    streamlit run app/streamlit_app.py
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw

from app_helpers import (
    MODEL_LABELS,
    get_error_image_ids,
    get_error_type_counts,
    load_errors,
    load_map_by_class,
    load_matching_results,
    load_source_image,
    load_summary_results,
)
from error_card_renderer import build_visual_data, render_error_card
from model_loader import run_inference

# ============================================================
# CONFIGURATION DE LA PAGE + STYLE
# ============================================================

st.set_page_config(
    page_title="TER — Analyse des erreurs YOLO",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0e1117; }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    
    .metric-card {
        background-color: #1c1f26;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 8px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.3);
    }

    .badge {
        display: inline-block;
        border-radius: 999px;
        padding: 4px 14px;
        font-weight: 600;
        font-size: 0.85rem;
        margin-right: 8px;
    }

    .section-card {
        background-color: #1c1f26;
        border-radius: 14px;
        padding: 20px;
        margin-bottom: 16px;
    }

    .stat-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-bottom: 16px;
    }

    .stat-card {
        background-color: #1c1f26;
        border-radius: 12px;
        padding: 12px 16px;
        flex: 1;
        min-width: 70px;
        margin-bottom: 10px;
    }

    .stat-label {
        font-size: 0.75rem;
        color: #9aa0aa;
        display: flex;
        align-items: center;
        gap: 6px;
        margin-bottom: 4px;
    }

    .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        color: #f0f2f6;
    }

    .dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
    }

    .list-header {
        font-size: 0.8rem;
        font-weight: 700;
        color: #9aa0aa;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin: 4px 0 6px 0;
    }

    .count-badge {
        background-color: #2b2f3a;
        color: #9aa0aa;
        border-radius: 999px;
        padding: 1px 8px;
        font-size: 0.7rem;
        margin-left: auto;
    }

    .list-box {
        background-color: #1c1f26;
        border-radius: 12px;
        padding: 10px 12px;
        max-height: 320px;
        overflow-y: auto;
    }

    .list-row {
        font-size: 0.85rem;
        color: #d8dbe0;
        padding: 6px 2px;
        border-bottom: 1px solid #2b2f3a;
        display: flex;
        align-items: center;
        gap: 8px;
    }

    .list-row:last-child {
        border-bottom: none;
    }

    /* Masquer le bouton plein-écran natif de Streamlit sur les images */
    [data-testid="stImage"] button {
        display: none !important;
    }
    [data-testid="StyledFullScreenButton"] {
        display: none !important;
    }

    /* Améliorer la netteté des images redimensionnées (composite d'erreurs) */
    [data-testid="stImage"] img {
        image-rendering: -webkit-optimize-contrast;
        image-rendering: crisp-edges;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Analyse des erreurs sémantiques — YOLOv5s vs YOLOv8n")

tab_detection, tab_errors, tab_comparison = st.tabs(
    ["Détection", "Visualisation des erreurs", "Comparaison entre modèles"]
)

# ============================================================
# ONGLET 1 — DÉTECTION (affichage des détections)
# ============================================================

CLASS_COLORS = {
    "person": "#00c2ff",
    "bicycle": "#b06bff",
    "car": "#fa5abe",
    "bus": "#ff5a5a",
    "cat": "#00d682",
    "dog": "#ffd600",
}
DEFAULT_CLASS_COLOR = "#9aa0aa"

MODEL_BADGE_COLORS = {
    "yolov5": "#3a3f4a",
    "yolov8": "#3a3f4a",
}


def draw_detections(image, detections):
    """Dessine les boîtes de détection, une couleur fixe par classe."""
    from error_card_renderer import load_font

    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)

    ref = min(annotated.width, annotated.height)
    line_width = max(2, ref // 200)
    font_size = max(13, ref // 45)
    font = load_font(font_size, bold=True)

    for det in detections:
        color_hex = CLASS_COLORS.get(det["class_name"], DEFAULT_CLASS_COLOR)
        color_rgb = tuple(int(color_hex.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))

        box = tuple(int(v) for v in det["box"])
        draw.rectangle(box, outline=color_rgb, width=line_width)

        label = f"{det['class_name']} {det['confidence']:.2f}"
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w, text_h = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]

        label_x, label_y = box[0], max(0, box[1] - text_h - 8)
        draw.rounded_rectangle(
            (label_x, label_y, label_x + text_w + 10, label_y + text_h + 8),
            radius=4, fill=color_rgb,

        )
        draw.text((label_x + 5, label_y + 3), label, fill="white", font=font)

    return annotated


def resize_for_display(image, max_width=640):
    """Ne redimensionne que si l'image dépasse max_width — jamais d'agrandissement flou."""
    if image.width <= max_width:
        return image
    ratio = max_width / image.width
    return image.resize((max_width, int(image.height * ratio)), Image.Resampling.LANCZOS)


def build_stats_html(detections):
    """Construit le panneau de stats (compteur, confiance moyenne, classes détectées)."""
    if not detections:
        return '<div class="stat-card">Aucune détection.</div>'

    avg_conf = sum(d["confidence"] for d in detections) / len(detections)

    class_counts = {}
    for d in detections:
        class_counts[d["class_name"]] = class_counts.get(d["class_name"], 0) + 1

    class_rows = "".join(
        f'<div class="list-row"><span class="dot" '
        f'style="background-color:{CLASS_COLORS.get(cls, DEFAULT_CLASS_COLOR)}"></span>'
        f'{cls}<span class="count-badge">{count}</span></div>'
        for cls, count in sorted(class_counts.items(), key=lambda x: -x[1])
    )

    return (
        '<div class="stat-row">'
        f'<div class="stat-card"><div class="stat-label">Détections</div>'
        f'<div class="stat-value">{len(detections)}</div></div>'
        f'<div class="stat-card"><div class="stat-label">Confiance moyenne</div>'
        f'<div class="stat-value">{avg_conf:.2f}</div></div>'
        '</div>'
        '<div class="list-header">Classes détectées</div>'
        f'<div class="list-box">{class_rows}</div>'
    )


with tab_detection:
    st.subheader("Détection en direct")

    uploaded_file = st.file_uploader(
        "Choisir une image", type=["jpg", "jpeg", "png"], label_visibility="collapsed"
    )

    st.markdown("**Modèle(s) à utiliser**")

    if "detect_model_choice" not in st.session_state:
        st.session_state.detect_model_choice = "yolov5"

    model_options = [
        ("yolov5", "YOLOv5s"),
        ("yolov8", "YOLOv8n"),
        ("les_deux", "Comparer les deux"),
    ]
    btn_cols = st.columns(3)
    for col, (key, label) in zip(btn_cols, model_options):
        with col:
            is_active = st.session_state.detect_model_choice == key
            if st.button(
                label, key=f"model_btn_{key}", use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.detect_model_choice = key
                st.rerun()

    model_choice = st.session_state.detect_model_choice

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")

        analyze_clicked = st.button("Analyser", type="primary")

        if analyze_clicked:
            models_to_run = (
                ["yolov5", "yolov8"] if model_choice == "les_deux" else [model_choice]
            )

            if len(models_to_run) == 1:
                # --------------------------------------------------
                # UN SEUL MODÈLE : image et infos côte à côte
                # --------------------------------------------------
                model_name = models_to_run[0]

                with st.spinner(f"Inférence {MODEL_LABELS[model_name]}..."):
                    try:
                        detections = run_inference(model_name, image)
                    except NotImplementedError as exc:
                        st.error(str(exc))
                        detections = []

                annotated = draw_detections(image, detections)
                display_image = resize_for_display(annotated, max_width=850)

                img_col, info_col = st.columns([1, 1], gap="small")

                with img_col:
                    st.markdown(
                        f'<span class="badge" style="background-color:'
                        f'{MODEL_BADGE_COLORS[model_name]}">'
                        f'{MODEL_LABELS[model_name]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.image(display_image, use_container_width=False)

                with info_col:
                    st.markdown(build_stats_html(detections), unsafe_allow_html=True)

            else:
                # --------------------------------------------------
                # DEUX MODÈLES : une colonne par modèle, empilé
                # --------------------------------------------------
                result_cols = st.columns(2)

                for col, model_name in zip(result_cols, models_to_run):
                    with col:
                        st.markdown(
                            f'<span class="badge" style="background-color:'
                            f'{MODEL_BADGE_COLORS[model_name]}">'
                            f'{MODEL_LABELS[model_name]}</span>',
                            unsafe_allow_html=True,
                        )

                        with st.spinner(f"Inférence {MODEL_LABELS[model_name]}..."):
                            try:
                                detections = run_inference(model_name, image)
                            except NotImplementedError as exc:
                                st.error(str(exc))
                                detections = []

                        annotated = draw_detections(image, detections)
                        display_image = resize_for_display(annotated, max_width=520)

                        st.image(display_image, use_container_width=False)
                        st.markdown(build_stats_html(detections), unsafe_allow_html=True)

            legend_html = "".join(
                f'<span class="badge" style="background-color:{color}">{cls}</span>'
                for cls, color in CLASS_COLORS.items()
            )
            st.markdown(f'<div style="margin-top:12px;">{legend_html}</div>',
                        unsafe_allow_html=True)
    else:
        st.info("Charge une image pour lancer une détection.")


# ============================================================
# ONGLET 2 — VISUALISATION DES ERREURS
# ============================================================

with tab_errors:
    st.subheader("Visualisation des erreurs")

    col_a, col_b = st.columns(2)
    with col_a:
        err_model = st.selectbox(
            "Modèle", options=["yolov5", "yolov8"],
            format_func=lambda x: MODEL_LABELS[x], key="err_model",
        )
    with col_b:
        err_split = st.selectbox(
            "Jeu d'images", options=["dev", "test"], index=1, key="err_split"
        )

    image_ids = sorted(
        set(get_error_image_ids("yolov5", err_split))
        | set(get_error_image_ids("yolov8", err_split))
    )

    if not image_ids:
        st.warning("Aucune donnée d'erreur trouvée pour cette configuration.")
    else:
        if "err_selected_image_id" not in st.session_state:
            st.session_state.err_selected_image_id = image_ids[0]

        current_selection = st.session_state.err_selected_image_id
        if current_selection not in image_ids:
            current_selection = image_ids[0]

        selected_image_id = st.selectbox(
            "Image à analyser",
            options=image_ids,
            index=image_ids.index(current_selection),
        )
        st.session_state.err_selected_image_id = selected_image_id

        matching_df = load_matching_results(err_model, err_split)
        image_events = matching_df[matching_df["image_id"] == selected_image_id]

        if not (image_events["type_erreur"] != "TP").any():
            st.caption(
                f"{MODEL_LABELS[err_model]} n'a fait aucune erreur sur cette image "
                f"(uniquement des TP)."
            )

        original_image = load_source_image(selected_image_id, err_split)

        if original_image is None:
            st.error(
                f"Image source introuvable pour {selected_image_id} "
                f"(vérifie le chemin dans app_helpers.py)."
            )
        else:
            ground_truths, gt_status, predictions, prediction_status = build_visual_data(
                image_events
            )

            error_card = render_error_card(
                original_image,
                selected_image_id,
                MODEL_LABELS[err_model],
                err_split,
                ground_truths,
                gt_status,
                predictions,
                prediction_status,
            )

            target_width = 1500
            if error_card.width > target_width:
                ratio = target_width / error_card.width
                display_image = error_card.resize(
                    (target_width, int(error_card.height * ratio)),
                    Image.Resampling.LANCZOS,
                )
            else:
                display_image = error_card

            st.image(display_image, use_container_width=False)

# ============================================================
# ONGLET 3 — COMPARAISON ENTRE MODÈLES
# ============================================================

with tab_comparison:
    st.subheader("Comparaison YOLOv5s vs YOLOv8n")

    summary_df = load_summary_results()

    if summary_df.empty:
        st.warning("results/summary_results.csv introuvable.")
    else:
        split_choice = st.radio(
            "Jeu de données", options=["dev", "test"], index=1, horizontal=True, key="comp_split"
        )

        filtered = summary_df[summary_df["split"].str.lower() == split_choice]

        st.markdown("**Tableau récapitulatif**")
        st.dataframe(filtered, use_container_width=True, hide_index=True)

        col1, col2 = st.columns(2)

        with col1:
            fig1 = go.Figure()
            for _, row in filtered.iterrows():
                fig1.add_trace(
                    go.Bar(
                        name=row["model"],
                        x=["Precision", "Recall", "F1"],
                        y=[row["precision"], row["recall"], row["f1"]],
                    )
                )
            fig1.update_layout(
                barmode="group",
                title="Precision / Recall / F1",
                template="plotly_dark",
                yaxis_tickformat=".0%",
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = go.Figure()
            for _, row in filtered.iterrows():
                fig2.add_trace(
                    go.Bar(
                        name=row["model"],
                        x=["mAP@0.50", "mAP@0.50:0.95"],
                        y=[row["mAP@0.50"], row["mAP@0.50:0.95"]],
                    )
                )
            fig2.update_layout(
                barmode="group",
                title="mAP@0.50 / mAP@0.50:0.95",
                template="plotly_dark",
                yaxis_tickformat=".0%",
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("---")
        st.markdown("**Types d'erreurs — YOLOv5s vs YOLOv8n**")

        error_types = ["FP_NO_MATCH", "FP_LOCALIZATION", "CONFUSION", "FN"]
        fig3 = go.Figure()
        for model_name in ["yolov5", "yolov8"]:
            counts = get_error_type_counts(model_name, split_choice)
            fig3.add_trace(
                go.Bar(
                    name=MODEL_LABELS[model_name],
                    x=error_types,
                    y=[counts.get(t, 0) for t in error_types],
                )
            )
        fig3.update_layout(
            barmode="group", title="Répartition des erreurs", template="plotly_dark"
        )
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("---")
        st.markdown("**mAP par classe**")
        col_v5, col_v8 = st.columns(2)
        with col_v5:
            st.markdown("YOLOv5s")
            st.dataframe(
                load_map_by_class("yolov5", split_choice),
                use_container_width=True,
                hide_index=True,
            )
        with col_v8:
            st.markdown("YOLOv8n")
            st.dataframe(
                load_map_by_class("yolov8", split_choice),
                use_container_width=True,
                hide_index=True,
            )