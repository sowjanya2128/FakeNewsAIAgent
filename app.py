
import streamlit as st

from agent import verify_news_claim


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Fake News & Fact Verification Agent",
    page_icon="🤖",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 18px;
        color: #666;
        margin-bottom: 30px;
    }

    .result-box {
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #ddd;
        margin-bottom: 15px;
    }

    .section-title {
        font-size: 24px;
        font-weight: 600;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🤖 AI Fake News & Fact Verification Agent</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Detect misleading claims using RoBERTa, web evidence and DeBERTa NLI'
    '</div>',
    unsafe_allow_html=True
)


st.markdown("---")


# ============================================================
# CLAIM INPUT
# ============================================================

st.markdown(
    '<div class="section-title">📝 Enter a News Claim</div>',
    unsafe_allow_html=True
)

claim = st.text_area(
    "Enter the claim you want to verify:",
    height=140,
    placeholder=(
        "Example: The Earth is round."
    )
)


analyze = st.button(
    "🔍 Analyze Claim",
    use_container_width=True
)


# ============================================================
# ANALYSIS
# ============================================================

if analyze:

    if not claim.strip():

        st.warning(
            "⚠️ Please enter a news claim."
        )

    else:

        with st.spinner(
            "🤖 Analyzing claim and searching for evidence..."
        ):

            result = verify_news_claim(
                claim,
                max_evidence=5
            )


        prediction = result[
            "news_result"
        ]

        news_confidence = result[
            "news_confidence"
        ]

        final_result = result[
            "final_result"
        ]

        evidence = result[
            "evidence"
        ]


        # ====================================================
        # AI CLASSIFICATION
        # ====================================================

        st.markdown("---")

        st.markdown(
            '<div class="section-title">'
            '🧠 AI Classification'
            '</div>',
            unsafe_allow_html=True
        )

        col1, col2 = st.columns(2)

        with col1:

            if prediction == "REAL NEWS":

                st.success(
                    f"✅ {prediction}"
                )

            else:

                st.error(
                    f"❌ {prediction}"
                )

        with col2:

            st.metric(
                "RoBERTa Confidence",
                f"{news_confidence:.2f}%"
            )


        # ====================================================
        # FINAL VERIFICATION
        # ====================================================

        st.markdown("---")

        st.markdown(
            '<div class="section-title">'
            '🔎 Final Fact Verification'
            '</div>',
            unsafe_allow_html=True
        )


        if final_result == "SUPPORTED":

            st.success(
                "✅ SUPPORTED — "
                "The available evidence supports the claim."
            )

        elif final_result == "CONTRADICTED":

            st.error(
                "❌ CONTRADICTED — "
                "The available evidence contradicts the claim."
            )

        else:

            st.warning(
                "⚠️ UNVERIFIED — "
                "The available evidence is not sufficient "
                "to verify the claim."
            )


        # ====================================================
        # EVIDENCE SUMMARY
        # ====================================================

        st.markdown("---")

        st.markdown(
            '<div class="section-title">'
            '🌐 Evidence Analysis'
            '</div>',
            unsafe_allow_html=True
        )

        st.metric(
            "Sources Analyzed",
            len(evidence)
        )


        # ====================================================
        # EVIDENCE DETAILS
        # ====================================================

        if evidence:

            for i, item in enumerate(
                evidence,
                start=1
            ):

                with st.expander(
                    f"Evidence {i}: {item['title']}"
                ):

                    st.write(
                        item["snippet"]
                    )


                    nli_label = item[
                        "nli_label"
                    ]

                    nli_confidence = item[
                        "nli_confidence"
                    ]


                    st.markdown(
                        "### 🧩 NLI Analysis"
                    )


                    if nli_label == "ENTAILMENT":

                        st.success(
                            f"🟢 {nli_label}"
                        )

                    elif nli_label == "CONTRADICTION":

                        st.error(
                            f"🔴 {nli_label}"
                        )

                    else:

                        st.warning(
                            f"🟡 {nli_label}"
                        )


                    st.metric(
                        "NLI Confidence",
                        f"{nli_confidence:.2f}%"
                    )


                    if item["url"]:

                        st.markdown(
                            f"[🔗 View Source]({item['url']})"
                        )

        else:

            st.info(
                "No web evidence was found for this claim."
            )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "AI Fake News & Fact Verification Agent | "
    "RoBERTa + DeBERTa NLI + Web Evidence"
)
