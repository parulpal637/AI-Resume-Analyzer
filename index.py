import streamlit as st
import fitz
import re

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)


# =========================================================
# TITLE
# =========================================================

st.title("🤖 AI Resume Analyzer & Job Matcher")

st.write(
    "Upload your resume and paste a Job Description "
    "to analyze your skills, skill gaps and job match."
)


# =========================================================
# LOAD AI MODEL
# =========================================================

@st.cache_resource
def load_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


model = load_model()


# =========================================================
# SKILL DATABASE
# =========================================================

skill_list = [

    # Programming
    "python",
    "java",
    "c",
    "c++",
    "c#",
    "javascript",
    "typescript",
    "r",
    "go",

    # Web
    "html",
    "css",
    "react",
    "node.js",
    "flask",
    "django",
    "streamlit",

    # Data
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "pandas",
    "numpy",
    "matplotlib",
    "seaborn",
    "excel",
    "power bi",
    "tableau",

    # Machine Learning
    "machine learning",
    "deep learning",
    "supervised learning",
    "unsupervised learning",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "keras",

    # AI / NLP
    "artificial intelligence",
    "nlp",
    "natural language processing",
    "llm",
    "llms",
    "generative ai",
    "rag",
    "retrieval augmented generation",
    "ai agents",
    "langchain",
    "transformers",
    "hugging face",
    "fine-tuning",
    "computer vision",
    "opencv",

    # ML concepts
    "linear regression",
    "logistic regression",
    "decision tree",
    "random forest",
    "xgboost",
    "clustering",
    "feature engineering",
    "model evaluation",

    # Tools
    "git",
    "github",
    "docker",
    "jupyter",
    "vs code",
    "aws",
    "azure",
    "google cloud"
]


# =========================================================
# FUNCTION: EXTRACT PDF TEXT
# =========================================================

def extract_pdf_text(uploaded_file):

    pdf = fitz.open(
        stream=uploaded_file.read(),
        filetype="pdf"
    )

    text = ""

    for page in pdf:

        text += page.get_text()

        text += "\n"

    pdf.close()

    return text


# =========================================================
# FUNCTION: EXTRACT SKILLS
# =========================================================

def extract_skills(text):

    text_lower = text.lower()

    found_skills = []

    for skill in skill_list:

        pattern = (r"(?<!\w)"+ re.escape(skill.lower())+r"(?!\w)")

        if re.search(pattern, text_lower):

            found_skills.append(skill)

    return found_skills


# =========================================================
# FUNCTION: EMBEDDING SIMILARITY
# =========================================================

def calculate_similarity(model, resume_text, jd_text):

    resume_embedding = model.encode(
        [resume_text]
    )

    jd_embedding = model.encode(
        [jd_text]
    )

    similarity = cosine_similarity(
        resume_embedding,
        jd_embedding
    )[0][0]

    return similarity * 100


# =========================================================
# FUNCTION: SEMANTIC SKILL MATCHING
# =========================================================

def semantic_skill_matching(
    model,
    resume_skills,
    jd_skills,
    threshold=0.65
):

    if not resume_skills or not jd_skills:

        return [], jd_skills

    resume_embeddings = model.encode(
        resume_skills
    )

    jd_embeddings = model.encode(
        jd_skills
    )

    similarity_matrix = cosine_similarity(
        resume_embeddings,
        jd_embeddings
    )

    matched_skills = set()

    for i, resume_skill in enumerate(
        resume_skills
    ):

        best_match_index = similarity_matrix[
            i
        ].argmax()

        best_score = similarity_matrix[
            i
        ][best_match_index]

        jd_skill = jd_skills[
            best_match_index
        ]

        if best_score >= threshold:

            matched_skills.add(
                (resume_skill, jd_skill)
            )

    matched_jd_skills = {
        pair[1]
        for pair in matched_skills
    }

    missing_skills = [
        skill
        for skill in jd_skills
        if skill not in matched_jd_skills
    ]

    return (
        list(matched_skills),
        missing_skills
    )


# =========================================================
# RESUME UPLOAD
# =========================================================

uploaded_resume = st.file_uploader(
    "📄 Upload Resume",
    type=["pdf"]
)


# =========================================================
# JOB DESCRIPTION
# =========================================================

job_description = st.text_area(
    "💼 Paste Job Description",
    height=300,
    placeholder="Paste the complete job description here..."
)


# =========================================================
# ANALYZE BUTTON
# =========================================================

if st.button(
    "🚀 Analyze Resume",
    use_container_width=True
):

    if uploaded_resume is None:

        st.warning(
            "Please upload your resume first."
        )

        st.stop()


    if not job_description.strip():

        st.warning(
            "Please paste the Job Description."
        )

        st.stop()


    # =====================================================
    # EXTRACT RESUME TEXT
    # =====================================================

    with st.spinner(
        "Extracting resume text..."
    ):

        resume_text = extract_pdf_text(
            uploaded_resume
        )


    # =====================================================
    # EXTRACT SKILLS
    # =====================================================

    resume_skills = extract_skills(
        resume_text
    )

    jd_skills = extract_skills(
        job_description
    )


    # =====================================================
    # EXACT MATCHING
    # =====================================================

    resume_skill_set = set(
        resume_skills
    )

    jd_skill_set = set(
        jd_skills
    )

    exact_matched_skills = (
        resume_skill_set
        .intersection(jd_skill_set)
    )

    missing_exact_skills = (
        jd_skill_set
        - resume_skill_set
    )


    # =====================================================
    # SEMANTIC MATCHING
    # =====================================================

    with st.spinner(
        "Running semantic AI matching..."
    ):

        semantic_matches, semantic_missing = (
            semantic_skill_matching(
                model,
                resume_skills,
                jd_skills
            )
        )


    # =====================================================
    # SKILL MATCH PERCENTAGE
    # =====================================================

    if len(jd_skills) > 0:

        skill_match_percentage = (
            len(exact_matched_skills)
            / len(jd_skills)
        ) * 100

    else:

        skill_match_percentage = 0


    # =====================================================
    # OVERALL TEXT SIMILARITY
    # =====================================================

    with st.spinner(
        "Calculating overall resume-JD similarity..."
    ):

        overall_similarity = (
            calculate_similarity(
                model,
                resume_text,
                job_description
            )
        )


    # =====================================================
    # FINAL SCORE
    # =====================================================

    final_score = (
        skill_match_percentage * 0.6
        + overall_similarity * 0.4
    )


    # =====================================================
    # RESULTS
    # =====================================================

    st.divider()

    st.subheader(
        "📊 Resume Analysis"
    )


    # =====================================================
    # SCORE COLUMNS
    # =====================================================

    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Skill Match",
            f"{skill_match_percentage:.1f}%"
        )


    with col2:

        st.metric(
            "Resume-JD Similarity",
            f"{overall_similarity:.1f}%"
        )


    with col3:

        st.metric(
            "Overall Match",
            f"{final_score:.1f}%"
        )


    # =====================================================
    # RESUME SKILLS
    # =====================================================

    st.subheader(
        "🧑‍💻 Resume Skills"
    )

    if resume_skills:

        st.write(
            ", ".join(resume_skills)
        )

    else:

        st.info(
            "No predefined skills detected in resume."
        )


    # =====================================================
    # JD SKILLS
    # =====================================================

    st.subheader(
        "💼 Job Description Skills"
    )

    if jd_skills:

        st.write(
            ", ".join(jd_skills)
        )

    else:

        st.info(
            "No predefined skills detected in JD."
        )


    # =====================================================
    # EXACT MATCHED SKILLS
    # =====================================================

    st.subheader(
        "✅ Matched Skills"
    )

    if exact_matched_skills:

        st.success(
            ", ".join(
                sorted(exact_matched_skills)
            )
        )

    else:

        st.warning(
            "No exact skills matched."
        )


    # =====================================================
    # MISSING SKILLS
    # =====================================================

    st.subheader(
        "❌ Missing Skills"
    )

    if missing_exact_skills:

        st.error(
            ", ".join(
                sorted(missing_exact_skills)
            )
        )

    else:

        st.success(
            "No major missing skills detected."
        )


    # =====================================================
    # SEMANTIC MATCHES
    # =====================================================

    st.subheader(
        "🧠 Semantic Skill Matches"
    )

    if semantic_matches:

        for resume_skill, jd_skill in (
            semantic_matches
        ):

            st.write(
                f"**{resume_skill}** ↔ "
                f"**{jd_skill}**"
            )

    else:

        st.info(
            "No semantic matches detected."
        )


    # =====================================================
    # RECOMMENDATIONS
    # =====================================================

    st.subheader(
        "💡 Recommendations"
    )

    if missing_exact_skills:

        st.write(
            "Consider improving or demonstrating "
            "these skills in your resume:"
        )

        for skill in sorted(
            missing_exact_skills
        ):

            st.write(
                f"- {skill}"
            )

    else:

        st.success(
            "Your resume covers the major "
            "skills detected in this JD."
        )


    # =====================================================
    # RESUME TEXT PREVIEW
    # =====================================================

    with st.expander(
        "📄 View Extracted Resume Text"
    ):

        st.text(
            resume_text
        )