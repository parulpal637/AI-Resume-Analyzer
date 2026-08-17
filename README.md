# 🤖 AI Resume Analyzer & Job Matcher

An AI-powered Streamlit application that analyzes a resume against a Job Description (JD), identifies skills, calculates skill matching, and provides an overall resume-JD similarity score.

## 🚀 Features

* 📄 Upload a resume in PDF format
* 💼 Paste a complete Job Description
* 🧑‍💻 Extract skills from the resume
* 🔍 Extract required skills from the Job Description
* ✅ Find exact skill matches
* ❌ Identify missing skills
* 🧠 Perform semantic skill matching using Sentence Transformers
* 📊 Calculate overall resume-JD similarity
* 💯 Generate an overall match score
* 💡 Provide skill-based recommendations
* 📄 Preview extracted resume text

## 🛠️ Technologies Used

* Python
* Streamlit
* PyMuPDF (fitz)
* Sentence Transformers
* Scikit-learn
* Regular Expressions (re)

## 🤖 AI Model

The application uses the `all-MiniLM-L6-v2` pre-trained Sentence Transformer model.

It converts text into numerical embeddings, which are used to calculate semantic similarity between the resume and Job Description.

## ⚙️ How It Works

1. Upload a resume PDF.
2. Paste the Job Description.
3. Extract text from the uploaded PDF.
4. Detect predefined skills from both the resume and JD.
5. Perform exact skill matching.
6. Perform semantic skill matching using embeddings.
7. Calculate resume-JD text similarity.
8. Generate the final match score.
9. Display matched skills, missing skills, semantic matches, and recommendations.

## 📊 Scoring

The final score combines:

* **60%** — Skill Match Percentage
* **40%** — Overall Resume-JD Similarity

```text
Final Score = (Skill Match × 0.6) + (Overall Similarity × 0.4)
```

## ▶️ Run Locally

Install the required dependencies:

```bash
pip install streamlit pymupdf sentence-transformers scikit-learn
```

Then run:

```bash
streamlit run index.py
```

## 📁 Project Structure

```text
AI-Resume-Analyzer/
│
├── index.py
└── README.md
```

## 🎯 Purpose

This project helps job seekers quickly understand how well their resume matches a particular Job Description and identify important skills that may be missing from their resume.
