# ============================================================
# JOBFIT AI
# Complete FastAPI Backend + Gemini AI Career Chatbot
# ============================================================

import os
import re
import io
import traceback
from pathlib import Path
from typing import List

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field
from dotenv import load_dotenv

from pypdf import PdfReader
from docx import Document


# ============================================================
# GEMINI
# ============================================================

try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="JobFit AI",
    description="AI-powered Resume Analyzer and Career Assistant",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


# ============================================================
# GEMINI CLIENT
# ============================================================

gemini_client = None

if GEMINI_AVAILABLE and GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(
            api_key=GEMINI_API_KEY
        )
        print("Gemini client connected successfully.")
    except Exception as e:
        print("Gemini connection failed:", e)
else:
    print("Gemini is not configured.")
    print("Local JobFit analysis will still work.")


# ============================================================
# GLOBAL LAST ANALYSIS
# Used for report generation
# ============================================================

last_analysis = {
    "filename": "",
    "job_fit_score": 0,
    "profile": {},
    "skills": [],
    "job_skills": [],
    "matched_skills": [],
    "missing_skills": [],
    "ats_keywords": [],
    "strengths": [],
    "resume_suggestions": [],
    "recommendations": [],
    "recommended_roles": [],
    "roadmap": [],
    "projects": [],
    "internships": [],
    "certifications": [],
    "ai_summary": "",
    "resume_text": "",
    "job_description": ""
}


# ============================================================
# SKILLS DATABASE
# ============================================================

SKILLS = [
    "python",
    "java",
    "c++",
    "c",
    "javascript",
    "typescript",
    "html",
    "css",
    "react.js",
    "react",
    "node.js",
    "node",
    "express",
    "fastapi",
    "flask",
    "django",
    "sql",
    "mysql",
    "postgresql",
    "mongodb atlas",
    "mongodb",
    "firebase",
    "git",
    "github",
    "docker",
    "aws",
    "azure",
    "gcp",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "ai",
    "data science",
    "data analysis",
    "pandas",
    "numpy",
    "matplotlib",
    "scikit-learn",
    "sklearn",
    "tensorflow",
    "pytorch",
    "keras",
    "opencv",
    "mediapipe",
    "nlp",
    "natural language processing",
    "generative ai",
    "genai",
    "gemini",
    "power bi",
    "tableau",
    "excel",
    "statistics",
    "rest api",
    "api",
    "postman",
    "figma",
    "bootstrap",
    "tailwind",
    "communication",
    "problem solving",
    "teamwork",
    "leadership"
]


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# EXTRACT SKILLS
# ============================================================

def extract_skills(text: str) -> List[str]:

    normalized = normalize_text(text)

    found = []

    # Longer skills first
    sorted_skills = sorted(
        SKILLS,
        key=len,
        reverse=True
    )

    for skill in sorted_skills:

        pattern = (
            r"(?<![a-zA-Z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-zA-Z0-9])"
        )

        if re.search(pattern, normalized):

            if skill not in found:
                found.append(skill)

    return found


# ============================================================
# EXTRACT RESUME TEXT
# ============================================================

async def extract_resume_text(file: UploadFile):

    filename = file.filename or ""
    extension = Path(filename).suffix.lower()

    content = await file.read()

    # --------------------------------------------------------
    # PDF
    # --------------------------------------------------------

    if extension == ".pdf":

        try:

            reader = PdfReader(
                io.BytesIO(content)
            )

            pages = []

            for page in reader.pages:

                page_text = page.extract_text()

                if page_text:
                    pages.append(page_text)

            return "\n".join(pages)

        except Exception as e:

            raise Exception(
                f"Could not read PDF file: {e}"
            )


    # --------------------------------------------------------
    # DOCX
    # --------------------------------------------------------

    elif extension == ".docx":

        try:

            document = Document(
                io.BytesIO(content)
            )

            paragraphs = []

            for paragraph in document.paragraphs:

                if paragraph.text.strip():

                    paragraphs.append(
                        paragraph.text
                    )

            return "\n".join(paragraphs)

        except Exception as e:

            raise Exception(
                f"Could not read DOCX file: {e}"
            )


    # --------------------------------------------------------
    # TXT
    # --------------------------------------------------------

    elif extension == ".txt":

        return content.decode(
            "utf-8",
            errors="ignore"
        )


    else:

        raise Exception(
            "Unsupported file format. "
            "Please upload PDF, DOCX, or TXT."
        )


# ============================================================
# PROFILE EXTRACTION
# ============================================================

def extract_profile(text: str):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    name = "Not detected"

    # --------------------------------------------------------
    # NAME
    # --------------------------------------------------------

    for line in lines[:10]:

        if (
            len(line.split()) <= 5
            and not re.search(
                r"@|resume|curriculum|phone|\+91|\d{10}",
                line,
                re.IGNORECASE
            )
        ):

            name = line
            break


    # --------------------------------------------------------
    # EMAIL
    # --------------------------------------------------------

    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )

    email = (
        email_match.group(0)
        if email_match
        else "Not detected"
    )


    # --------------------------------------------------------
    # PHONE
    # --------------------------------------------------------

    phone_match = re.search(
        r"(?:\+91[\s-]?)?[6-9]\d{9}",
        text
    )

    phone = (
        phone_match.group(0)
        if phone_match
        else "Not detected"
    )


    # --------------------------------------------------------
    # LINKEDIN
    # --------------------------------------------------------

    linkedin_match = re.search(
        r"(https?://)?(www\.)?linkedin\.com/[^\s]+",
        text,
        re.IGNORECASE
    )

    linkedin = (
        linkedin_match.group(0)
        if linkedin_match
        else "Not detected"
    )


    # --------------------------------------------------------
    # GITHUB
    # --------------------------------------------------------

    github_match = re.search(
        r"(https?://)?(www\.)?github\.com/[^\s]+",
        text,
        re.IGNORECASE
    )

    github = (
        github_match.group(0)
        if github_match
        else "Not detected"
    )


    # --------------------------------------------------------
    # DEGREE
    # --------------------------------------------------------

    degree = "Not detected"

    degree_keywords = [
        "b.tech",
        "btech",
        "b.e",
        "be",
        "bachelor of technology",
        "bachelor of engineering",
        "m.tech",
        "mtech",
        "mca",
        "bca",
        "mba",
        "computer science",
        "information technology"
    ]

    lower_text = text.lower()

    for keyword in degree_keywords:

        if keyword in lower_text:

            degree = keyword.upper()
            break


    return {
        "name": name,
        "email": email,
        "phone": phone,
        "linkedin": linkedin,
        "github": github,
        "degree": degree
    }


# ============================================================
# SCORE
# ============================================================

def calculate_score(
    resume_skills,
    job_skills
):

    if not job_skills:
        return 0

    resume_set = {
        skill.lower()
        for skill in resume_skills
    }

    matched = [
        skill
        for skill in job_skills
        if skill.lower() in resume_set
    ]

    return round(
        len(matched) /
        len(job_skills) *
        100
    )


# ============================================================
# MATCH SKILLS
# ============================================================

def get_skill_match(
    resume_skills,
    job_skills
):

    resume_set = {
        skill.lower()
        for skill in resume_skills
    }

    matched = []
    missing = []

    for skill in job_skills:

        if skill.lower() in resume_set:
            matched.append(skill)

        else:
            missing.append(skill)

    return matched, missing


# ============================================================
# RECOMMENDED ROLES
# ============================================================

def recommend_roles(skills):

    skill_text = " ".join(
        skills
    ).lower()

    roles = []

    # AI / ML

    if any(
        x in skill_text
        for x in [
            "python",
            "machine learning",
            "tensorflow",
            "pytorch",
            "scikit-learn"
        ]
    ):

        roles.extend([
            "Machine Learning Engineer",
            "AI Engineer",
            "Python Developer"
        ])


    # Frontend

    if any(
        x in skill_text
        for x in [
            "html",
            "css",
            "javascript",
            "react"
        ]
    ):

        roles.extend([
            "Frontend Developer",
            "Web Developer"
        ])


    # Backend

    if any(
        x in skill_text
        for x in [
            "node",
            "express",
            "fastapi",
            "flask",
            "django"
        ]
    ):

        roles.extend([
            "Backend Developer",
            "Full Stack Developer"
        ])


    # Data

    if any(
        x in skill_text
        for x in [
            "sql",
            "pandas",
            "power bi",
            "tableau",
            "excel"
        ]
    ):

        roles.extend([
            "Data Analyst",
            "Business Analyst"
        ])


    if not roles:

        roles = [
            "Software Developer",
            "Graduate Engineer Trainee",
            "Junior Developer"
        ]


    return list(
        dict.fromkeys(roles)
    )[:8]


# ============================================================
# LOCAL ANALYSIS
# ============================================================

def local_analysis(
    resume_text,
    job_description,
    resume_skills,
    job_skills,
    matched_skills,
    missing_skills,
    score
):

    strengths = []
    suggestions = []
    recommendations = []


    # --------------------------------------------------------
    # STRENGTHS
    # --------------------------------------------------------

    if matched_skills:

        strengths.append(
            f"You already match {len(matched_skills)} "
            "important job skills."
        )

    if score >= 70:

        strengths.append(
            "Your profile has a strong match with this role."
        )

    elif score >= 40:

        strengths.append(
            "Your profile has a moderate match with this role."
        )

    else:

        strengths.append(
            "There is good scope to improve your job-specific match."
        )


    # --------------------------------------------------------
    # SUGGESTIONS
    # --------------------------------------------------------

    suggestions.append(
        "Use measurable achievements in your resume."
    )

    suggestions.append(
        "Keep your resume concise and ATS-friendly."
    )

    suggestions.append(
        "Customize your resume for every important job application."
    )

    if missing_skills:

        suggestions.append(
            "Learn important missing skills and demonstrate them through projects."
        )


    # --------------------------------------------------------
    # RECOMMENDATIONS
    # --------------------------------------------------------

    if missing_skills:

        recommendations.append(
            "Focus on learning: "
            + ", ".join(missing_skills[:8])
        )

    recommendations.append(
        "Build practical projects related to the target role."
    )

    recommendations.append(
        "Practice technical and HR interview questions."
    )


    # --------------------------------------------------------
    # ROADMAP
    # --------------------------------------------------------

    roadmap = [
        "Understand the skills required for the target job.",
        "Improve your important missing skills.",
        "Build one practical project.",
        "Update your resume with relevant keywords.",
        "Practice technical and HR interviews.",
        "Apply for suitable entry-level roles."
    ]


    # --------------------------------------------------------
    # PROJECTS
    # --------------------------------------------------------

    projects = [
        "Build a project related to the target job.",
        "Create a GitHub repository with a clear README.",
        "Deploy at least one project online."
    ]


    # --------------------------------------------------------
    # INTERNSHIPS
    # --------------------------------------------------------

    internships = [
        "Software Development Intern",
        "Data Analyst Intern",
        "AI/ML Intern",
        "Full Stack Development Intern"
    ]


    # --------------------------------------------------------
    # CERTIFICATIONS
    # --------------------------------------------------------

    certifications = [
        "Python certification",
        "SQL / Database certification",
        "Cloud fundamentals certification",
        "AI / Machine Learning certification"
    ]


    return {
        "strengths": strengths,
        "resume_suggestions": suggestions,
        "recommendations": recommendations,
        "roadmap": roadmap,
        "projects": projects,
        "internships": internships,
        "certifications": certifications
    }


# ============================================================
# GEMINI RESUME ANALYSIS
# ============================================================

def get_gemini_analysis(
    resume_text,
    job_description,
    score,
    matched_skills,
    missing_skills
):

    if gemini_client is None:

        return {
            "summary":
                "• Gemini AI is not configured.\n"
                "• Local JobFit analysis was used.\n"
                "• Your resume and job skills were still compared successfully.",
            "status":
                "Local analysis"
        }


    prompt = f"""
You are JobFit AI, an expert resume and career assistant.

Analyze the candidate's resume against the target job.

RESUME:
{resume_text[:12000]}

JOB DESCRIPTION:
{job_description[:8000]}

JOB FIT SCORE:
{score}%

MATCHED SKILLS:
{", ".join(matched_skills) if matched_skills else "None"}

MISSING SKILLS:
{", ".join(missing_skills) if missing_skills else "None"}

Give a short professional analysis.

Use bullet points.

Use this format:

• Candidate:
• Strengths:
• Missing:
• Improve:
• Interview:

Each point should be short.

Do not invent qualifications or experience.
"""

    try:

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        text = getattr(
            response,
            "text",
            None
        )

        if text:

            return {
                "summary": text,
                "status": "Gemini AI analysis"
            }


        return {
            "summary":
                "• Gemini returned no text.\n"
                "• Local JobFit analysis was used.",
            "status":
                "Local analysis"
        }


    except Exception as e:

        error_text = str(e)

        print(
            "Gemini error:",
            error_text
        )

        return {
            "summary":
                "• Gemini AI could not be reached.\n"
                "• Local JobFit analysis was completed.",
            "status":
                "Gemini unavailable - Local analysis used"
        }


# ============================================================
# CHAT REQUEST
# ============================================================

class ChatRequest(BaseModel):

    question: str

    resume_text: str = ""

    job_description: str = ""

    job_fit_score: int = 0

    matched_skills: List[str] = Field(
        default_factory=list
    )

    missing_skills: List[str] = Field(
        default_factory=list
    )

    resume_skills: List[str] = Field(
        default_factory=list
    )


# ============================================================
# CHATBOT RESPONSE
# ============================================================

def get_chatbot_response(
    question,
    resume_text,
    job_description,
    score,
    matched_skills,
    missing_skills,
    resume_skills
):

    # --------------------------------------------------------
    # Gemini unavailable
    # --------------------------------------------------------

    if gemini_client is None:

        return {
            "success": True,
            "answer":
                "• Gemini AI is currently unavailable.\n"
                "• Your JobFit analysis is still available.\n"
                "• Please configure your Gemini API key to use the AI assistant.",
            "status":
                "Gemini unavailable"
        }


    resume_context = resume_text[:10000]
    job_context = job_description[:7000]

    matched_text = (
        ", ".join(matched_skills)
        if matched_skills
        else "None"
    )

    missing_text = (
        ", ".join(missing_skills)
        if missing_skills
        else "None"
    )

    resume_skill_text = (
        ", ".join(resume_skills)
        if resume_skills
        else "None"
    )


    prompt = f"""
You are JobFit AI, a concise AI career assistant.

Answer the user's question using the candidate's actual resume
and target job information.

IMPORTANT:

1. Answer ONLY the question asked.
2. Do not repeat the complete resume analysis.
3. Do not unnecessarily repeat the missing skills.
4. Keep the answer short.
5. Use bullet points.
6. Use simple professional language.
7. Prefer 3-6 bullet points.
8. Do not invent experience or qualifications.
9. Give practical advice.
10. If creating a plan, use clear steps or weeks.
11. Personalize the answer using the resume and job description.

USER QUESTION:
{question}

JOB FIT SCORE:
{score}%

RESUME SKILLS:
{resume_skill_text}

MATCHED SKILLS:
{matched_text}

MISSING SKILLS:
{missing_text}

RESUME:
{resume_context}

JOB DESCRIPTION:
{job_context}

Now answer the user's question.
"""


    try:

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt
        )

        answer = getattr(
            response,
            "text",
            None
        )

        if answer:

            return {
                "success": True,
                "answer": answer.strip(),
                "status": "Gemini AI Career Assistant"
            }


        return {
            "success": False,
            "answer":
                "• I couldn't generate an answer right now.",
            "status":
                "No response"
        }


    except Exception as e:

        print(
            "Chatbot error:",
            str(e)
        )

        return {
            "success": False,
            "answer":
                "• The AI assistant could not process your question.\n"
                "• Please try again.",
            "status":
                "Gemini error"
        }


# ============================================================
# HOME
# ============================================================

@app.get("/")
async def home():

    index_file = BASE_DIR / "index.html"

    if index_file.exists():

        return FileResponse(
            index_file
        )

    return {
        "message": "Welcome to JobFit AI",
        "status": "Running successfully"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "gemini_configured":
            gemini_client is not None
    }


# ============================================================
# UPLOAD + ANALYZE RESUME
# ============================================================

@app.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    job_description: str = Form("")
):

    global last_analysis

    try:

        filename = file.filename or ""

        extension = Path(
            filename
        ).suffix.lower()


        allowed_extensions = {
            ".pdf",
            ".docx",
            ".txt"
        }


        if extension not in allowed_extensions:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error":
                        "Please upload PDF, DOCX, or TXT."
                }
            )


        if not job_description.strip():

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error":
                        "Please provide a job description."
                }
            )


        # ----------------------------------------------------
        # EXTRACT RESUME
        # ----------------------------------------------------

        resume_text = await extract_resume_text(
            file
        )


        if not resume_text.strip():

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error":
                        "Could not extract text from the resume."
                }
            )


        # ----------------------------------------------------
        # SAVE RESUME
        # ----------------------------------------------------

        safe_filename = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            filename
        )

        file_path = (
            UPLOAD_DIR /
            safe_filename
        )


        await file.seek(0)

        file_content = await file.read()


        with open(
            file_path,
            "wb"
        ) as output_file:

            output_file.write(
                file_content
            )


        # ----------------------------------------------------
        # SKILLS
        # ----------------------------------------------------

        resume_skills = extract_skills(
            resume_text
        )

        job_skills = extract_skills(
            job_description
        )


        matched_skills, missing_skills = get_skill_match(
            resume_skills,
            job_skills
        )


        # ----------------------------------------------------
        # SCORE
        # ----------------------------------------------------

        score = calculate_score(
            resume_skills,
            job_skills
        )


        # ----------------------------------------------------
        # PROFILE
        # ----------------------------------------------------

        profile = extract_profile(
            resume_text
        )


        # ----------------------------------------------------
        # LOCAL ANALYSIS
        # ----------------------------------------------------

        local = local_analysis(
            resume_text,
            job_description,
            resume_skills,
            job_skills,
            matched_skills,
            missing_skills,
            score
        )


        # ----------------------------------------------------
        # GEMINI
        # ----------------------------------------------------

        gemini = get_gemini_analysis(
            resume_text,
            job_description,
            score,
            matched_skills,
            missing_skills
        )


        # ----------------------------------------------------
        # SCORE EXPLANATION
        # ----------------------------------------------------

        if score >= 80:

            score_explanation = (
                "Excellent match. Your resume covers most important skills."
            )

        elif score >= 60:

            score_explanation = (
                "Good match. A few improvements can make your profile stronger."
            )

        elif score >= 40:

            score_explanation = (
                "Moderate match. Focus on important missing skills."
            )

        else:

            score_explanation = (
                "There is room for improvement. Focus on job-specific skills."
            )


        # ----------------------------------------------------
        # ATS
        # ----------------------------------------------------

        ats_keywords = job_skills[:20]


        # ----------------------------------------------------
        # SKILL PERCENTAGES
        # ----------------------------------------------------

        skill_percentages = {

            skill:
                100
                if skill in matched_skills
                else 0

            for skill in job_skills
        }


        # ----------------------------------------------------
        # SAVE LAST ANALYSIS
        # ----------------------------------------------------

        last_analysis = {

            "filename": filename,

            "job_fit_score": score,

            "profile": profile,

            "skills": resume_skills,

            "job_skills": job_skills,

            "matched_skills": matched_skills,

            "missing_skills": missing_skills,

            "ats_keywords": ats_keywords,

            "strengths": local["strengths"],

            "resume_suggestions":
                local["resume_suggestions"],

            "recommendations":
                local["recommendations"],

            "recommended_roles":
                recommend_roles(
                    resume_skills
                ),

            "roadmap": local["roadmap"],

            "projects": local["projects"],

            "internships": local["internships"],

            "certifications":
                local["certifications"],

            "ai_summary":
                gemini["summary"],

            "resume_text":
                resume_text,

            "job_description":
                job_description
        }


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return {

            "success": True,

            "filename": filename,

            "file_type":
                extension.replace(
                    ".",
                    ""
                ).upper(),

            "job_fit_score": score,

            "score_explanation":
                score_explanation,

            "profile": profile,

            "skills":
                resume_skills,

            "job_skills":
                job_skills,

            "matched_skills":
                matched_skills,

            "missing_skills":
                missing_skills,

            "ats_keywords":
                ats_keywords,

            "skill_percentages":
                skill_percentages,

            "strengths":
                local["strengths"],

            "resume_suggestions":
                local["resume_suggestions"],

            "recommendations":
                local["recommendations"],

            "recommended_roles":
                recommend_roles(
                    resume_skills
                ),

            "roadmap":
                local["roadmap"],

            "projects":
                local["projects"],

            "internships":
                local["internships"],

            "certifications":
                local["certifications"],

            "contact": {

                "email":
                    profile["email"],

                "phone":
                    profile["phone"],

                "linkedin":
                    profile["linkedin"],

                "github":
                    profile["github"]
            },

            "ai_summary":
                gemini["summary"],

            "ai_status":
                gemini["status"],

            "resume_text":
                resume_text,

            "resume_text_length":
                len(resume_text)
        }


    except Exception as e:

        print(
            "UPLOAD ERROR:"
        )

        traceback.print_exc()


        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error":
                    str(e)
            }
        )


# ============================================================
# CHATBOT API
# ============================================================

@app.post("/chat")
async def chatbot(
    request: ChatRequest
):

    try:

        question = request.question.strip()

        if not question:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error":
                        "Please enter a question."
                }
            )


        question = question[:2000]


        result = get_chatbot_response(

            question=question,

            resume_text=
                request.resume_text,

            job_description=
                request.job_description,

            score=
                request.job_fit_score,

            matched_skills=
                request.matched_skills,

            missing_skills=
                request.missing_skills,

            resume_skills=
                request.resume_skills
        )


        return result


    except Exception as e:

        print(
            "CHATBOT ERROR:",
            e
        )

        traceback.print_exc()


        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error":
                    "Something went wrong with the AI assistant."
            }
        )


# ============================================================
# DOWNLOAD PDF REPORT
# ============================================================

@app.get("/download-report")
async def download_report():

    try:

        from reportlab.lib.pagesizes import A4
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.enums import TA_CENTER


        if not last_analysis["filename"]:

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error":
                        "Please analyze a resume before downloading the report."
                }
            )


        buffer = io.BytesIO()


        document = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=40,
            leftMargin=40,
            topMargin=40,
            bottomMargin=40
        )


        styles = getSampleStyleSheet()


        title_style = styles["Title"]

        title_style.alignment = TA_CENTER


        heading_style = styles["Heading2"]

        body_style = styles["BodyText"]


        story = []


        # ----------------------------------------------------
        # TITLE
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "JobFit AI",
                title_style
            )
        )

        story.append(
            Paragraph(
                "Resume & Career Analysis Report",
                heading_style
            )
        )

        story.append(
            Spacer(1, 15)
        )


        # ----------------------------------------------------
        # SCORE
        # ----------------------------------------------------

        story.append(
            Paragraph(
                f"<b>Job Fit Score: "
                f"{last_analysis['job_fit_score']}%</b>",
                body_style
            )
        )

        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # PROFILE
        # ----------------------------------------------------

        profile = last_analysis["profile"]


        story.append(
            Paragraph(
                "<b>Candidate Profile</b>",
                heading_style
            )
        )


        profile_data = [

            ["Name", profile.get("name", "Not detected")],

            ["Email", profile.get("email", "Not detected")],

            ["Phone", profile.get("phone", "Not detected")],

            ["Degree", profile.get("degree", "Not detected")],

        ]


        table = Table(
            profile_data,
            colWidths=[100, 350]
        )


        table.setStyle(
            TableStyle([
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey
                ),
                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    colors.lightgrey
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP"
                )
            ])
        )


        story.append(table)

        story.append(
            Spacer(1, 15)
        )


        # ----------------------------------------------------
        # MATCHED SKILLS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>Matched Skills</b>",
                heading_style
            )
        )


        matched = last_analysis["matched_skills"]

        story.append(
            Paragraph(
                ", ".join(matched)
                if matched
                else "None",
                body_style
            )
        )


        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # MISSING SKILLS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>Missing Skills</b>",
                heading_style
            )
        )


        missing = last_analysis["missing_skills"]


        story.append(
            Paragraph(
                ", ".join(missing)
                if missing
                else "None",
                body_style
            )
        )


        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # RECOMMENDATIONS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>Recommendations</b>",
                heading_style
            )
        )


        for item in last_analysis["recommendations"]:

            story.append(
                Paragraph(
                    f"• {item}",
                    body_style
                )
            )


        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # ROADMAP
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>Career Roadmap</b>",
                heading_style
            )
        )


        for index, item in enumerate(
            last_analysis["roadmap"],
            start=1
        ):

            story.append(
                Paragraph(
                    f"{index}. {item}",
                    body_style
                )
            )


        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # PROJECTS
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>Recommended Projects</b>",
                heading_style
            )
        )


        for item in last_analysis["projects"]:

            story.append(
                Paragraph(
                    f"• {item}",
                    body_style
                )
            )


        story.append(
            Spacer(1, 12)
        )


        # ----------------------------------------------------
        # AI SUMMARY
        # ----------------------------------------------------

        story.append(
            Paragraph(
                "<b>AI Summary</b>",
                heading_style
            )
        )


        ai_text = last_analysis["ai_summary"]

        for line in ai_text.splitlines():

            line = line.strip()

            if line:

                line = re.sub(
                    r"^[•\-*]\s*",
                    "",
                    line
                )

                story.append(
                    Paragraph(
                        f"• {line}",
                        body_style
                    )
                )


        # ----------------------------------------------------
        # BUILD PDF
        # ----------------------------------------------------

        document.build(
            story
        )


        buffer.seek(0)


        return StreamingResponse(

            buffer,

            media_type="application/pdf",

            headers={
                "Content-Disposition":
                    'attachment; filename="JobFit_AI_Report.pdf"'
            }
        )


    except Exception as e:

        print(
            "REPORT ERROR:",
            e
        )

        traceback.print_exc()


        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error":
                    "Could not generate the report."
            }
        )


# ============================================================
# TEST GEMINI
# ============================================================

@app.get("/test-gemini")
async def test_gemini():

    if gemini_client is None:

        return JSONResponse(
            status_code=503,
            content={
                "success": False,
                "error":
                    "Gemini client is not configured."
            }
        )


    try:

        response = gemini_client.models.generate_content(

            model="gemini-2.5-flash",

            contents=
                "Reply with exactly: "
                "Hello from JobFit AI!"
        )


        return {
            "success": True,
            "gemini_response":
                response.text
        }


    except Exception as e:

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error":
                    str(e)
            }
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )