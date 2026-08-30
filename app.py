# ============================================================
# JOBFIT AI - COMPLETE FASTAPI BACKEND
# ============================================================

import os
import re
import json
import traceback
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

# Gemini
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


# ============================================================
# LOAD ENVIRONMENT
# ============================================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="JobFit AI",
    description="AI-powered Resume Analyzer",
    version="1.0.0"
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
    print("The application will use local resume analysis.")


# ============================================================
# SKILLS DATABASE
# ============================================================

SKILLS = [
    "python",
    "java",
    "c",
    "c++",
    "javascript",
    "typescript",
    "html",
    "css",
    "react",
    "react.js",
    "node.js",
    "node",
    "express",
    "fastapi",
    "flask",
    "django",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "mongodb atlas",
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
    "leadership",
]


# ============================================================
# HELPER - NORMALIZE TEXT
# ============================================================

def normalize_text(text: str) -> str:

    text = text.lower()

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# EXTRACT SKILLS
# ============================================================

def extract_skills(text: str):

    normalized = normalize_text(text)

    found = []

    for skill in SKILLS:

        pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill.lower()) + r"(?![a-zA-Z0-9])"

        if re.search(pattern, normalized):

            display_name = skill

            if display_name not in found:

                found.append(display_name)

    return found


# ============================================================
# EXTRACT RESUME TEXT
# ============================================================

async def extract_resume_text(
    file: UploadFile
):

    filename = file.filename or ""

    extension = Path(filename).suffix.lower()

    content = await file.read()

    # --------------------------------------------------------
    # PDF
    # --------------------------------------------------------

    if extension == ".pdf":

        try:

            import io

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

            import io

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

        try:

            return content.decode(
                "utf-8",
                errors="ignore"
            )

        except Exception as e:

            raise Exception(
                f"Could not read TXT file: {e}"
            )


    else:

        raise Exception(
            "Unsupported file format. Please upload PDF, DOCX, or TXT."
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

    if lines:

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


    # Email

    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )

    email = (
        email_match.group(0)
        if email_match
        else "Not detected"
    )


    # Phone

    phone_match = re.search(
        r"(?:\+91[\s-]?)?[6-9]\d{9}",
        text
    )

    phone = (
        phone_match.group(0)
        if phone_match
        else "Not detected"
    )


    # LinkedIn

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


    # GitHub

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


    # Degree

    degree = "Not detected"

    degree_keywords = [
        "b.tech",
        "btech",
        "b.e",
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

    matched = []

    for skill in job_skills:

        if skill.lower() in resume_set:

            matched.append(skill)

    score = round(
        len(matched) /
        len(job_skills) *
        100
    )

    return score


# ============================================================
# MATCHED / MISSING SKILLS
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
# ATS KEYWORDS
# ============================================================

def get_ats_keywords(
    job_description
):

    skills = extract_skills(
        job_description
    )

    return skills[:20]


# ============================================================
# RECOMMENDED ROLES
# ============================================================

def recommend_roles(
    skills
):

    skill_text = " ".join(
        skills
    ).lower()

    roles = []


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


    # Remove duplicates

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

    roadmap = []

    projects = []

    internships = []

    certifications = []


    # --------------------------------------------------------
    # Strengths
    # --------------------------------------------------------

    if matched_skills:

        strengths.append(
            f"You already have {len(matched_skills)} skills required for this job."
        )

        strengths.append(
            "Your resume contains relevant technical skills."
        )

    if score >= 70:

        strengths.append(
            "Your profile has a strong match with the job description."
        )

    elif score >= 40:

        strengths.append(
            "Your profile has a moderate match with the job description."
        )

    else:

        strengths.append(
            "You have opportunities to improve your job-specific skill match."
        )


    # --------------------------------------------------------
    # Suggestions
    # --------------------------------------------------------

    if missing_skills:

        suggestions.append(
            "Add relevant missing skills only if you genuinely have experience with them."
        )

        suggestions.append(
            "Add projects demonstrating the important skills mentioned in the job description."
        )

    suggestions.append(
        "Use measurable achievements in your resume wherever possible."
    )

    suggestions.append(
        "Keep your resume concise and ATS-friendly."
    )


    # --------------------------------------------------------
    # Recommendations
    # --------------------------------------------------------

    if missing_skills:

        recommendations.append(
            "Focus on learning: " +
            ", ".join(missing_skills[:8])
        )

    recommendations.append(
        "Customize your resume keywords for each job application."
    )

    recommendations.append(
        "Practice interview questions related to the required skills."
    )


    # --------------------------------------------------------
    # Roadmap
    # --------------------------------------------------------

    roadmap = [
        "Review the skills required by the target job.",
        "Improve the missing technical skills.",
        "Build one practical project using the important skills.",
        "Update your resume with relevant keywords.",
        "Practice technical and HR interview questions.",
        "Apply for suitable internships and entry-level roles."
    ]


    # --------------------------------------------------------
    # Projects
    # --------------------------------------------------------

    projects = [
        "Build a project related to the target job.",
        "Create a GitHub repository with a clear README.",
        "Deploy at least one project online."
    ]


    # --------------------------------------------------------
    # Internships
    # --------------------------------------------------------

    internships = [
        "Software Development Intern",
        "Data Analyst Intern",
        "AI/ML Intern",
        "Full Stack Development Intern"
    ]


    # --------------------------------------------------------
    # Certifications
    # --------------------------------------------------------

    certifications = [
        "Python certification",
        "Cloud fundamentals certification",
        "Machine Learning / AI certification",
        "SQL / Database certification"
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
# GEMINI ANALYSIS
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
            "summary": "Gemini AI is not available. Local JobFit analysis was used.",
            "status": "Local analysis"
        }


    prompt = f"""
You are JobFit AI, an expert resume and career assistant.

Analyze the following resume against the job description.

RESUME:
{resume_text[:12000]}

JOB DESCRIPTION:
{job_description[:8000]}

CURRENT JOB FIT SCORE:
{score}%

MATCHED SKILLS:
{", ".join(matched_skills)}

MISSING SKILLS:
{", ".join(missing_skills)}

Provide a concise professional analysis.

Include:
1. Candidate summary
2. Main strengths
3. Important missing skills
4. Resume improvement suggestions
5. Interview preparation advice

Do not invent qualifications that are not present in the resume.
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
            "summary": "Gemini returned no text. Local analysis was used.",
            "status": "Local analysis"
        }


    except Exception as e:

        error_text = str(e)

        # ----------------------------------------------------
        # IMPORTANT:
        # If Gemini quota is exceeded, don't break the app.
        # ----------------------------------------------------

        if (
            "429" in error_text
            or "RESOURCE_EXHAUSTED" in error_text
            or "quota" in error_text.lower()
        ):

            return {
                "summary": (
                    "Gemini AI quota is temporarily unavailable. "
                    "JobFit AI completed the analysis using its "
                    "local resume matching system."
                ),
                "status": "Gemini quota exceeded - Local analysis used"
            }


        print(
            "Gemini error:",
            error_text
        )

        return {
            "summary": (
                "Gemini AI could not be reached. "
                "Local JobFit analysis was completed."
            ),
            "status": "Gemini unavailable - Local analysis used"
        }


# ============================================================
# HOME PAGE
# ============================================================

@app.get("/")
async def home():

    index_file = BASE_DIR / "index.html"

    if index_file.exists():

        return FileResponse(
            index_file
        )

    return {
        "message": "Welcome to JobFit AI!",
        "status": "Running successfully"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "gemini_configured": gemini_client is not None
    }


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
                "error": "Gemini client is not configured."
            }
        )


    try:

        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash",
            contents="Reply with exactly: Hello from JobFit AI!"
        )

        return {
            "success": True,
            "gemini_response": response.text
        }


    except Exception as e:

        error_text = str(e)

        if (
            "429" in error_text
            or "RESOURCE_EXHAUSTED" in error_text
        ):

            return JSONResponse(
                status_code=429,
                content={
                    "success": False,
                    "error": (
                        "Gemini quota has been exceeded. "
                        "The main JobFit AI application can still "
                        "use local resume analysis."
                    )
                }
            )

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": error_text
            }
        )


# ============================================================
# UPLOAD RESUME
# ============================================================

@app.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    job_description: str = Form("")
):

    try:

        # ----------------------------------------------------
        # Validate file
        # ----------------------------------------------------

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
                    "error": (
                        "Unsupported file format. "
                        "Please upload PDF, DOCX, or TXT."
                    )
                }
            )


        # ----------------------------------------------------
        # Validate job description
        # ----------------------------------------------------

        if not job_description.strip():

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide a job description."
                }
            )


        # ----------------------------------------------------
        # Extract resume
        # ----------------------------------------------------

        resume_text = await extract_resume_text(
            file
        )


        if not resume_text.strip():

            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": (
                        "Could not extract text from the resume."
                    )
                }
            )


        # ----------------------------------------------------
        # Save uploaded file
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


        # Read again because extract_resume_text already read it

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
        # Extract skills
        # ----------------------------------------------------

        resume_skills = extract_skills(
            resume_text
        )

        job_skills = extract_skills(
            job_description
        )


        # ----------------------------------------------------
        # Match skills
        # ----------------------------------------------------

        matched_skills, missing_skills = get_skill_match(
            resume_skills,
            job_skills
        )


        # ----------------------------------------------------
        # Calculate score
        # ----------------------------------------------------

        score = calculate_score(
            resume_skills,
            job_skills
        )


        # ----------------------------------------------------
        # Profile
        # ----------------------------------------------------

        profile = extract_profile(
            resume_text
        )


        # ----------------------------------------------------
        # Local analysis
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
        # Gemini
        # ----------------------------------------------------

        gemini = get_gemini_analysis(
            resume_text,
            job_description,
            score,
            matched_skills,
            missing_skills
        )


        # ----------------------------------------------------
        # Score explanation
        # ----------------------------------------------------

        if score >= 80:

            score_explanation = (
                "Excellent match. Your resume contains most "
                "of the important skills required for this role."
            )

        elif score >= 60:

            score_explanation = (
                "Good match. Your resume covers many required "
                "skills, but some areas can be improved."
            )

        elif score >= 40:

            score_explanation = (
                "Moderate match. Consider improving the missing "
                "skills and adding relevant projects."
            )

        else:

            score_explanation = (
                "Low match currently. Focus on the missing "
                "skills and tailor your resume to this role."
            )


        # ----------------------------------------------------
        # Analysis flow
        # ----------------------------------------------------

        analysis_flow = [
            "Resume uploaded successfully",
            "Resume text extracted",
            "Resume skills detected",
            "Job description analyzed",
            "Required skills detected",
            "Matched skills calculated",
            "Missing skills identified",
            "Job Fit Score calculated",
            "ATS keywords generated",
            "Career recommendations generated",
            "Gemini analysis attempted"
        ]


        # ----------------------------------------------------
        # Final response
        # ----------------------------------------------------

        return {
            "success": True,

            "filename": filename,

            "file_type": extension.replace(
                ".",
                ""
            ).upper(),

            "job_fit_score": score,

            "score_explanation": score_explanation,

            "profile": profile,

            "skills": resume_skills,

            "job_skills": job_skills,

            "matched_skills": matched_skills,

            "missing_skills": missing_skills,

            "ats_keywords": get_ats_keywords(
                job_description
            ),

            "skill_percentages": {
                skill: (
                    100
                    if skill in matched_skills
                    else 0
                )
                for skill in job_skills
            },

            "strengths": local["strengths"],

            "resume_suggestions": local[
                "resume_suggestions"
            ],

            "recommendations": local[
                "recommendations"
            ],

            "recommended_roles": recommend_roles(
                resume_skills
            ),

            "roadmap": local[
                "roadmap"
            ],

            "projects": local[
                "projects"
            ],

            "internships": local[
                "internships"
            ],

            "certifications": local[
                "certifications"
            ],

            "contact": {
                "email": profile["email"],
                "phone": profile["phone"],
                "linkedin": profile["linkedin"],
                "github": profile["github"]
            },

            "ai_summary": gemini[
                "summary"
            ],

            "ai_status": gemini[
                "status"
            ],

            "analysis_flow": analysis_flow,

            "resume_text_length": len(
                resume_text
            )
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
                "error": str(e)
            }
        )


# ============================================================
# RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )