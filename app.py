import os
import re
import io
import traceback
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document
from google import genai


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

app = FastAPI(
    title="Smart Resume Analyzer",
    description="AI-powered Smart Resume Analyzer with Gemini chatbot",
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

gemini_client = None

if GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
        print("Gemini connected successfully.")
    except Exception as e:
        print("Gemini connection failed:", e)
else:
    print("GEMINI_API_KEY not found.")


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
    "leadership"
]


def normalize_text(text):
    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_skills(text):
    normalized = normalize_text(text)
    found = []

    for skill in SKILLS:
        pattern = (
            r"(?<![a-zA-Z0-9])"
            + re.escape(skill.lower())
            + r"(?![a-zA-Z0-9])"
        )

        if re.search(pattern, normalized):
            if skill not in found:
                found.append(skill)

    return found


async def extract_resume_text(file):
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    content = await file.read()

    if extension == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        pages = []

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                pages.append(page_text)

        return "\n".join(pages)

    if extension == ".docx":
        document = Document(io.BytesIO(content))
        paragraphs = []

        for paragraph in document.paragraphs:
            if paragraph.text.strip():
                paragraphs.append(paragraph.text)

        return "\n".join(paragraphs)

    if extension == ".txt":
        return content.decode("utf-8", errors="ignore")

    raise Exception(
        "Unsupported file format. Please upload PDF, DOCX, or TXT."
    )


def extract_profile(text):
    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    name = "Not detected"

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

    email_match = re.search(
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        text
    )

    phone_match = re.search(
        r"(?:\+91[\s-]?)?[6-9]\d{9}",
        text
    )

    linkedin_match = re.search(
        r"(https?://)?(www\.)?linkedin\.com/[^\s]+",
        text,
        re.IGNORECASE
    )

    github_match = re.search(
        r"(https?://)?(www\.)?github\.com/[^\s]+",
        text,
        re.IGNORECASE
    )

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
        "email": email_match.group(0) if email_match else "Not detected",
        "phone": phone_match.group(0) if phone_match else "Not detected",
        "linkedin": linkedin_match.group(0) if linkedin_match else "Not detected",
        "github": github_match.group(0) if github_match else "Not detected",
        "degree": degree
    }


def get_skill_match(resume_skills, job_skills):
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


def calculate_score(resume_skills, job_skills):
    if not job_skills:
        return min(100, len(resume_skills) * 5)

    matched, _ = get_skill_match(
        resume_skills,
        job_skills
    )

    return round(
        len(matched) / len(job_skills) * 100
    )


def recommend_roles(skills):
    text = " ".join(skills).lower()
    roles = []

    if any(
        x in text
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
        x in text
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
        x in text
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
        x in text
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

    return list(dict.fromkeys(roles))[:8]


def get_score_explanation(score):
    if score >= 80:
        return "Excellent match. Your resume strongly matches the job requirements."

    if score >= 60:
        return "Good match. Your resume matches many important requirements."

    if score >= 40:
        return "Moderate match. Improve the missing skills and projects."

    return "Low match currently. Focus on the important missing skills."


def local_analysis(
    resume_skills,
    job_skills,
    matched_skills,
    missing_skills,
    score
):
    strengths = []
    suggestions = []
    recommendations = []

    if matched_skills:
        strengths.append(
            f"You already have {len(matched_skills)} required skills."
        )

    if score >= 70:
        strengths.append(
            "Your profile has a strong job match."
        )
    elif score >= 40:
        strengths.append(
            "Your profile has a moderate job match."
        )
    else:
        strengths.append(
            "Your profile has several improvement opportunities."
        )

    if missing_skills:
        suggestions.append(
            "Focus on the important missing skills."
        )

        suggestions.append(
            "Build projects that demonstrate relevant skills."
        )

    suggestions.append(
        "Use measurable achievements in your resume."
    )

    suggestions.append(
        "Keep your resume concise and ATS-friendly."
    )

    if missing_skills:
        recommendations.append(
            "Focus on: " + ", ".join(missing_skills[:8])
        )

    recommendations.append(
        "Customize your resume for each job."
    )

    recommendations.append(
        "Practice technical, project and HR interview questions."
    )

    return {
        "strengths": strengths,
        "suggestions": suggestions,
        "recommendations": recommendations
    }


def get_gemini_analysis(
    resume_text,
    job_description,
    score,
    matched_skills,
    missing_skills
):
    if gemini_client is None:
        return {
            "summary": "Local analysis completed. Gemini is not connected.",
            "status": "Local analysis"
        }

    prompt = (
        "You are Smart Resume Analyzer, an expert career assistant.\n\n"
        "Analyze this resume against the job description.\n\n"
        "RESUME:\n"
        + resume_text[:10000]
        + "\n\nJOB DESCRIPTION:\n"
        + job_description[:6000]
        + "\n\nJOB FIT SCORE: "
        + str(score)
        + "%\n\nMATCHED SKILLS:\n"
        + ", ".join(matched_skills)
        + "\n\nMISSING SKILLS:\n"
        + ", ".join(missing_skills)
        + "\n\n"
        "Give a SHORT professional analysis.\n"
        "Use these headings:\n"
        "Candidate Summary\n"
        "Top Strengths\n"
        "Important Improvements\n"
        "Interview Tip\n"
        "Keep the answer concise.\n"
        "Do not invent qualifications."
    )

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        text = getattr(response, "text", None)

        if text:
            return {
                "summary": text,
                "status": "Gemini AI analysis"
            }

        return {
            "summary": "Gemini returned no response.",
            "status": "Local analysis"
        }

    except Exception as e:
        print("Gemini analysis error:", e)

        return {
            "summary": (
                "Gemini is temporarily unavailable. "
                "Your local resume analysis is still available."
            ),
            "status": "Gemini unavailable"
        }


def create_report_html(data):
    skills_html = ""

    for skill in data.get("skills", []):
        skills_html += "<li>" + skill + "</li>"

    matched_html = ""

    for skill in data.get("matched_skills", []):
        matched_html += "<li>" + skill + "</li>"

    missing_html = ""

    for skill in data.get("missing_skills", []):
        missing_html += "<li>" + skill + "</li>"

    roles_html = ""

    for role in data.get("recommended_roles", []):
        roles_html += "<li>" + role + "</li>"

    report = (
        "<!DOCTYPE html>"
        "<html><head>"
        "<meta charset='UTF-8'>"
        "<title>Smart Resume Analyzer Report</title>"
        "<style>"
        "body{font-family:Arial;padding:35px;color:#172033;}"
        "h1{color:#4f46e5;}"
        ".box{padding:18px;margin:15px 0;border-radius:12px;background:#f5f7ff;}"
        ".score{font-size:40px;font-weight:bold;color:#4f46e5;}"
        "li{margin:7px 0;}"
        "</style></head><body>"
        "<h1>🧠 Smart Resume Analyzer</h1>"
        "<div class='box'>"
        "<h2>📊 Job Fit Score</h2>"
        "<div class='score'>"
        + str(data.get("job_fit_score", 0))
        + "%</div>"
        "<p>"
        + data.get("score_explanation", "")
        + "</p></div>"
        "<div class='box'><h2>👤 Profile</h2>"
        "<p><b>Name:</b> "
        + data.get("profile", {}).get("name", "")
        + "</p>"
        "<p><b>Email:</b> "
        + data.get("profile", {}).get("email", "")
        + "</p>"
        "<p><b>Degree:</b> "
        + data.get("profile", {}).get("degree", "")
        + "</p></div>"
        "<div class='box'><h2>🛠️ Skills</h2><ul>"
        + skills_html
        + "</ul></div>"
        "<div class='box'><h2>✅ Matched Skills</h2><ul>"
        + matched_html
        + "</ul></div>"
        "<div class='box'><h2>⚠️ Missing Skills</h2><ul>"
        + missing_html
        + "</ul></div>"
        "<div class='box'><h2>💼 Recommended Roles</h2><ul>"
        + roles_html
        + "</ul></div>"
        "<div class='box'><h2>🤖 Gemini AI Analysis</h2>"
        "<p>"
        + data.get("ai_summary", "")
        + "</p></div>"
        "</body></html>"
    )

    return report


@app.get("/")
async def home():
    index_file = BASE_DIR / "index.html"

    if index_file.exists():
        return FileResponse(index_file)

    return {
        "message": "Smart Resume Analyzer is running."
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "gemini_connected": gemini_client is not None
    }


@app.post("/upload-resume")
async def upload_resume(
    file: UploadFile = File(...),
    job_description: str = Form("")
):
    try:
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()

        if extension not in [".pdf", ".docx", ".txt"]:
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please upload PDF, DOCX, or TXT."
                }
            )

        if not job_description.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Please provide a job description."
                }
            )

        resume_text = await extract_resume_text(file)

        if not resume_text.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "success": False,
                    "error": "Could not extract text from the resume."
                }
            )

        safe_filename = re.sub(
            r"[^a-zA-Z0-9._-]",
            "_",
            filename
        )

        await file.seek(0)

        file_content = await file.read()

        with open(
            UPLOAD_DIR / safe_filename,
            "wb"
        ) as output:
            output.write(file_content)

        resume_skills = extract_skills(resume_text)
        job_skills = extract_skills(job_description)

        matched_skills, missing_skills = get_skill_match(
            resume_skills,
            job_skills
        )

        score = calculate_score(
            resume_skills,
            job_skills
        )

        profile = extract_profile(resume_text)

        local = local_analysis(
            resume_skills,
            job_skills,
            matched_skills,
            missing_skills,
            score
        )

        gemini = get_gemini_analysis(
            resume_text,
            job_description,
            score,
            matched_skills,
            missing_skills
        )

        skill_percentages = {}

        for skill in job_skills:
            if skill in matched_skills:
                skill_percentages[skill] = 100
            else:
                skill_percentages[skill] = 0

        result = {
            "success": True,
            "filename": filename,
            "file_type": extension.replace(".", "").upper(),
            "job_fit_score": score,
            "score_explanation": get_score_explanation(score),
            "profile": profile,
            "skills": resume_skills,
            "job_skills": job_skills,
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "skill_percentages": skill_percentages,
            "ats_keywords": job_skills[:20],
            "strengths": local["strengths"],
            "resume_suggestions": local["suggestions"],
            "recommendations": local["recommendations"],
            "recommended_roles": recommend_roles(resume_skills),
            "roadmap": [
                "Review the job requirements.",
                "Improve important missing technical skills.",
                "Build a practical project.",
                "Update your resume with relevant keywords.",
                "Practice technical interview questions.",
                "Practice project-based questions.",
                "Practice HR interview questions.",
                "Apply for suitable roles."
            ],
            "projects": [
                "Build a project related to the target role.",
                "Upload your project to GitHub.",
                "Create a professional README.",
                "Deploy at least one project online."
            ],
            "internships": [
                "Software Development Intern",
                "Data Analyst Intern",
                "AI/ML Intern",
                "Full Stack Development Intern"
            ],
            "certifications": [
                "Python certification",
                "SQL certification",
                "Cloud fundamentals certification",
                "Machine Learning / AI certification"
            ],
            "contact": {
                "email": profile["email"],
                "phone": profile["phone"],
                "linkedin": profile["linkedin"],
                "github": profile["github"]
            },
            "ai_summary": gemini["summary"],
            "ai_status": gemini["status"],
            "analysis_flow": [
                "Resume uploaded",
                "Resume text extracted",
                "Resume skills detected",
                "Job description analyzed",
                "Required skills detected",
                "Skills matched",
                "Missing skills identified",
                "Job Fit Score calculated",
                "ATS keywords generated",
                "Career recommendations generated",
                "Interview preparation generated"
            ],
            "resume_text": resume_text[:12000],
            "resume_text_length": len(resume_text)
        }

        return result

    except Exception as e:
        print("UPLOAD ERROR:")
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


@app.post("/chat")
async def chat(
    message: str = Form(...),
    resume_context: str = Form("")
):
    if not message.strip():
        return {
            "success": False,
            "answer": "Please type a question."
        }

    if gemini_client is None:
        return {
            "success": True,
            "answer": (
                "Gemini is not connected. "
                "Please check your GEMINI_API_KEY in the .env file."
            )
        }

    prompt = (
        "You are the Smart Resume Analyzer AI Career Chatbot.\n\n"
        "Answer the user's question directly and clearly.\n\n"
        "You can answer questions about:\n"
        "Resume improvement, ATS, jobs, careers, internships, "
        "placements, aptitude, coding, C, C++, Python, Java, SQL, "
        "HTML, CSS, JavaScript, React, Node.js, AI, Machine Learning, "
        "Deep Learning, Data Science, projects, technical interviews, "
        "project interviews, HR interviews, behavioral questions, "
        "communication and career guidance.\n\n"
        "Explain difficult concepts simply.\n"
        "For coding questions give examples when useful.\n"
        "For interview questions give a strong sample answer.\n"
        "For project questions explain how to answer in an interview.\n"
        "If resume context is available, use it.\n"
        "Do not invent qualifications.\n\n"
        "RESUME CONTEXT:\n"
        + resume_context[:9000]
        + "\n\nUSER QUESTION:\n"
        + message
    )

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt
        )

        answer = getattr(response, "text", None)

        if answer:
            return {
                "success": True,
                "answer": answer
            }

        return {
            "success": False,
            "answer": "Gemini did not return an answer."
        }

    except Exception as e:
        print("CHAT ERROR:", e)

        return {
            "success": False,
            "answer": (
                "Gemini is temporarily unavailable. "
                "Please try again after a short while."
            )
        }


@app.post("/download-report")
async def download_report(data: dict):
    try:
        report_html = create_report_html(data)

        report_file = BASE_DIR / "Smart_Resume_Analyzer_Report.html"

        with open(
            report_file,
            "w",
            encoding="utf-8"
        ) as file:
            file.write(report_html)

        return FileResponse(
            report_file,
            filename="Smart_Resume_Analyzer_Report.html",
            media_type="text/html"
        )

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "error": str(e)
            }
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True
    )