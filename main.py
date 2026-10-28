import os
import json
from typing import List
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI
from datetime import datetime

app = FastAPI(title="AutoGrader.AI API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="llama"
)

class StudentSubmissionItem(BaseModel):
    student_id: str
    student_submission: str

class BatchGradeRequest(BaseModel):
    prompt_text: str
    rubric_text: str
    submissions: List[StudentSubmissionItem]

class GradeRequest(BaseModel):
    prompt_text: str
    rubric_text: str
    student_submission: str

# Test assignment data directory
TEST_DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "test_data"
)


@app.get("/test-assignments")
def list_test_assignments():
    """Return all test assignments for the website."""
    if not os.path.isdir(TEST_DATA_DIR):
        raise HTTPException(
            status_code=500,
            detail="The test_data directory was not found."
        )

    assignments = []

    for filename in sorted(os.listdir(TEST_DATA_DIR)):
        if not filename.endswith(".json"):
            continue

        file_path = os.path.join(TEST_DATA_DIR, filename)

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                assignment = json.load(f)

            assignments.append(assignment)

        except (json.JSONDecodeError, OSError) as e:
            raise HTTPException(
                status_code=500,
                detail=f"Could not read {filename}: {str(e)}"
            )

    return assignments


def run_llama_grading(prompt_text: str, rubric_text: str, student_submission: str):
    system_instruction = (
        "You are an assistant grader for college courses. "
        "Evaluate the student's submission against the provided assignment prompt and rubric. "
        "You MUST respond ONLY in valid JSON format with the following keys:\n"
        "1. 'correctness_score' (number out of 5)\n"
        "2. 'completeness_score' (number out of 5)\n"
        "3. 'clarity_score' (number out of 5)\n"
        "4. 'total_score' (sum of the above, out of 15)\n"
        "5. 'feedback' (string containing detailed breakdown and suggestions)"
    )

    user_content = f"""
    --- ASSIGNMENT PROMPT ---
    {prompt_text}

    --- RUBRIC ---
    {rubric_text}

    --- STUDENT SUBMISSION ---
    {student_submission}
    """

    response = client.chat.completions.create(
        model="llama3",
        messages=[
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ],
        temperature=0.2
    )

    raw_result = response.choices[0].message.content
    
    if "```json" in raw_result:
        raw_result = raw_result.split("```json")[1].split("```")[0].strip()
    elif "```" in raw_result:
        raw_result = raw_result.split("```")[1].split("```")[0].strip()

    return json.loads(raw_result)

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    """Serve the local frontend dashboard directly from the root URL."""
    if os.path.exists("index.html"):
        with open("index.html", "r") as f:
            return f.read()
    return "<h1>index.html not found! Make sure it's in the project folder.</h1>"

@app.post("/grade")
def grade_endpoint(request: GradeRequest):
    try:
        return run_llama_grading(
            request.prompt_text, 
            request.rubric_text, 
            request.student_submission
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/grade-batch")
def grade_batch_endpoint(request: BatchGradeRequest):
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    
    results = []
    try:
        for item in request.submissions:
            grade_data = run_llama_grading(
                request.prompt_text, 
                request.rubric_text, 
                item.student_submission
            )
            results.append({
                "student_id": item.student_id,
                "grade_breakdown": grade_data
            })

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = os.path.join(reports_dir, f"api_batch_report_{timestamp}.json")
        
        with open(report_filename, "w") as report_file:
            json.dump(results, report_file, indent=2)

        return {
            "message": "Batch grading complete and report successfully saved on server!",
            "report_path": report_filename,
            "batch_results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/reports")
def list_reports():
    """List all saved batch evaluation report files."""
    reports_dir = "reports"
    if not os.path.exists(reports_dir):
        return []
    # Get all json files, sorted newest first
    files = [f for f in os.listdir(reports_dir) if f.endswith(".json")]
    files.sort(reverse=True)
    return files

@app.get("/reports/{filename}")
def get_report(filename: str):
    """Fetch the contents of a specific saved report."""
    reports_dir = "reports"
    file_path = os.path.join(reports_dir, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Report not found")
    
    with open(file_path, "r") as f:
        return json.load(f)
