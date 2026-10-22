import json
from typing import List
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="AutoGrader.AI API", version="1.0")

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="llama"
)

# Model for a single student item in a batch request
class StudentSubmissionItem(BaseModel):
    student_id: str
    student_submission: str

# Request body for batch grading
class BatchGradeRequest(BaseModel):
    prompt_text: str
    rubric_text: str
    submissions: List[StudentSubmissionItem]

# Request body for single grading
class GradeRequest(BaseModel):
    prompt_text: str
    rubric_text: str
    student_submission: str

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
    """
    API endpoint to grade multiple student submissions in a single HTTP request.
    """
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
                "grade": grade_data
            })
        return {"batch_results": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
