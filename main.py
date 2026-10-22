import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI(title="AutoGrader.AI API", version="1.0")

# Initialize the OpenAI client pointing to your local Ollama server
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="llama"
)

# Define the expected request body structure using Pydantic
class GradeRequest(BaseModel):
    prompt_text: str
    rubric_text: str
    student_submission: str

@app.post("/grade")
def grade_endpoint(request: GradeRequest):
    """
    API endpoint to grade a student submission using local Llama 3.
    """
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
    {request.prompt_text}

    --- RUBRIC ---
    {request.rubric_text}

    --- STUDENT SUBMISSION ---
    {request.student_submission}
    """

    try:
        response = client.chat.completions.create(
            model="llama3",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            temperature=0.2
        )

        raw_result = response.choices[0].message.content
        
        # Clean up markdown code blocks if present
        if "```json" in raw_result:
            raw_result = raw_result.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_result:
            raw_result = raw_result.split("```")[1].split("```")[0].strip()

        return json.loads(raw_result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
