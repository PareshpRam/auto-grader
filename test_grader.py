import os
import json
from openai import OpenAI

# Initialize the OpenAI client pointing to your local Ollama server
# (No API key needed! It runs 100% locally on your machine)
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="llama" # Ollama requires a dummy string here so the client doesn't complain
)

def test_grade_assignment(prompt_text, rubric_text, student_submission):
    """
    Sends an assignment prompt, rubric, and student answer to your local Ollama instance 
    and requests structured JSON evaluation feedback.
    """
    system_instruction = (
        "You are an assistant grader for college courses. "
        "Evaluate the student's submission against the provided assignment prompt and rubric. "
        "Respond ONLY in valid JSON format with two keys: 'score' (number) and 'feedback' (string)."
    )

    user_content = f"""
    --- ASSIGNMENT PROMPT ---
    {prompt_text}

    --- RUBRIC ---
    {rubric_text}

    --- STUDENT SUBMISSION ---
    {student_submission}
    """

    try:
        # Call the local model (e.g., llama3)
        response = client.chat.completions.create(
            model="llama3",
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content}
            ],
            temperature=0.2
        )

        raw_result = response.choices[0].message.content
        
        # Clean up any markdown code blocks if the local model adds them
        if "```json" in raw_result:
            raw_result = raw_result.split("```json")[1].split("```")[0].strip()
        elif "```" in raw_result:
            raw_result = raw_result.split("```")[1].split("```")[0].strip()

        parsed_json = json.loads(raw_result)
        return parsed_json

    except Exception as e:
        print(f"Error during local model call: {e}")
        return None

if __name__ == "__main__":
    sample_prompt = "Explain why data normalization is important in relational databases."
    sample_rubric = "5 points: Clearly explains redundancy reduction. 5 points: Mentions data integrity."
    sample_answer = "Data normalization helps reduce redundancy so we don't store duplicate data and keeps data integrity consistent across tables."

    print("Sending test request to local Ollama (Llama 3)...")
    result = test_grade_assignment(sample_prompt, sample_rubric, sample_answer)

    print("\n--- AI EVALUATION RESULT ---")
    print(json.dumps(result, indent=2))
