import os
import json
from openai import OpenAI
from datetime import datetime

# Initialize the OpenAI client pointing to your local Ollama server
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="llama"
)

def grade_submission(prompt_text, rubric_text, student_submission):
    """
    Sends a student submission to local Llama 3 and returns multi-criteria JSON feedback.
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
    {prompt_text}

    --- RUBRIC ---
    {rubric_text}

    --- STUDENT SUBMISSION ---
    {student_submission}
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
        print(f"Error during local model call: {e}")
        return None

if __name__ == "__main__":
    sample_prompt = "Explain why data normalization is important in relational databases."
    sample_rubric = (
        "- Correctness (5 pts): Accurately describes normalization and redundancy reduction.\n"
        "- Completeness (5 pts): Mentions data integrity and related tables.\n"
        "- Clarity (5 pts): Written clearly without technical confusion."
    )

    submissions_dir = "submissions"
    reports_dir = "reports"
    
    os.makedirs(reports_dir, exist_ok=True)

    print(f"Scanning '{submissions_dir}' directory for multi-criteria student grading...\n")

    batch_results = []

    if not os.path.exists(submissions_dir):
        print(f"Error: '{submissions_dir}' folder not found!")
    else:
        for filename in os.listdir(submissions_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(submissions_dir, filename)
                
                print(f"----------------------------------------")
                print(f"Grading file (Multi-Criteria): {filename}")
                print(f"----------------------------------------")

                with open(file_path, "r") as f:
                    student_answer = f.read().strip()

                result = grade_submission(sample_prompt, sample_rubric, student_answer)

                print(json.dumps(result, indent=2))
                print("\n")

                if result:
                    batch_results.append({
                        "filename": filename,
                        "correctness_score": result.get("correctness_score"),
                        "completeness_score": result.get("completeness_score"),
                        "clarity_score": result.get("clarity_score"),
                        "total_score": result.get("total_score"),
                        "feedback": result.get("feedback")
                    })

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = os.path.join(reports_dir, f"multicriteria_report_{timestamp}.json")
        
        with open(report_filename, "w") as report_file:
            json.dump(batch_results, report_file, indent=2)

        print(f"========================================")
        print(f"Multi-criteria grading complete! Report saved to: {report_filename}")
        print(f"========================================")
