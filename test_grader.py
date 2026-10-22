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
    Sends a student submission to local Llama 3 and returns structured JSON feedback.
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
    sample_rubric = "5 points: Clearly explains redundancy reduction. 5 points: Mentions data integrity."

    submissions_dir = "submissions"
    reports_dir = "reports"
    
    # Ensure reports directory exists
    os.makedirs(reports_dir, exist_ok=True)

    print(f"Scanning '{submissions_dir}' directory for student submissions...\n")

    batch_results = []

    if not os.path.exists(submissions_dir):
        print(f"Error: '{submissions_dir}' folder not found!")
    else:
        # Loop through all text files in the submissions folder
        for filename in os.listdir(submissions_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(submissions_dir, filename)
                
                print(f"----------------------------------------")
                print(f"Grading file: {filename}")
                print(f"----------------------------------------")

                # Read the student's file content
                with open(file_path, "r") as f:
                    student_answer = f.read().strip()

                # Grade it using Llama 3
                result = grade_submission(sample_prompt, sample_rubric, student_answer)

                print(json.dumps(result, indent=2))
                print("\n")

                # Append to our batch report list
                if result:
                    batch_results.append({
                        "filename": filename,
                        "score": result.get("score"),
                        "feedback": result.get("feedback")
                    })

        # Save the batch report to a JSON file with a timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = os.path.join(reports_dir, f"grading_report_{timestamp}.json")
        
        with open(report_filename, "w") as report_file:
            json.dump(batch_results, report_file, indent=2)

        print(f"========================================")
        print(f"Batch grading complete! Report saved to: {report_filename}")
        print(f"========================================")
