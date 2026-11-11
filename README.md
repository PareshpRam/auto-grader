# AutoGrader.AI 🤖📝
**Computer Science Capstone Evaluation Suite**

AutoGrader.AI is an automated grading assistant designed to evaluate student code or text submissions against assignment prompts and rubrics using local AI inference. Built as a collaborative team capstone project, it features a modern developer UI, a high-performance FastAPI backend, and local report persistence.

---

## 🚀 Key Features

* **Single & Batch Evaluation:** Evaluate individual student submissions or process a batch of multiple students simultaneously via structured JSON.
* **Local AI Inference:** Powered by **Llama 3** running locally via **Ollama**, ensuring privacy, cost-free execution, and local deployment flexibility.
* **Modern Developer Dashboard:** A clean, human-designed web interface served directly via FastAPI (`/`), featuring a tabbed layout.
* **Server-Side Report Persistence:** Automatically saves detailed evaluation breakdowns into structured JSON report files.
* **Report History Viewer:** A dedicated dashboard tab to browse, select, and review past grading reports on demand.

---

## 🛠️ Tech Stack

* **Backend:** Python, FastAPI, Uvicorn, JSON file handling
* **AI Model:** Llama 3 (via Ollama)
* **Frontend:** HTML5, CSS3, Vanilla JavaScript

---

## ⚙️ Local Installation & Setup

Follow these steps to run the project locally on your machine:

### 1. Prerequisites
Ensure you have **Python** and **Ollama** installed on your system.

### 2. Clone the Repository & Install Dependencies
```bash
git clone <https://github.com/PareshpRam/auto-grader.git>
cd auto-grader
pip install fastapi uvicorn pydantic pytest httpx
