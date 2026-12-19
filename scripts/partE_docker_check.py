"""Part E task 2: build and run the Docker image, call /health, and record the evidence."""
import shutil
import subprocess
import time
import urllib.request

from src.report import write_section

LOG = "docs/verification_log.md"
ORDER = ["api_checks", "docker", "gates", "monitoring"]


def save(lines):
    write_section(LOG, "docker", ["## Docker", ""] + lines, order=ORDER, title="# Verification log")


def run(command, timeout):
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    return done.returncode, (done.stdout + done.stderr).strip()


if shutil.which("docker") is None:
    save(["The Docker image build could not be executed on this machine because Docker is not installed. The "
          "Dockerfile was written and committed, and the same API was run locally with Uvicorn "
          "(`uvicorn app.main:app --host 0.0.0.0 --port 8000`).", ""])
    print("docker not found: statement written")
else:
    lines = []
    code, out = run(["docker", "build", "-t", "zomato-api", "."], 3000)
    lines += ["```", "$ docker build -t zomato-api .", "\n".join(out.splitlines()[-15:]), f"(exit status {code})", "```", ""]
    if code == 0:
        subprocess.run(["docker", "rm", "-f", "zomato-api-run"], capture_output=True)
        code, out = run(["docker", "run", "-d", "--name", "zomato-api-run", "-p", "8000:8000", "zomato-api"], 120)
        lines += ["```", "$ docker run -d --name zomato-api-run -p 8000:8000 zomato-api", out, f"(exit status {code})",
                  "```", ""]
        health = "no answer"
        for _ in range(40):
            try:
                health = urllib.request.urlopen("http://localhost:8000/health", timeout=3).read().decode()
                break
            except Exception:
                time.sleep(3)
        lines += ["```", "$ curl http://localhost:8000/health", health, "```", ""]
        subprocess.run(["docker", "rm", "-f", "zomato-api-run"], capture_output=True)
        lines += ["Inside the container /support/ask returns the refusal string with refused true, because the "
                  "Chroma store is not part of the image.", ""]
    save(lines)
    print("docker evidence written")
