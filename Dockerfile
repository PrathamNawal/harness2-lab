# Kestrel support agent: Agno AgentOS server, for Cloudflare Containers (or any Docker host).
FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8080

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY agent/ agent/
COPY harness/ harness/
COPY data/ data/

EXPOSE 8080
# GROQ_API_KEY and OS_SECURITY_KEY come from the environment at runtime, never the image.
CMD ["python", "-m", "agent.serve"]
