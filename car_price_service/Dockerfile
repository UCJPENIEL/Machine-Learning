# Dockerfile - THE SHIPPING CONTAINER RECIPE
# Docker packs Python + libraries + code + model into one sealed box (an "image")
# that runs identically on any computer or cloud server.
# Each line below is one step in building that box.

# Start from an official, minimal Linux box that already has Python 3.14 (same as your .venv).
FROM python:3.14-slim

# Inside the box, work in a folder called /app (like "cd /app").
WORKDIR /app

# Copy the shopping list in FIRST and install it. Docker remembers (caches) each step,
# so if you only change your code later, it skips this slow install step.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Now copy our code and the trained model into the box.
COPY features.py app.py ./
COPY model/ model/

# Tell the outside world the app listens on door (port) 8000.
EXPOSE 8000

# The command that runs when the box starts.
# --host 0.0.0.0 = accept visitors from outside the box (the default only allows inside).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
