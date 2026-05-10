FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Generate dataset and train model
RUN python run_pipeline.py

EXPOSE 5000

CMD ["python", "app.py"]
