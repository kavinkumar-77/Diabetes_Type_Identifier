FROM python:3.9-slim

WORKDIR /app

# Install dependencies required by python packages
RUN apt-get update && apt-get install -y gcc g++ && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt sentence-transformers

COPY . .

# Generate data and train the model during docker build so it's ready in the image
# In a real enterprise system, model weights would be handled via a remote bucket (e.g. S3), 
# but for this deployable test project, we train it right into the build.
RUN python src/data_generator.py
RUN python src/train.py

EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
