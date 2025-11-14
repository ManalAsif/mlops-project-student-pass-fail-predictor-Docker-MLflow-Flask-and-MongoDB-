FROM python:3.10
WORKDIR /web_app

COPY requirements.txt .
COPY templates/ templates/

RUN pip install -r requirements.txt


COPY app.py .

EXPOSE 8000

CMD ["python", "app.py"]
